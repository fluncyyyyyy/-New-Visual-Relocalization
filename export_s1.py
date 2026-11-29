"""Export a finished RTAB-Map S1 database as a schema-v2 relocalization map."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
from uuid import uuid4
import zlib

import cv2
import numpy as np
import yaml

from rvl_depth import decode_depth

ROOT = Path(__file__).resolve().parent


def camera_intrinsics(blob, width, height):
    # Match the standard RTAB-Map CameraModel 3x3 double-precision K block.
    for offset in range(len(blob) - 72 + 1):
        fx, skew, cx, zero, fy, cy, a, b, one = struct.unpack_from("<9d", blob, offset)
        if (abs(skew) < 1e-6 and abs(zero) < 1e-6 and abs(a) < 1e-6 and
                abs(b) < 1e-6 and abs(one - 1.) < 1e-6 and
                width * .1 < fx < width * 5 and height * .1 < fy < height * 5 and
                0 < cx < width and 0 < cy < height):
            return dict(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)
    raise ValueError("No supported camera intrinsics in the S1 calibration blob")


def camera_extrinsic(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8").replace("%YAML:1.0", "")
                          .replace("!!opencv-matrix", ""))
    if "T_imu_base" in data:
        matrix = data["T_imu_base"]
        optical_to_base = np.asarray(matrix["rotation"]["data"], dtype=float).reshape(3, 3).T
        camera_xyz = -optical_to_base @ np.asarray(matrix["translation"]["data"], dtype=float)
        heading = optical_to_base[:, 2]
        data = dict(forward_x=camera_xyz[0], left_y=camera_xyz[1], z=camera_xyz[2],
                    yaw_deg=np.degrees(np.arctan2(heading[1], heading[0])))
    else:
        data = data.get("T_base_camera", data)
    values = {name: float(data[name]) for name in ("forward_x", "left_y", "z", "yaw_deg")}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Camera extrinsics must be finite")
    return values


def read_frames(db, destination, model, describe_rgb, device):
    row = db.execute("SELECT opt_ids,opt_poses FROM Admin WHERE opt_poses IS NOT NULL "
                     "ORDER BY rowid DESC LIMIT 1").fetchone()
    if not row:
        raise ValueError("S1 has no optimized poses. Save and shut down the RTAB-Map session cleanly.")
    ids = np.frombuffer(zlib.decompress(row[0]), dtype="<i4")
    matrices = np.frombuffer(zlib.decompress(row[1]), dtype="<f4").reshape(len(ids), 3, 4)
    optimized = dict(zip(ids.tolist(), matrices))
    stamps = dict(db.execute("SELECT id,stamp FROM Node"))
    intrinsics, descriptors = None, []
    rows = []
    for frame_id in sorted(optimized):
        frame = db.execute("SELECT image,depth,calibration FROM Data WHERE id=?", (frame_id,)).fetchone()
        if not frame or not frame[0] or not frame[1]:
            continue
        color_blob, depth_blob, calibration = frame
        color = cv2.imdecode(np.frombuffer(color_blob, np.uint8), cv2.IMREAD_COLOR)
        if depth_blob.startswith(b"DEPTHRVL"):
            depth = decode_depth(depth_blob)
        else:
            depth = cv2.imdecode(np.frombuffer(depth_blob, np.uint8), cv2.IMREAD_UNCHANGED)
        if color is None or depth is None or depth.dtype != np.uint16 or color.shape[:2] != depth.shape:
            raise ValueError(f"S1 keyframe {frame_id} requires aligned color and uint16 millimetre depth")
        if not calibration:
            raise ValueError(f"No camera calibration for S1 keyframe {frame_id}")
        height, width = depth.shape
        calibrated = camera_intrinsics(calibration, width, height)
        if intrinsics is None:
            intrinsics = calibrated
        elif calibrated != intrinsics:
            raise ValueError(f"Camera calibration changed within S1 at keyframe {frame_id}")
        color_path = destination / "images" / f"{frame_id:04d}.jpg"
        depth_path = destination / "depth" / f"{frame_id:04d}.png"
        if color_blob.startswith(b"\xff\xd8"):
            color_path.write_bytes(color_blob)
        else:
            if not cv2.imwrite(str(color_path), color):
                raise OSError(f"Cannot write {color_path}")
            color = cv2.imread(str(color_path))
        if not cv2.imwrite(str(depth_path), depth):
            raise OSError(f"Cannot write {depth_path}")
        matrix = optimized[frame_id]
        x, y = matrix[:2, 3]
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
        if not np.isfinite([x, y, yaw]).all():
            raise ValueError(f"Invalid optimized pose for S1 keyframe {frame_id}")
        rows.append(f"{frame_id} {x:.6f} {y:.6f} {yaw:.6f} {stamps.get(frame_id, 0.):.6f} 0 1\n")
        descriptors.append(describe_rgb(model, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), device))
        if len(rows) % 25 == 0:
            print(f"Exported {len(rows)} RGB-D keyframes", flush=True)
    if not rows:
        raise ValueError("S1 contains no optimized RGB-D keyframes")
    (destination / "poses/poses.txt").write_text("# id x y yaw stamp weight obs_count\n" + "".join(rows))
    np.save(destination / "descriptors/desc_eigen.npy", np.stack(descriptors))
    return len(rows), intrinsics


def write_occupancy(db, destination):
    row = db.execute("SELECT opt_map,opt_map_x_min,opt_map_y_min,opt_map_resolution FROM Admin "
                     "WHERE opt_map IS NOT NULL ORDER BY rowid DESC LIMIT 1").fetchone()
    if not row:
        return {}
    blob, x, y, resolution = row
    height, width, _ = struct.unpack("<3i", blob[-12:])
    grid = np.frombuffer(zlib.decompress(blob[:-12]), dtype=np.int8).reshape(height, width)
    np.save(destination / "occupancy/map.npy", grid)
    return dict(origin=[x, y, 0.], resolution=resolution, shape=[height, width])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="completed RTAB-Map S1 session database")
    parser.add_argument("out", type=Path, help="new reference-map directory")
    parser.add_argument("--extrinsic", type=Path, required=True, help="camera extrinsic YAML")
    parser.add_argument("--eigen-weights", type=Path, default=ROOT / "weights/eigenplaces.pth")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    database = args.db.expanduser().resolve(strict=True)
    output = args.out.expanduser().resolve()
    if output.exists():
        parser.error(f"{output} already exists; use a new directory for this S1")
    extrinsic = camera_extrinsic(args.extrinsic.expanduser())
    output.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from eigenplaces_model import EigenPlaces, describe_rgb
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = EigenPlaces().eval().to(args.device)
    weights = torch.load(args.eigen_weights.expanduser(), map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    with TemporaryDirectory(dir=output.parent, prefix=".s1-export-") as temporary:
        staging = Path(temporary) / "map"
        for name in ("images", "depth", "poses", "occupancy", "descriptors"):
            (staging / name).mkdir(parents=True)
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            count, intrinsics = read_frames(db, staging, model, describe_rgb, args.device)
            occupancy = write_occupancy(db, staging)
        meta = dict(schema_version=2, name=output.name, version=1, map_id=uuid4().hex,
                    created_at=datetime.now(timezone.utc).isoformat(), n_kf=count,
                    camera=dict(intrinsics=intrinsics, T_base_camera=extrinsic),
                    descriptors=dict(eigenplaces=2048), occupancy=occupancy)
        (staging / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
        staging.rename(output)
    print(f"Exported {count} S1 keyframes to {output}", flush=True)


if __name__ == "__main__":
    main()
