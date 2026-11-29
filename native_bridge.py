"""Run the packaged original geometry as one persistent local process."""
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile
from time import monotonic

import cv2
import numpy as np


class NativeGeometry:
    def __init__(self, binary, reference, settings, timeout=2.5):
        self.binary = Path(binary).resolve(strict=True)
        self.reference = reference
        self.settings = json.loads(Path(settings).read_text(encoding="utf-8"))
        self.timeout = timeout
        self.temp = tempfile.TemporaryDirectory(dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)
        self.root = Path(self.temp.name)
        self.query_rgb = self.root / "query.png"
        self.query_depth = self.root / "depth.png"
        self.manifest = self.root / "pair.json"
        self.child = None
        self.buffer = b""

    def write_query(self, color, depth):
        if color.shape[:2] != depth.shape or depth.dtype != np.uint16:
            raise ValueError("native query requires equal-shape color and millimetre depth")
        opts = [cv2.IMWRITE_PNG_COMPRESSION, 0]
        if not cv2.imwrite(str(self.query_rgb), color, opts) or not cv2.imwrite(str(self.query_depth), depth, opts):
            raise OSError("cannot stage live RGB-D for native registration")

    def _stop_process(self):
        if self.child is not None:
            self.child.kill()
            self.child.wait()
            self.child.stdin.close()
            self.child.stdout.close()
            self.child = None
        self.buffer = b""

    def match(self, query_id, reference_id, stamp, intrinsics, optical_transform, *,
              mode="strict", timeout=None):
        ref_id = int(reference_id)
        ref = self.reference
        ref_path = Path(ref.path)
        data = {
            **self.settings,
            "new_id": int(query_id), "ref_id": ref_id,
            "ref_image_path": str(ref_path / "images" / f"{ref_id:04d}.jpg"),
            "ref_depth_path": str(ref_path / "depth" / f"{ref_id:04d}.png"),
            "ref_stamp": float(ref.stamp.get(ref_id, 0.0)),
            "fx": float(ref.fx), "fy": float(ref.fy), "cx": float(ref.cx), "cy": float(ref.cy),
            "ref_local_transform": ref.T_base_camera[:3, :4].ravel().tolist(),
            "query_intrinsics": list(intrinsics),
            "query_local_transform": optical_transform[:3, :4].ravel().tolist(),
            "query_image_path": str(self.query_rgb), "query_depth_path": str(self.query_depth),
            "query_stamp": float(stamp),
        }
        if mode in ("fast", "weak", "retry"):
            data.update(coarse_only=1, min_inliers=12, reg_gate_2d_min_inliers=12)
            data["parameters"] = {**data["parameters"], "Vis/MinInliers": "12"}
        if mode in ("weak", "retry"):
            data.update(min_inliers=9, reg_gate_2d_min_inliers=10)
            data["parameters"]["Vis/MinInliers"] = "9"
        if mode == "retry":
            data["parameters"].update({"Vis/PnPReprojError": "4.0", "Vis/Iterations": "650",
                                       "Vis/DepthAsMask": "false"})
        self.manifest.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        if self.child is None:
            self.child = subprocess.Popen([str(self.binary), "--server"], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, bufsize=0)
        delimiter = b"__END__\n"
        try:
            self.child.stdin.write(os.fsencode(self.manifest)+b"\n")
            self.child.stdin.flush()
            budget = self.timeout if timeout is None else min(self.timeout, timeout)
            deadline = monotonic()+budget
            while delimiter not in self.buffer:
                if not select.select([self.child.stdout], [], [], max(0., deadline-monotonic()))[0]:
                    raise TimeoutError(f"native registration exceeded {budget:.2f} s")
                chunk = os.read(self.child.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("native registration process exited")
                self.buffer += chunk
            raw, self.buffer = self.buffer.split(delimiter, 1)
            result = json.loads(raw)
            if "error" in result:
                raise RuntimeError(result["error"])
            if result["query_id"] != query_id or result["reference_id"] != ref_id:
                raise RuntimeError("native reply does not match the requested pair")
            return result
        except (OSError, ValueError, RuntimeError):
            self._stop_process()
            raise

    def close(self):
        self._stop_process()
        self.temp.cleanup()
