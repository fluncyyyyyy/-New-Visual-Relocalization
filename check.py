"""Validate the current S1 descriptors, both native backends and single-frame lock."""
import argparse
from contextlib import ExitStack, closing
from pathlib import Path

import cv2
import numpy as np
import torch

from eigenplaces_model import EigenPlaces, describe_rgb
from local_orb import LocalOrbIndex
from map_folder import MapFolder
from native_bridge import NativeGeometry
from visual_relocalizer import Query, VisualRelocalizer, configure_geometry, load_gallery

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-map", type=Path, required=True)
    parser.add_argument("--eigen-weights", type=Path, default=ROOT/"weights/eigenplaces.pth")
    args = parser.parse_args()
    reference = MapFolder(str(args.reference_map.expanduser().resolve(strict=True)))
    gallery = load_gallery(reference)
    orb = LocalOrbIndex(reference)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = EigenPlaces().eval()
    model.load_state_dict(torch.load(args.eigen_weights.expanduser(), map_location="cpu", weights_only=True), strict=True)
    intrinsics = reference.fx, reference.fy, reference.cx, reference.cy

    with ExitStack() as stack:
        geometry, metric = [
            configure_geometry(stack.enter_context(closing(NativeGeometry(
                ROOT/"build"/binary, reference, ROOT/"geometry.json", timeout=15.))))
            for binary in ("active_reloc_geometry", "active_reloc_metric")
        ]
        engine = VisualRelocalizer(reference, gallery, geometry, metric, orb)
        for seq, frame_id in enumerate(reference.ids[:8], 1):
            color, depth = reference.image(frame_id), reference.depth(frame_id)
            if color is None or depth is None:
                raise FileNotFoundError(f"S1 frame {frame_id} is missing color or depth")
            descriptor = describe_rgb(model, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), "cpu")
            score = float(descriptor @ gallery[reference.row_of(frame_id)])
            if score < .98:
                raise ValueError(f"EigenPlaces cosine {score:.3f}: export this S1 with the packaged weights")
            test = Query(seq, seq*1_000_000_000, (0., 0., 0.), color, depth, intrinsics, reference.T_base_camera)
            geometry.write_query(color, depth)
            metric.query_rgb, metric.query_depth = geometry.query_rgb, geometry.query_depth
            regular = engine.match(geometry, test, frame_id)
            backup = engine.match(metric, test, frame_id)
            if not (regular["success"] and backup["success"]):
                continue
            scores = descriptor @ gallery.T
            orb.proposals(color, scores, np.argsort(-scores))
            locked = engine.process(test, descriptor, lambda: True)
            if not locked["first"] or locked["agreement"] != 1:
                raise RuntimeError("Single-frame lock smoke test failed")
            if np.linalg.norm(np.asarray(locked["pose"][:2])-reference.poses[frame_id][:2]) > .25:
                raise RuntimeError("S1 self-match locked to the wrong reference location")
            print(f"EigenPlaces, ORB gallery, both RGB-D backends and one-frame lock OK (S1 frame {frame_id})")
            return
    raise RuntimeError("None of the first eight S1 frames passed both native geometry self-matches")


if __name__ == "__main__":
    main()
