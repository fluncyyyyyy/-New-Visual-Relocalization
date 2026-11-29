"""Build the local ORB gallery for the current S1 RGB-D map."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from local_orb import index_path
from map_folder import MapFolder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-map", type=Path, required=True)
    args = parser.parse_args()
    reference = MapFolder(str(args.reference_map.expanduser().resolve(strict=True)))
    if not reference.ids:
        parser.error("the S1 map has no keyframes")

    cv2.setNumThreads(1)
    orb = cv2.ORB_create(1500)
    descriptors, points, offsets = [], [], [0]
    for frame_id in reference.ids:
        image = reference.image(frame_id)
        if image is None:
            raise FileNotFoundError(f"S1 reference image {frame_id}")
        keypoints, desc = orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        descriptors.append(desc if desc is not None else np.empty((0, 32), np.uint8))
        points.append(np.asarray([point.pt for point in keypoints], np.float32).reshape(-1, 2))
        offsets.append(offsets[-1]+len(keypoints))

    if offsets[-1] < 8:
        raise ValueError("S1 has too few ORB descriptors for the local index")
    target = index_path(reference)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a completed index so a repeat of the command is safe.
    with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as staged:
        temp = Path(staged.name)
        try:
            np.savez_compressed(staged, ids=np.asarray(reference.ids, np.int64),
                                indptr=np.asarray(offsets, np.int64),
                                descriptors=np.concatenate(descriptors), points=np.concatenate(points))
            staged.close()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"{len(reference.ids)} S1 frames, {offsets[-1]} ORB descriptors: {target}", flush=True)


if __name__ == "__main__":
    main()
