"""Local ORB proposals from the current S1 map's prepared gallery."""
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from map_folder import map_digest


def index_path(reference):
    digest = sha256(b"orb-reference-index-v1-n1500")
    digest.update(map_digest(reference.path).encode("ascii"))
    digest.update(np.asarray(reference.ids, dtype="<i8").tobytes())
    return Path(reference.path) / "descriptors" / f"orb-{digest.hexdigest()[:24]}.npz"


class LocalOrbIndex:
    def __init__(self, reference):
        path = index_path(reference)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing; run prepare-s1 for this S1")
        with np.load(path, allow_pickle=False) as data:
            ids = data["ids"].astype(np.int64)
            offsets = data["indptr"].astype(np.int64)
            descriptors = np.ascontiguousarray(data["descriptors"], dtype=np.uint8)
            points = data["points"].astype(np.float32)
        if ids.tolist() != reference.ids or offsets.shape != (len(ids)+1,):
            raise ValueError("ORB gallery and S1 keyframes disagree")
        if (offsets[0] != 0 or np.any(np.diff(offsets) < 0) or offsets[-1] < 8
                or descriptors.shape != (offsets[-1], 32) or points.shape != (offsets[-1], 2)):
            raise ValueError("Invalid ORB gallery dimensions")
        self.offsets, self.descriptors, self.points = offsets, descriptors, points
        self.owners = np.repeat(np.arange(len(ids), dtype=np.int32), np.diff(offsets))
        self.orb = cv2.ORB_create(1500)
        self.matcher = self.build_matcher(probes=1)
        self.wide_matcher = None

    def build_matcher(self, probes):
        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=6, table_number=8, key_size=16, multi_probe_level=probes), dict(checks=64))
        matcher.add([self.descriptors])
        matcher.train()
        return matcher

    def proposals(self, bgr, scores, order, *, wide=False):
        keypoints, descriptors = self.orb.detectAndCompute(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)
        if descriptors is None or len(descriptors) < 20:
            return []
        lookup = self.matcher
        if wide:
            if self.wide_matcher is None:
                self.wide_matcher = self.build_matcher(probes=2)
            lookup = self.wide_matcher
        query_points = np.asarray([point.pt for point in keypoints], np.float32)
        weights = np.zeros(len(scores))
        counts = np.zeros(len(scores), dtype=int)
        for matches in lookup.knnMatch(descriptors, k=8):
            visited = set()
            for match in matches:
                owner = self.owners[match.trainIdx]
                if match.distance <= 64 and owner not in visited:
                    visited.add(owner)
                    counts[owner] += 1
                    weights[owner] += (1-match.distance/64.)**2
        local = [int(row) for row in np.argsort(-weights)[:8] if counts[row] >= 12]
        global_rows = [int(row) for row in order if scores[row] >= .45]
        verify = list(dict.fromkeys(local[:4] + global_rows[:2]))
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        support = {
            row: self.inliers(row, matcher, descriptors, query_points)
            for row in verify
        }
        return [(row, support.get(row, 0)) for row in sorted(local, key=lambda row: -support.get(row, 0))]

    def inliers(self, row, matcher, query_descriptors, query_points):
        lo, hi = self.offsets[row:row+2]
        reference_descriptors = self.descriptors[lo:hi]
        if len(reference_descriptors) < 20:
            return 0
        forward = matcher.knnMatch(reference_descriptors, query_descriptors, k=2)
        backward = matcher.knnMatch(query_descriptors, reference_descriptors, k=2)
        pairs = []
        for group in forward:
            if len(group) != 2 or group[0].distance >= .75*group[1].distance:
                continue
            first = group[0]
            reverse = backward[first.trainIdx]
            if len(reverse) == 2 and reverse[0].trainIdx == first.queryIdx and reverse[0].distance < .75*reverse[1].distance:
                pairs.append(first)
        if len(pairs) < 8:
            return 0
        lhs = self.points[lo:hi][[match.queryIdx for match in pairs]]
        rhs = query_points[[match.trainIdx for match in pairs]]
        _, mask = cv2.findFundamentalMat(lhs, rhs, cv2.FM_RANSAC, 2., .999)
        return int(mask.sum()) if mask is not None else 0
