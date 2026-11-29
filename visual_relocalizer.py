"""Single-frame visual relocalization, independent of the ROS transport."""
from dataclasses import dataclass
from time import monotonic

import numpy as np

from core import compose, inverse
from lock_policy import Observation, SingleFrameLock


def load_gallery(reference):
    gallery = reference.desc("eigen")
    if not reference.ids or gallery.shape != (len(reference.ids), 2048) or not np.isfinite(gallery).all():
        raise ValueError("S1 EigenPlaces descriptors must be finite N×2048 and aligned with S1 poses")
    norms = np.linalg.norm(gallery, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("S1 contains an empty EigenPlaces descriptor")
    return gallery / (norms+1e-9)


def configure_geometry(backend):
    backend.settings.update(min_inliers=10, reg_gate_2d_min_inliers=10)
    backend.settings["parameters"]["Vis/MinInliers"] = "10"
    return backend


@dataclass(frozen=True)
class Query:
    sequence: int
    stamp_ns: int
    offset: tuple
    color: np.ndarray
    depth_mm: np.ndarray
    intrinsics: tuple
    optical_to_base: np.ndarray


class VisualRelocalizer:
    def __init__(self, reference, gallery, geometry, metric, local_index, recovery_after_misses=3):
        self.reference, self.gallery = reference, gallery
        self.geometry, self.metric, self.local_index = geometry, metric, local_index
        self.recovery_after_misses = recovery_after_misses
        self.policy = SingleFrameLock()
        self.missed = 0
        self.frame_index = 0

    def process(self, query, description, current):
        if not current():
            return None

        frame_index, self.frame_index = self.frame_index, self.frame_index+1
        recovery = self.missed >= self.recovery_after_misses
        scores = description @ self.gallery.T
        order = np.argsort(-scores)
        primary = order[scores[order] >= .50][:5].tolist()
        supplements = order[(scores[order] >= .45) & (scores[order] < .50)].tolist()
        local_rows = set()
        local_ms = 0.
        orb_search = None
        pairs, deferred = [], []
        staged = False

        def record(row, tier, rank, response, *, metric=False):
            pairs.append(dict(ref_id=self.reference.ids[row], similarity=float(scores[row]), tier=tier, rank=rank,
                              local=row in local_rows, depth_recovery=metric,
                              passed=bool(response["success"]), inliers=int(response["inliers"]),
                              message=response["message"]))

        def attempt(candidates, tier):
            nonlocal staged
            for rank, row in enumerate(candidates, 1):
                if not current():
                    return None
                if not staged:
                    self.geometry.write_query(query.color, query.depth_mm)
                    staged = True
                self.geometry.settings["feature_fallback"] = int(self.missed >= 1 and rank == 1)
                response = self.match(self.geometry, query, self.reference.ids[row])
                record(row, tier, rank, response)
                if response["success"]:
                    return row, response
                if recovery and rank == 1 and self.metric is not None and (frame_index % 2 == 0 or row in local_rows):
                    deferred.append((row, tier, rank))
            return None

        match = attempt(primary, "primary")
        if match is None and current() and recovery and frame_index % 2 == 0 and self.local_index is not None:
            start = monotonic()
            wide = self.missed >= 12 and frame_index % 6 == 0
            orb_search = "wide" if wide else "quick"
            local = [row for row, count in self.local_index.proposals(query.color, scores, order, wide=wide)
                     if count >= 12 and row not in primary]
            supplements = list(dict.fromkeys(local + supplements))
            local_rows = set(local)
            local_ms = (monotonic()-start)*1000
        if match is None:
            match = attempt(supplements[:2], "fallback")

        if match is None and deferred and current():
            self.metric.query_rgb = self.geometry.query_rgb
            self.metric.query_depth = self.geometry.query_depth
            for row, tier, rank in deferred:
                if not current():
                    return None
                response = self.match(self.metric, query, self.reference.ids[row])
                record(row, tier, rank, response, metric=True)
                if response["success"]:
                    match = row, response
                    break
        if not current():
            return None
        was_locked = self.policy.first is not None
        updated = False
        if match is not None:
            row, response = match
            pose = compose(self.reference.poses[self.reference.ids[row]], response["transform"])
            estimate = compose(pose, inverse(query.offset))
            updated = self.policy.update(Observation(query.stamp_ns, monotonic(), estimate, query.offset))

        self.missed = 0 if updated else self.missed+1
        world = compose(self.policy.anchor, query.offset) if updated else None
        return dict(pose=world, first=updated and not was_locked, updated=updated,
                    pairs=pairs, recovering=recovery, consecutive_misses=self.missed, local_ms=local_ms,
                    orb_search=orb_search,
                    stable=self.policy.stable, agreement=len(self.policy.support),
                    support_stamps=list(self.policy.support))

    @staticmethod
    def match(backend, query, reference_id):
        try:
            return backend.match(query.sequence, reference_id, query.stamp_ns/1e9,
                                 query.intrinsics, query.optical_to_base, mode="strict")
        except TimeoutError as exc:
            return dict(success=False, inliers=0, message=str(exc))
