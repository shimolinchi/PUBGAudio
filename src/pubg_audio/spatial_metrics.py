"""Class-aware, azimuth-gated multi-source frame score for model selection.

This is a local 100 ms metric, not the complete official DCASE score. Distance
does not gate matches because this application's distance scale is provisional.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class SpatialFrameMetrics:
    def __init__(self, threshold=.5, angular_tolerance_deg=20., duplicate_tolerance_deg=15.):
        if not 0 < duplicate_tolerance_deg <= angular_tolerance_deg < 180:
            raise ValueError('Invalid angular tolerances')
        self.threshold, self.tolerance, self.duplicate = threshold, angular_tolerance_deg, duplicate_tolerance_deg
        self.counts = np.zeros((3, 3), dtype=np.int64)  # TP, FP, FN
        self.ignored = np.zeros(3, dtype=np.int64)

    @staticmethod
    def errors(a, b):
        return abs((a[:, None]-b[None, :]+180)%360-180)

    def update(self, raw, batch):
        raw = raw.numpy()
        target = batch['target'].numpy()
        counts, valid = batch['counts'].numpy(), batch['mask'].numpy()>0
        loc = batch.get('localization_mask')
        loc = loc.numpy() if loc is not None else np.linalg.norm(target[...,:3],axis=-1)>0
        scores = np.linalg.norm(raw[...,:3],axis=-1)
        scores_max = scores.max(axis=2)
        active_mask = valid & ((counts > 0) | (scores_max >= self.threshold))
        if not active_mask.any():
            return
        pred_angles_all = np.degrees(np.arctan2(raw[...,0], raw[...,1]))
        true_angles_all = np.degrees(np.arctan2(target[...,0], target[...,1]))
        tol = self.tolerance
        dup = self.duplicate
        for cls in range(3):
            active_frames = np.argwhere(active_mask[..., cls])
            if not len(active_frames):
                continue
            tp_add = fp_add = fn_add = ign_add = 0
            for b,t in active_frames:
                n = int(counts[b,t,cls])
                if n and not np.all(loc[b,t,:n,cls]>0):
                    ign_add += 1
                    continue
                truth = true_angles_all[b,t,:n,cls]
                slot_scores = scores[b,t,:,cls]
                candidates = sorted(np.flatnonzero(slot_scores>=self.threshold),
                                    key=lambda i: -slot_scores[i])
                angles = []
                slot_angles = pred_angles_all[b,t,:,cls]
                for slot in candidates:
                    angle = float(slot_angles[slot])
                    if all(abs((angle-a+180)%360-180)>dup for a in angles):
                        angles.append(angle)
                matched = 0
                num_angles = len(angles)
                if n and num_angles:
                    errors = self.errors(np.asarray(angles),truth)
                    if n == 1 or num_angles == 1:
                        matched = int(errors.min() <= tol)
                    elif n == 2 and num_angles == 2:
                        costs = errors + (errors > tol) * 1000.
                        if costs[0, 0] + costs[1, 1] <= costs[0, 1] + costs[1, 0]:
                            matched = int(errors[0, 0] <= tol) + int(errors[1, 1] <= tol)
                        else:
                            matched = int(errors[0, 1] <= tol) + int(errors[1, 0] <= tol)
                    else:
                        # Penalize invalid edges first so assignment maximizes the
                        # number of valid matches, then minimizes their angle error.
                        i,j = linear_sum_assignment(errors + (errors>tol)*1000.)
                        matched = int((errors[i,j]<=tol).sum())
                tp_add += matched
                fp_add += num_angles - matched
                fn_add += n - matched
            if ign_add:
                self.ignored[cls] += ign_add
            if tp_add or fp_add or fn_add:
                self.counts[cls, 0] += tp_add
                self.counts[cls, 1] += fp_add
                self.counts[cls, 2] += fn_add

    def report(self, cls):
        tp,fp,fn = map(int,self.counts[cls])
        return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            target_instances=tp+fn,ignored_ambiguous_frames=int(self.ignored[cls]),
            angular_tolerance_deg=self.tolerance,duplicate_tolerance_deg=self.duplicate)
