"""Load immutable WAV/NPZ scenes and aligned five-second training crops."""
from collections import OrderedDict
import json
import math
from pathlib import Path
import wave

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import extract


def read_crop(path, start, seconds):
    with wave.open(str(path), 'rb') as w:
        rate = w.getframerate()
        if w.getnchannels() != 2 or w.getsampwidth() != 2:
            raise ValueError('Dataset must be stereo PCM16')
        w.setpos(round(start * rate))
        x = np.frombuffer(w.readframes(round(seconds * rate)), dtype='<i2').reshape(-1,2).astype(np.float32) / 32768
    if len(x) != round(seconds * rate):
        raise ValueError('Crop exceeds recording')
    return x, rate


def aligned_targets(labels, start, seconds, classes=3, distance_scale=100.):
    frames = round(seconds * 10)
    target = np.zeros((frames,3,classes,4), np.float32)
    localization_mask = np.zeros((frames,3,classes), np.float32)
    counts = np.zeros((frames,classes), np.int64)
    mask = np.ones((frames,classes), np.float32)
    own_target = np.zeros((frames,3), np.float32)
    own_mask = np.ones((frames,3), np.float32)
    power_window_seconds = float(labels.get('power_window_seconds', .032))
    support_end = np.asarray(labels['frame_right_edge_seconds'])
    support_start = support_end - power_window_seconds
    support_inside_crop = (support_start >= start-1e-9) & (support_end <= start+seconds+1e-9)
    label_time = support_end - power_window_seconds/2 - 64/44100
    monotonic = len(label_time) <= 1 or bool(np.all(label_time[:-1] <= label_time[1:]))
    edges = start + np.arange(frames + 1, dtype=np.float64) * .1
    bounds = np.searchsorted(label_time, edges, side='left') if monotonic else None

    has_self = 'self_activity' in labels
    self_act = labels['self_activity'] if has_self else None
    self_loss_mask = labels['self_activity_loss_mask'] if has_self else None
    cls_sup_mask = labels['class_supervision_mask']
    act_loss_mask = labels['activity_loss_mask']
    track_cls = labels['track_class_index']
    track_role = labels['track_source_role']
    track_act = labels['track_activity']
    track_xy = labels['track_xy']
    track_dist = labels['track_distance_units']
    has_loc_obs = 'track_localization_observable' in labels
    track_loc_obs = labels['track_localization_observable'] if has_loc_obs else None

    supervised_cls = [
        cls < len(cls_sup_mask) and bool(cls_sup_mask[cls])
        for cls in range(classes)
    ]
    ext_actors_by_cls = [
        [actor for actor, actor_cls in enumerate(track_cls) if int(actor_cls) == cls and track_role[actor] == 0]
        if supervised_cls[cls] else []
        for cls in range(classes)
    ]

    for frame in range(frames):
        # Keep short events in each 100 ms bin. A centre inside the crop does
        # not imply that its complete power-analysis window is inside it.
        if monotonic:
            b0, b1 = int(bounds[frame]), int(bounds[frame + 1])
            if b0 >= b1:
                mask[frame] = 0; own_mask[frame] = 0
                continue
            idx = slice(b0, b1)
            base_offset = b0
        else:
            begin, end = edges[frame], edges[frame + 1]
            idx = np.flatnonzero((label_time >= begin) & (label_time < end))
            if not len(idx):
                mask[frame] = 0; own_mask[frame] = 0
                continue
            base_offset = None

        if has_self:
            own_target[frame] = self_act[idx].max(axis=0)
            own_mask[frame] = self_loss_mask[idx].min(axis=0)
        for cls in range(classes):
            if not supervised_cls[cls]:
                mask[frame,cls] = 0
                continue
            # Any hidden positive of this class makes its negative slots ambiguous.
            if not act_loss_mask[idx,cls].all():
                mask[frame,cls] = 0
            values = []
            localizable = []
            for actor in ext_actors_by_cls[cls]:
                actor_slice = track_act[actor,idx]
                active_rel = np.flatnonzero(actor_slice)
                if not len(active_rel):
                    continue
                if base_offset is not None:
                    j = base_offset + int(active_rel[len(active_rel)//2])
                    loc_ok = float(np.mean(track_loc_obs[actor, base_offset + active_rel]) >= .5) if has_loc_obs else 1.
                else:
                    active_idx = idx[active_rel]
                    j = int(active_idx[len(active_idx)//2])
                    loc_ok = float(np.mean(track_loc_obs[actor, active_idx]) >= .5) if has_loc_obs else 1.
                xy = track_xy[actor,j].astype(np.float64)
                distance = float(track_dist[actor,j])
                # Our coordinates: x right, y front, z up. All sources are horizontal.
                norm = math.hypot(float(xy[0]), float(xy[1]))
                inv = 1.0 / max(norm, 1e-9)
                values.append([float(xy[0]) * inv, float(xy[1]) * inv, 0., distance/distance_scale])
                localizable.append(loc_ok)
            if len(values) > 3:
                mask[frame,cls] = 0  # Never silently discard a fourth source.
            counts[frame,cls] = min(len(values),3)
            for actor,value in enumerate(values[:3]):
                target[frame,actor,cls] = value
                localization_mask[frame,actor,cls] = localizable[actor]
        if not support_inside_crop[idx].all():
            # Preserve detailed positives for audit, but neither positive nor
            # negative supervision may depend on sound outside this crop.
            mask[frame] = 0
            own_mask[frame] = 0
            localization_mask[frame] = 0
    return {k:torch.from_numpy(v) for k,v in dict(target=target,counts=counts,mask=mask,localization_mask=localization_mask,
        self_target=own_target,self_mask=own_mask).items()}


class SyntheticScenes(Dataset):
    def __init__(self, root, split, seconds=5., classes=3, distance_scale=100.,
                 normalizer=None, max_scenes=None):
        if split not in ['train','validation','test'] or seconds != 5:
            raise ValueError('Use a fixed split and five-second crops')
        self.root = Path(root).resolve()
        rows = [json.loads(l) for l in (self.root/f'manifest_{split}.jsonl').read_text(encoding='utf-8').splitlines()]
        if any(r['split'] != split for r in rows):
            raise ValueError('Manifest split mismatch')
        self.rows = rows[:max_scenes] if max_scenes else rows
        self.seconds, self.classes, self.distance_scale = seconds, classes, distance_scale
        self.normalizer = normalizer
        self.items = [(i,float(start)) for i,r in enumerate(self.rows) for start in np.arange(0,r['duration_seconds']-seconds+1e-7,seconds)]
        self._label_cache = OrderedDict()

    def __len__(self):
        return len(self.items)

    def _load_labels(self, row):
        sid = row['id']
        cached = self._label_cache.get(sid)
        if cached is not None:
            self._label_cache.move_to_end(sid)
            return cached
        with np.load(self.root/row['label_file'],allow_pickle=False) as z:
            labels = {k:z[k] for k in z.files}
        self._label_cache[sid] = labels
        if len(self._label_cache) > 4:
            self._label_cache.popitem(last=False)
        return labels

    def __getitem__(self, index):
        scene, start = self.items[index]
        row = self.rows[scene]
        x, rate = read_crop(self.root/row['audio_file'],start,self.seconds)
        features = extract(x,rate)
        if self.normalizer:
            features = self.normalizer(features)
        labels = self._load_labels(row)
        item = aligned_targets(labels,start,self.seconds,self.classes,self.distance_scale)
        item.update(features=features,scene_id=row['id'],start_seconds=start)
        return item
