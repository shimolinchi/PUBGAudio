"""Post-hoc direction diagnostics for a frozen model; no fitting or selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pubg_audio.dataset import SyntheticScenes
from pubg_audio.features import FeatureNormalizer
from pubg_audio.model import ModelConfig, PaperSELD


CLASSES = ('footsteps', 'vehicle', 'gunfire')


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def circular_error(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def summarize(rows):
    if not rows:
        return {'frames': 0}
    n = len(rows)
    error = np.fromiter((r['azimuth_error_deg'] for r in rows), dtype=np.float64, count=n)
    angle_3d = np.fromiter((r['angle_3d_error_deg'] for r in rows), dtype=np.float64, count=n)
    truth_deg = np.fromiter((r['truth_deg'] for r in rows), dtype=np.float64, count=n)
    pred_deg = np.fromiter((r['predicted_deg'] for r in rows), dtype=np.float64, count=n)
    fb_like = np.fromiter((r['front_back_like'] for r in rows), dtype=np.float64, count=n)
    lr_like = np.fromiter((r['left_right_like'] for r in rows), dtype=np.float64, count=n)
    elev_abs = np.fromiter((r['predicted_elevation_abs_deg'] for r in rows), dtype=np.float64, count=n)
    true_sector = (((truth_deg + 45.0) % 360.0) // 90.0).astype(np.int64)
    predicted_sector = (((pred_deg + 45.0) % 360.0) // 90.0).astype(np.int64)
    matrix = np.zeros((4, 4), dtype=int)
    np.add.at(matrix, (true_sector, predicted_sector), 1)
    return dict(frames=n, azimuth_mae_deg=float(error.mean()),
        angle_3d_mae_deg=float(angle_3d.mean()),
        median_azimuth_error_deg=float(np.median(error)),
        p90_azimuth_error_deg=float(np.quantile(error, .9)),
        within_20_deg_fraction=float(np.mean(error <= 20)),
        above_90_deg_fraction=float(np.mean(error > 90)),
        front_back_like_fraction=float(fb_like.mean()),
        left_right_like_fraction=float(lr_like.mean()),
        mean_abs_predicted_elevation_deg=float(elev_abs.mean()),
        true_row_predicted_column_front_right_back_left=matrix.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference-test', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = p.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested (--device cuda), but torch.cuda.is_available() is False')
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    fingerprints = {s: _sha256_file(args.dataset / f'manifest_{s}.jsonl')
                    for s in ['train', 'validation', 'test']}
    if fingerprints != saved['dataset_fingerprint']:
        raise ValueError('Dataset manifests differ from checkpoint')
    distance_scale = float(saved['config'].get('distance_scale', 100.))
    model = PaperSELD(ModelConfig(**saved['model_config'])).to(args.device).eval()
    model.load_state_dict(saved['model'])
    normalizer = FeatureNormalizer(**saved['normalizer'])
    report = dict(checkpoint_epoch_zero_based=saved['epoch'], checkpoint_epoch_one_based=saved['epoch']+1,
        checkpoint_sha256=_sha256_file(args.checkpoint),
        dataset_fingerprint=fingerprints, threshold=.5,
        scope='Post-hoc frozen-model diagnosis; existing test has been inspected. No tuning, fitting or checkpoint selection.',
        eligibility='Valid, detected, exactly one external source of this class; other classes or self may overlap. Highest xyz-norm track, never truth-based track selection.',
        front_back_like_rule='Azimuth error >60 degrees and error after reflecting predicted y <30 degrees; diagnostic heuristic, not proof of acoustic cause.',
        left_right_like_rule='Azimuth error >60 degrees and error after reflecting predicted x <30 degrees.',
        yaw_rule='Absolute unwrapped listener yaw rate at bin midpoint; observational subsets, not controlled comparisons.',
        splits={})
    for split in ['validation', 'test']:
        dataset = SyntheticScenes(args.dataset, split,
            distance_scale=saved['config'].get('distance_scale', 100.), normalizer=normalizer)
        views = {}
        for row in dataset.rows:
            scene = json.loads((args.dataset / row['recipe_file']).read_text(encoding='utf-8'))
            view = scene['listener_view']
            time = np.asarray(view['time'])
            yaw = np.asarray(view['yaw_degrees_unwrapped'])
            views[row['id']] = (time, np.abs(np.gradient(yaw, time)))
        records = {c: [] for c in CLASSES}
        with torch.inference_mode():
            for batch_number, batch in enumerate(DataLoader(dataset, batch_size=8, num_workers=0, shuffle=False)):
                raw = model(batch['features'].to(args.device))['accddoa'].cpu()
                scores = torch.linalg.vector_norm(raw[..., :3], dim=-1)
                confidence, index = scores.max(dim=2)
                chosen = raw.gather(2, index[:, :, None, :, None].expand(-1, -1, 1, -1, 4)).squeeze(2)
                eligible = (confidence >= .5) & (batch['counts'] == 1) & (batch['mask'] > 0)
                if 'localization_mask' in batch:
                    eligible &= batch['localization_mask'][:, :, 0, :] > 0
                for cls, name in enumerate(CLASSES):
                    coords = torch.nonzero(eligible[..., cls])
                    if not len(coords):
                        continue
                    b_idx = coords[:, 0]
                    f_idx = coords[:, 1]
                    pred_arr = chosen[b_idx, f_idx, cls, :3].numpy().astype(np.float64)
                    truth_arr = batch['target'][b_idx, f_idx, 0, cls, :3].numpy().astype(np.float64)
                    pred_arr /= np.maximum(np.linalg.norm(pred_arr, axis=-1, keepdims=True), 1e-12)
                    truth_arr /= np.maximum(np.linalg.norm(truth_arr, axis=-1, keepdims=True), 1e-12)
                    pred_angles = np.degrees(np.arctan2(pred_arr[:, 0], pred_arr[:, 1])) % 360.0
                    true_angles = np.degrees(np.arctan2(truth_arr[:, 0], truth_arr[:, 1])) % 360.0
                    errors = circular_error(pred_angles, true_angles)
                    dots = np.clip(np.sum(pred_arr * truth_arr, axis=-1), -1.0, 1.0)
                    angle_3d_errors = np.degrees(np.arccos(dots))
                    elev_abs_degs = np.abs(np.degrees(np.arcsin(np.clip(pred_arr[:, 2], -1.0, 1.0))))
                    fb_likes = (errors > 60.0) & (circular_error(180.0 - pred_angles, true_angles) < 30.0)
                    lr_likes = (errors > 60.0) & (circular_error(-pred_angles, true_angles) < 30.0)
                    true_dists = batch['target'][b_idx, f_idx, 0, cls, 3].numpy().astype(np.float64) * distance_scale
                    self_veh = (batch['self_target'][b_idx, f_idx, 1] > 0).numpy()
                    b_list = b_idx.tolist()
                    f_list = f_idx.tolist()
                    for k, (b, f) in enumerate(zip(b_list, f_list)):
                        sid = batch['scene_id'][b]
                        at = float(batch['start_seconds'][b]) + (f + .5) * .1
                        vt, speed = views[sid]
                        records[name].append(dict(scene_id=sid, time_seconds=at,
                            truth_deg=float(true_angles[k]), predicted_deg=float(pred_angles[k]),
                            azimuth_error_deg=float(errors[k]),
                            angle_3d_error_deg=float(angle_3d_errors[k]),
                            predicted_elevation_abs_deg=float(elev_abs_degs[k]),
                            front_back_like=bool(fb_likes[k]),
                            left_right_like=bool(lr_likes[k]),
                            yaw_speed_deg_s=float(np.interp(at, vt, speed)),
                            true_distance_units=float(true_dists[k]),
                            self_vehicle_present=bool(self_veh[k])))
                if batch_number % 6 == 0:
                    print(f'{split}: {min((batch_number+1)*8,len(dataset))}/{len(dataset)} windows', flush=True)
        summary = {}
        for name, rows in records.items():
            by_scene = {sid: [] for sid in views}
            for r in rows:
                by_scene[r['scene_id']].append(r)
            groups = {
                'yaw_below_5_deg_s': [r for r in rows if r['yaw_speed_deg_s'] < 5],
                'yaw_5_to_30_deg_s': [r for r in rows if 5 <= r['yaw_speed_deg_s'] < 30],
                'yaw_at_least_30_deg_s': [r for r in rows if r['yaw_speed_deg_s'] >= 30],
                'distance_below_40_units': [r for r in rows if r['true_distance_units'] < 40],
                'distance_40_to_100_units': [r for r in rows if 40 <= r['true_distance_units'] < 100],
                'distance_at_least_100_units': [r for r in rows if r['true_distance_units'] >= 100],
                'self_vehicle_present': [r for r in rows if r['self_vehicle_present']],
                'self_vehicle_absent': [r for r in rows if not r['self_vehicle_present']],
            }
            summary[name] = dict(overall=summarize(rows), subsets={k: summarize(v) for k, v in groups.items()},
                per_scene={sid: summarize(by_scene[sid]) for sid in views})
        report['splits'][split] = summary
    reference = json.loads(args.reference_test.read_text(encoding='utf-8'))
    if reference['checkpoint_epoch'] != saved['epoch']:
        raise ValueError('Reference test checkpoint epoch mismatch')
    if reference['checkpoint_sha256'] != saved.get('training_checkpoint_sha256', report['checkpoint_sha256']):
        raise ValueError('Reference test checkpoint SHA-256 mismatch')
    for name in CLASSES:
        expected = reference['diagnostics']['external']['per_class'][name]['conditional_localization']
        actual = report['splits']['test'][name]['overall']
        if actual['frames'] != expected['detected_single_source_frames']:
            raise ValueError(f'Frame count mismatch for {name}: {actual} vs {expected}')
        if abs(actual['angle_3d_mae_deg'] - expected['angular_mae_degrees']) >= .002:
            raise ValueError(f'3D angular MAE mismatch for {name}: {actual} vs {expected}')
    report['existing_test_metric_reproduced'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output.with_suffix(args.output.suffix + '.tmp')
    tmp_output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp_output.replace(args.output)
    print(json.dumps({split: {c: v['overall'] for c, v in classes.items()}
                      for split, classes in report['splits'].items()}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
