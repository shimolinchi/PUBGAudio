"""Offline five-second inference; raw ADPIT tracks can contain duplicated detections."""
import argparse
import json
from pathlib import Path
import math
import wave
import numpy as np
import torch
from .features import extract,FeatureNormalizer
from .model import ModelConfig,PaperSELD
from .dataset import read_crop
from .confidence import load_calibration, presence_predictions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--calibration',type=Path,help='Optional class-presence calibration fitted for this exact checkpoint')
    args=p.parse_args(); torch.set_num_threads(args.threads)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    calibration=load_calibration(args.calibration,args.checkpoint)
    config=ModelConfig(**checkpoint['model_config'])
    model=PaperSELD(config).eval(); model.load_state_dict(checkpoint['model'])
    normalize=FeatureNormalizer(**checkpoint['normalizer'])
    with wave.open(str(args.audio),'rb') as w:
        rate=w.getframerate()
        nframes=w.getnframes()
        seconds=nframes/rate
        if seconds<5 or abs(seconds/5-round(seconds/5))>1e-6:
            raise ValueError('Use a whole number of five-second windows; tail padding is not implemented')
        if w.getnchannels()!=2 or w.getsampwidth()!=2:
            raise ValueError('Dataset must be stereo PCM16')
        n_windows=round(seconds/5)
        crop_frames=round(5.*rate)
        if n_windows*crop_frames>nframes:
            raise ValueError('Crop exceeds recording')
        raw_pcm=np.frombuffer(w.readframes(n_windows*crop_frames),dtype='<i2').reshape(n_windows,crop_frames,2)
    distance_scale=checkpoint['config'].get('distance_scale',100.)
    frames=[]
    batch_size=16
    with torch.inference_mode():
        for batch_start in range(0, n_windows, batch_size):
            batch_end=min(n_windows, batch_start + batch_size)
            feat_batch=torch.stack([
                normalize(extract(raw_pcm[w_idx].astype(np.float32)/32768, rate))
                for w_idx in range(batch_start, batch_end)
            ], dim=0)
            out=model(feat_batch)
            if 'accddoa' in out:
                raw_batch=out['accddoa'].numpy()
            else:
                raw_batch=np.concatenate([
                    out['accdoa'].numpy(), out['distance'].numpy()[...,None]
                ], axis=-1)[:,:,None]
            own_batch=out['self_logits'].sigmoid().tolist() if 'self_logits' in out else None
            activities_batch=np.linalg.norm(raw_batch[...,:3], axis=-1)
            azimuths_batch=np.degrees(np.arctan2(raw_batch[...,0], raw_batch[...,1])) % 360.0
            distances_batch=raw_batch[...,3] * distance_scale
            scores_batch=activities_batch.max(axis=2)

            for b_offset in range(batch_end - batch_start):
                win_idx=batch_start + b_offset
                start=win_idx*5.
                raw=raw_batch[b_offset]
                own=own_batch[b_offset] if own_batch is not None else [[]]*len(raw)
                win_act=activities_batch[b_offset]
                win_az=azimuths_batch[b_offset]
                win_dist=distances_batch[b_offset]
                win_scores=scores_batch[b_offset]
                for i,tracks in enumerate(raw):
                    predictions=[]
                    raw_lists=tracks.tolist()
                    act_i=win_act[i]
                    az_i=win_az[i]
                    dist_i=win_dist[i]
                    for slot,classes in enumerate(raw_lists):
                        for cls,value_list in enumerate(classes):
                            predictions.append(dict(slot=slot,class_index=cls,
                                activity_vector_norm=float(act_i[slot, cls]),
                                azimuth_degrees=float(az_i[slot, cls]),
                                distance_units=float(dist_i[slot, cls]),
                                raw_xyzd=value_list,direction_confidence=None,distance_confidence=None))
                    scores=win_scores[i]
                    frames.append(dict(start_seconds=round(start+i*.1,4),raw_external_tracks=predictions,
                        self_probabilities=own[i],
                        external_class_predictions=presence_predictions(scores,'external',calibration),
                        self_class_predictions=presence_predictions(own[i],'self',calibration)))
    result=dict(audio=str(args.audio),checkpoint=str(args.checkpoint),hop_seconds=.1,
        noncausal_window_seconds=5.,adpit_tracks_not_deduplicated=True,real_game_accuracy_not_evaluated=True,
        confidence_schema='class-presence-v1',probability_scope=calibration['scope'] if calibration else None,
        calibration_file=str(args.calibration) if args.calibration else None,
        legacy_self_probabilities_are_uncalibrated=True,
        position_estimates_have_no_calibrated_uncertainty=True,frames=frames)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp_out=args.output.with_name(f'{args.output.name}.tmp')
    tmp_out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp_out.replace(args.output)
    print(json.dumps(dict(frames=len(frames),output=str(args.output))))


if __name__=='__main__':
    main()
