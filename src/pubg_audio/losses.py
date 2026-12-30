"""Auxiliary duplicating PIT for up to three same-class external sources.

For two sources the six onto mappings to three tracks are considered; a single
source is duplicated on all tracks; three sources use all six permutations.
Distance is zero on inactive targets, as in the single-task paper output.
"""
import itertools
import torch
from torch.nn import functional as F

_ADPIT_CHOICES_2 = tuple(p for p in itertools.product(range(2), repeat=3) if len(set(p)) == 2)
_ADPIT_CHOICES_3 = tuple(itertools.permutations(range(3)))


def masked_mean(value, mask):
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def adpit_loss(prediction, target, active_count, mask, error='mse'):
    # prediction/target: B,T,N=3,C,4. active_count/mask: B,T,C.
    if prediction.shape != target.shape or prediction.shape[2] != 3:
        raise ValueError('ADPIT target shape mismatch')
    if torch.any((active_count < 0) | (active_count > 3)):
        raise ValueError('At most three sources per class')
    # Evaluate all 3x3 (pred_track, target_slot) pairs once instead of 13*3 = 39 redundant slices.
    pair_delta = prediction[:, :, :, None] - target[:, :, None, :]
    pair_err = (pair_delta.square() if error == 'mse' else pair_delta.abs()).sum(dim=-1)
    inv_12 = 1.0 / 12.0
    single_best = (pair_err[:, :, 0, 0] + pair_err[:, :, 1, 0] + pair_err[:, :, 2, 0]) * inv_12
    result = torch.where(active_count <= 1, single_best, torch.zeros_like(active_count, dtype=prediction.dtype))
    for count, choices in ((2, _ADPIT_CHOICES_2), (3, _ADPIT_CHOICES_3)):
        best = torch.stack([
            (pair_err[:, :, 0, q0] + pair_err[:, :, 1, q1] + pair_err[:, :, 2, q2]) * inv_12
            for q0, q1, q2 in choices
        ], dim=0).amin(dim=0)
        result = torch.where(active_count == count, best, result)
    return masked_mean(result, mask)


def spatial_adpit_loss(prediction, batch, config):
    """Match tracks once using the sum of distinct activity/angle/distance terms."""
    target, count, mask = batch['target'], batch['counts'], batch['mask']
    loc = batch.get('localization_mask', (target[..., :3].square().sum(-1) > 0).to(target.dtype))
    norm = torch.linalg.vector_norm(prediction[..., :3], dim=-1)
    direction = F.normalize(prediction[..., :3], dim=-1, eps=1e-4)
    spatial_frames = (loc.sum(dim=2) > 0).to(mask.dtype) * mask
    spatial_scale = mask.sum() / spatial_frames.sum().clamp_min(1)
    activity_w = config.get('activity_weight', 1.)
    direction_w = spatial_scale * config.get('direction_weight', 2.)
    distance_w = spatial_scale * config.get('distance_weight', .2)

    slot_active = (target[..., :3].square().sum(-1) > 0).to(prediction.dtype)
    slot_loc = loc * slot_active
    pair_act = (norm[:, :, :, None, :] - slot_active[:, :, None, :, :]).square()
    pair_ang = (1.0 - (direction[:, :, :, None, :, :] * target[:, :, None, :, :, :3]).sum(-1).clamp(-1.0, 1.0)) * slot_loc[:, :, None, :, :]
    pred_d = prediction[:, :, :, None, :, 3].expand(-1, -1, -1, 3, -1)
    true_d = target[:, :, None, :, :, 3].expand(-1, -1, 3, -1, -1)
    pair_dist = F.smooth_l1_loss(pred_d, true_d, reduction='none') * slot_loc[:, :, None, :, :]
    inv_3 = 1.0 / 3.0

    def candidate_loss(q0, q1, q2):
        activity = (pair_act[:, :, 0, q0] + pair_act[:, :, 1, q1] + pair_act[:, :, 2, q2]) * inv_3
        ang_sum = pair_ang[:, :, 0, q0] + pair_ang[:, :, 1, q1] + pair_ang[:, :, 2, q2]
        dist_sum = pair_dist[:, :, 0, q0] + pair_dist[:, :, 1, q1] + pair_dist[:, :, 2, q2]
        denom = (slot_loc[:, :, q0] + slot_loc[:, :, q1] + slot_loc[:, :, q2]).clamp_min(1.0)
        return activity_w * activity + (direction_w * ang_sum + distance_w * dist_sum) / denom

    result = torch.where(count <= 1, candidate_loss(0, 0, 0), torch.zeros_like(count, dtype=prediction.dtype))
    for n, choices in ((2, _ADPIT_CHOICES_2), (3, _ADPIT_CHOICES_3)):
        best = torch.stack([candidate_loss(q0, q1, q2) for q0, q1, q2 in choices], dim=0).amin(dim=0)
        result = torch.where(count == n, best, result)
    return masked_mean(result, mask)


def training_loss(outputs, batch, self_weight=.5, loss_config=None):
    loss_config = loss_config or {}
    if loss_config.get('mode') == 'spatial_balanced':
        if 'accddoa' not in outputs:raise ValueError('Spatial balanced loss requires the multi-track head')
        external = spatial_adpit_loss(outputs['accddoa'], batch, loss_config)
    elif 'accddoa' in outputs:
        external = adpit_loss(outputs['accddoa'], batch['target'], batch['counts'], batch['mask'])
    else:
        # MT cannot represent multiple sources from one class. Never average them.
        valid = batch['mask'] * (batch['counts'] <= 1)
        target = batch['target'][:, :, 0]
        external = masked_mean((outputs['accdoa'] - target[..., :3]).square().mean(-1), valid)
        external += masked_mean((outputs['distance'] - target[..., 3]).square(), valid)
    own = external * 0
    if 'self_logits' in outputs:
        own = masked_mean(F.binary_cross_entropy_with_logits(outputs['self_logits'], batch['self_target'], reduction='none'), batch['self_mask'])
    return external + loss_config.get('self_weight', self_weight) * own, {'external': external.detach(), 'self': own.detach()}
