"""Frozen V-JEPA adapter with prefix-only predictions and fixed target banks."""
from dataclasses import replace
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / 'lib'))  # shared V-JEPA interface modules (moved from repo root, 2026-11-05)
from evaluate_hidden_state import PredictiveInterface, load_pretrained_interface
from evaluate_selective_pilot import ObservedSubset


def pilot_interface(repo, checkpoint, device):
    old, loading = load_pretrained_interface(repo, checkpoint, 'vjepa2', device, frames=64)
    plan = replace(old.plan, context_frames=32, score_start_frame=62, score_end_frame=64, sample_step=1)
    new = PredictiveInterface(old.encoder, old.predictor, plan, old.target_encoder, mask_index=1)
    return new, loading


@torch.inference_mode()
def future_targets(interface, suffixes):
    """Only candidate future pixels enter the teacher attention computation.

    Absolute temporal positions stay 32..63. This explicitly differs from the
    original full-video teacher objective and must pass perception controls.
    """
    interface._validate_video(suffixes, 32)
    result = []
    for suffix in suffixes:
        zero = suffix.new_zeros((1, 3, 32, interface.plan.input_size, interface.plan.input_size))
        full = torch.cat((zero, suffix.unsqueeze(0)), dim=2)
        ids = torch.arange(interface.plan.context_tokens, interface.plan.total_tokens, device=full.device)[None]
        value = interface.target_encoder(full, masks=ids)
        assert value.shape == (1, interface.plan.future_tokens, interface.output_width)
        result.append(F.layer_norm(value.float(), (value.shape[-1],), eps=1e-5))
    return torch.cat(result)


def observed_subset(interface, mode):
    if mode == 'full':
        return interface
    spatial = interface.plan.spatial_tokens
    ids = list(range(2 * spatial)) if mode == 'early' else list(range(15 * spatial, 16 * spatial))
    if mode not in ('early', 'last'):
        raise ValueError('Unknown observed subset')
    return ObservedSubset(interface, ids)


def restrict_prefix(prefix, mode):
    if mode == 'full':
        return prefix
    result = torch.zeros_like(prefix)
    if mode == 'early':
        result[:, :, :4] = prefix[:, :, :4]
    elif mode == 'last':
        result[:, :, 30:32] = prefix[:, :, 30:32]
    else:
        raise ValueError('Unknown observed subset')
    return result


def scored_tokens(interface, value):
    start = (interface.plan.score_start_frame - interface.plan.context_frames) // 2 * interface.plan.spatial_tokens
    return value[:, start:start + interface.plan.spatial_tokens].float()


def energy(predictions, targets, roi):
    p = predictions[:, roi].float()
    t = targets[:, roi].float()
    return torch.stack([(p - one[None]).abs().mean((1, 2)) for one in t], dim=1)


@torch.inference_mode()
def contracts(interface, prefix, suffixes):
    """Actual-data checks, including deliberate leaky negative control."""
    torch.manual_seed(20261103)
    video = torch.cat((prefix, suffixes[:1]), dim=2)
    altered = video.clone()
    altered[:, :, 32:] = torch.randn_like(altered[:, :, 32:]) * 2
    a = interface._encode_masked_full_video(video)
    b = interface._encode_masked_full_video(altered)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    p = interface.predict_future(a)
    q = interface.predict_future(b)
    torch.testing.assert_close(p, q, rtol=0, atol=1e-6)
    leaky_a = interface.encoder(video)[:, :interface.plan.context_tokens]
    leaky_b = interface.encoder(altered)[:, :interface.plan.context_tokens]
    leak = float((leaky_a - leaky_b).abs().max())
    assert leak > 1e-6
    del leaky_a, leaky_b
    past = prefix.clone()
    past[:, :, :4] = torch.randn_like(past[:, :, :4])
    past_prediction = interface.predict_future(interface.encode_context(past))
    sensitivity = float((p - past_prediction).abs().max())
    assert sensitivity > 1e-6
    future_ids = torch.arange(interface.plan.context_tokens, interface.plan.total_tokens, device=video.device)[None]
    altered_past = video.clone()
    altered_past[:, :, :32] = torch.randn_like(altered_past[:, :, :32])
    ta = interface.target_encoder(video, masks=future_ids)
    tb = interface.target_encoder(altered_past, masks=future_ids)
    torch.testing.assert_close(ta, tb, rtol=0, atol=1e-6)
    last = observed_subset(interface, 'last')
    la = last.encode_context(prefix)
    lb = last.encode_context(past)
    torch.testing.assert_close(la, lb, rtol=0, atol=1e-6)
    try:
        interface.encode_context(video)
    except ValueError:
        pass
    else:
        raise AssertionError('Full-video context accepted')
    targets = scored_tokens(interface, future_targets(interface, suffixes))
    scores = energy(scored_tokens(interface, p), targets, list(range(interface.plan.spatial_tokens)))
    order = [2, 0, 3, 1]
    torch.testing.assert_close(energy(scored_tokens(interface, p), targets[order], list(range(256))), scores[:, order], rtol=0, atol=1e-7)
    assert all(not x.requires_grad for m in (interface.encoder, interface.predictor) for x in m.parameters())
    return {'status': 'passed_actual_data_contracts', 'future_context_max_abs_difference': float((a-b).abs().max()),
            'future_prediction_max_abs_difference': float((p-q).abs().max()),
            'teacher_omitted_past_max_abs_difference': float((ta-tb).abs().max()),
            'last_tubelet_omitted_past_max_abs_difference': float((la-lb).abs().max()),
            'observed_past_prediction_effect': sensitivity, 'deliberately_leaky_encoder_effect': leak,
            'full_video_context_rejected': True, 'candidate_permutation_invariance': True,
            'all_parameters_frozen': True, 'prediction_shape': list(p.shape), 'target_shape': list(targets.shape)}
