#!/usr/bin/env python3
"""Frozen V-JEPA 2-L surprise readout on the k = 2 occlusion-memory videos (the static_baseline_v2 protocol).

One group = one layout x timing x camera path x occluder setting = 16 videos h_f (history world h for frames 0-31,
ending world f for frames 32-63). For each history h:
  pred[h]   = predictor output for the 32 future frames, from the context encoder on frames 0-31 (shared by all h_f)
  T[h, f]   = target encoder on the full 64-frame video h_f, layer-normed, future tokens only
  d[h, f, t] = mean |pred[h] - T[h, f]| over the 256 tokens and 1024 channels of future tubelet t (t = 0..15,
               tubelet t covers frames 32 + 2t and 33 + 2t)
Saved: the full 4 x 4 x 16 array per group, so any window can be read later. Printed summaries:
  all      = mean over the 16 future tubelets;
  visible  = mean over future tubelets that lie entirely after the shared hidden window (occluders on), else = all.
A group passes a readout on history h if the still continuation f = h is the least surprising (row) and, for ending f,
h = f is the least surprising history (column); 'both' requires both (pass criterion agreed in static_baseline_v2).
--dataset sizes: the set-size series (dataset_sizes, 1-5 objects, normal timing); same groups and readout.
Run on a GPU node from the repo root (see eval_vjepa_k2.slurm).
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path('occlusion_memory_benchmark/code').resolve()))
from model_adapter_v1 import pilot_interface  # noqa: E402  (adds the V-JEPA repo to sys.path)

DATASETS = {'k2': Path('occlusion_memory_benchmark/memory_v2/dataset_k2'), 'sizes': Path('occlusion_memory_benchmark/memory_v2/dataset_sizes')}
FFMPEG = '.local/video/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
WORLDS, N, W = ('W0', 'W1', 'W2', 'W3'), 64, 512


def decode(path):
    raw = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, W, W, 3); assert len(a) == N, (path, len(a))
    return [Image.fromarray(x) for x in a]


def counts(E):
    """E: 4 x 4 (history x ending). Row, column and both pass counts out of 4."""
    row = E.argmin(1) == np.arange(4); col = E.argmin(0) == np.arange(4)
    return {'row': int(row.sum()), 'col': int(col.sum()), 'both': int((row & col).sum())}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--repo', type=Path, default=Path('.local/vjepa2')); ap.add_argument('--checkpoint', type=Path, default=Path('.local/models/vitl.pt'))
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--dataset', choices=DATASETS, default='k2')
    a = ap.parse_args(); ROOT = DATASETS[a.dataset]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    I, loading = pilot_interface(a.repo, a.checkpoint, 'cuda')
    from evals.hub.preprocessor import vjepa2_preprocessor
    pre = vjepa2_preprocessor(crop_size=256)
    S, C = I.plan.spatial_tokens, I.plan.context_tokens
    groups = sorted({p.parent for p in (ROOT / 'videos').glob('*/*/*/occ_*/W0_W0.mp4')})[: a.limit or None]
    a.output.mkdir(parents=True, exist_ok=True)
    out_path = a.output / 'groups.json'
    rows = json.loads(out_path.read_text())['groups'] if out_path.exists() else []
    done = {r['group'] for r in rows}
    t0 = time.monotonic()
    for n, g in enumerate(groups):
        layout, timing, path, occ = g.parts[-4:]; key = '/'.join((layout, timing, path, occ))
        if key in done:
            continue
        check = json.loads((ROOT / 'videos' / layout / 'check.json').read_text())[f'{timing}/{path}/{occ}']
        window = check['shared_window'] if occ == 'occ_on' else []
        clips = {}
        for h, f in itertools.product(WORLDS, WORLDS):
            clip = pre(decode(g / f'{h}_{f}.mp4'))[0]
            assert clip.shape[1] == N, clip.shape
            clips[h, f] = clip
        d = torch.zeros(4, 4, 16)
        for i, h in enumerate(WORLDS):
            assert all(torch.equal(clips[h, f][:, :32], clips[h, 'W0'][:, :32]) for f in WORLDS), 'histories differ before frame 32'
            ctx = I.encode_context(clips[h, 'W0'][:, :32][None].cuda())
            pred = I.predict_future(ctx).float()[0]                                   # 4096 x 1024
            for j, f in enumerate(WORLDS):
                T = I.target_encoder(clips[h, f][None].cuda()).float()
                T = F.layer_norm(T, (T.shape[-1],), eps=1e-5)[0, C:]
                d[i, j] = (pred - T).abs().mean(-1).view(16, S).mean(1).cpu()
        after = [t for t in range(16) if not window or 32 + 2 * t > max(window)]
        E = {'all': d.mean(-1).numpy(), 'visible': d[:, :, after].mean(-1).numpy()}
        rec = {'group': key, 'layout': layout, 'timing': timing, 'path': path, 'occluders': occ[4:], 'worlds': list(WORLDS),
               'shared_window': window, 'visible_tubelets': after, 'surprise_per_tubelet': d.tolist(),
               **{f'E_{k}': v.tolist() for k, v in E.items()}, **{f'pass_{k}': counts(v) for k, v in E.items()}}
        rows.append(rec)
        print(f"group {n + 1}/{len(groups)} {key}: window {len(window)} frames; all {rec['pass_all']}; "
              f"visible ({len(after)} tubelets) {rec['pass_visible']}; {time.monotonic() - t0:.0f}s", flush=True)
        out_path.write_text(json.dumps({'loading': loading, 'gpu': torch.cuda.get_device_name(), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                                        'complete': len(rows) == len(groups), 'groups': rows}, indent=1, default=str) + '\n')
    print(f'finished {len(groups)} groups in {time.monotonic() - t0:.0f}s on {torch.cuda.get_device_name()}', flush=True)


if __name__ == '__main__':
    main()
