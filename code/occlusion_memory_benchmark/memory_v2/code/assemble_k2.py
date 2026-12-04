"""Assemble the k = 2 dataset videos from the renders of render_k2.slurm, then verify them (run through Slurm).

For one layout (--layout), and each timing (normal, pause16), camera path (orbit, translation) and occluder setting:
  1. occluders on: hidden window = frames where both targets have 0 visible pixels in every world's ID pass AND, in RGB,
     every pair of worlds differs by at most 4/255. Each frame in the window is replaced by the rounded per-pixel mean of
     the four worlds (no world is favoured), so hidden frames carry no information about the world.
     occluders off: no window (the objects are visible); the change is seen at frame 32.
  2. 16 videos: history world h for frames 0-31, ending world f for frames 32-63 (h, f in W0..W3).
  3. Lossless encoding (libx264rgb, qp 0, rgb24), decoded again with ffmpeg.
Checks (all written to check.json): decoded frames equal the intended frames byte for byte; window frames identical in
all 16 videos; frames 31 and 32 (the switch from history to ending) inside the window when occluders are on.
Writes dataset_k2/videos/<layout>/<timing>/<path>/occ_<on|off>/<h>_<f>.mp4 and dataset_k2/videos/<layout>/check.json.
--root and --timings reuse it for other datasets (set-size series: --root .../dataset_sizes --timings normal).
"""
import argparse
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

ROOT = Path('occlusion_memory_benchmark/memory_v2/dataset_k2')
FFMPEG = '.local/video/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
TIMINGS, PATHS, WORLDS, OCCS = ('normal', 'pause16'), ('orbit', 'translation'), ('W0', 'W1', 'W2', 'W3'), ('on', 'off')
N, FORK, W = 64, 32, 512
MAX_SHARED_DIFF = 4


def encode(frames, path):
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{W}',
                    '-framerate', '8', '-i', '-', '-c:v', 'libx264rgb', '-qp', '0', '-preset', 'medium', '-pix_fmt', 'rgb24', str(path)],
                   input=np.stack(frames).astype(np.uint8).tobytes(), check=True)


def decode(path):
    raw = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, W, W, 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--layout', required=True)
    ap.add_argument('--root', default=str(ROOT), help='dataset folder holding renders/ (default: the k = 2 dataset)')
    ap.add_argument('--timings', nargs='+', default=list(TIMINGS)); a = ap.parse_args()
    root = Path(a.root); out_root = root / 'videos' / a.layout
    res = {}
    for timing, path, occ in itertools.product(a.timings, PATHS, OCCS):
        src = root / 'renders' / a.layout / timing / path
        rec = {w: json.loads((src / f'{w}_{occ}' / 'record.json').read_text()) for w in WORLDS}
        img = {w: np.stack([np.asarray(Image.open(src / f'{w}_{occ}' / 'rgb' / f'frame_{i:03d}.png').convert('RGB')) for i in range(N)])
               for w in WORLDS}
        id_hidden = [i for i in range(N) if all(v['visible_px'] == 0 for w in WORLDS for v in rec[w]['frames'][str(i)].values())]
        window = [i for i in id_hidden
                  if max(int(np.abs(img[x][i].astype(np.int16) - img[y][i]).max()) for x, y in itertools.combinations(WORLDS, 2)) <= MAX_SHARED_DIFF]
        shared = {i: np.rint(np.mean([img[w][i].astype(np.float64) for w in WORLDS], axis=0)).astype(np.uint8) for i in window}
        folder = out_root / timing / path / f'occ_{occ}'; folder.mkdir(parents=True, exist_ok=True)
        lossless, decoded, sizes = True, {}, []
        for h, f in itertools.product(WORLDS, WORLDS):
            frames = np.stack([shared[i] if i in shared else img[h if i < FORK else f][i] for i in range(N)])
            mp4 = folder / f'{h}_{f}.mp4'
            encode(frames, mp4)
            dec = decode(mp4)
            lossless &= dec.shape == frames.shape and np.array_equal(dec, frames)
            decoded[(h, f)] = dec[sorted(window)] if window else None
            sizes.append(mp4.stat().st_size / 1e6)
        first = next(iter(decoded.values()))
        ident = all(v is None or np.array_equal(v, first) for v in decoded.values())
        key = f'{timing}/{path}/occ_{occ}'
        res[key] = {'id_hidden_frames': id_hidden, 'shared_window': window, 'lossless_round_trip': bool(lossless),
                    'window_identical_in_all_16': bool(ident), 'switch_frames_31_32_in_window': all(i in window for i in (FORK - 1, FORK)),
                    'mb_per_video': sum(sizes) / len(sizes)}
        r = res[key]
        span = (f'{window[0]}-{window[-1]}' if window[-1] - window[0] + 1 == len(window) else str(window)) if window else 'none'
        print(f"{a.layout} {key}: 16 videos; ID-hidden frames {len(id_hidden)}, shared window {len(window)} frames ({span})"
              f"; lossless={r['lossless_round_trip']} window identical={r['window_identical_in_all_16']} "
              f"switch in window={r['switch_frames_31_32_in_window']} {r['mb_per_video']:.2f} MB/video", flush=True)
    (out_root / 'check.json').write_text(json.dumps(res, indent=1) + '\n')
    bad = [k for k, r in res.items() if not r['lossless_round_trip'] or not r['window_identical_in_all_16']
           or (k.endswith('occ_on') and not r['switch_frames_31_32_in_window'])]
    print(f"{a.layout}: {16 * len(res)} videos written; failed checks: {bad if bad else 'none'}", flush=True)
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
