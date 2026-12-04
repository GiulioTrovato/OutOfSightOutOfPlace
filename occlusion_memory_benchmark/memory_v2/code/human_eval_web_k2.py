#!/usr/bin/env python3
"""Build the online (claude.ai artifact) version of the k = 2 human evaluation (run through Slurm, CPU only).

Needs human_eval_k2.py to have run first (it defines the 16 balanced sets and the answer key, dataset_k2/human_eval_key.json).
A published page holds at most 511 files, fewer than the 512 videos, so each set's 32 videos are packed into one file:
  sets/setNN.mp4  segment j (j = 0..31, the set's order in the key) = the 64 frames of video j, then 16 black frames;
                  80 frames = 10 s per segment at 8 fps. Encoding as for the offline copies: H.264 4:2:0 BT.709, every
                  frame a keyframe at fixed quantizer 12, so the page can seek to frame 80 j exactly.
  index.html      memory_v2/code/human_eval_web_k2.html with the trial list inlined (ids, shapes, colour options; no answers).
Checks (build fails otherwise): every set file decodes to 32 x 80 frames; for each group of 16 videos (one layout x timing
x path x occluder setting, spread over different set files) the shared hidden-window frames are identical after decoding.
Output: dataset_k2/human_eval_web/ (published with the Artifact tool; answers go to the artifact's database).
"""
import collections
import json
from pathlib import Path
import subprocess

import numpy as np

from human_eval_k2 import DATA, FFMPEG, QP, N, W, decode

OUT = DATA / 'human_eval_web'
PAD = 16


def encode_set(frames, dst):
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{W}',
                    '-framerate', '8', '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                    '-c:v', 'libx264', '-preset', 'slow', '-qp', str(QP), '-g', '1', '-bf', '0', '-threads', '1',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
                    '-movflags', '+faststart', '-an', str(dst)], input=frames.tobytes(), check=True)


def main():
    key = json.loads((DATA / 'human_eval_key.json').read_text())
    manifest = (DATA / 'human_eval' / 'manifest.js').read_text()
    sets = json.loads(manifest[manifest.index('{'):manifest.rindex('}') + 1])['sets']
    (OUT / 'sets').mkdir(parents=True, exist_ok=True)
    windows = collections.defaultdict(dict)   # group -> {video id: decoded window frames}
    trials, sizes = [], []
    for s, st in enumerate(sets):
        frames = []
        for t in st:
            frames.append(decode(key['videos'][t['id']]['video'])); frames.append(np.zeros((PAD, W, W, 3), np.uint8))
        dst = OUT / 'sets' / f'set{s + 1:02d}.mp4'
        encode_set(np.concatenate(frames), dst); sizes.append(dst.stat().st_size / 1e6)
        dec = decode_all(dst); assert len(dec) == len(st) * (N + PAD), (dst, len(dec))
        for j, t in enumerate(st):
            k = key['videos'][t['id']]
            g = f"{k['layout']}/{k['timing']}/{k['path']}/occ_{k['occluders']}"
            w = key['checks'][g]['shared_window']
            if w:
                windows[g][t['id']] = dec[j * (N + PAD) + np.array(w)]
        trials.append([{**t, 'segment': j} for j, t in enumerate(st)])
        print(f'set {s + 1:2d}: {len(st)} videos -> {dst.name}, {sizes[-1]:.1f} MB', flush=True)
    bad = []
    for g, ws in windows.items():
        first = next(iter(ws.values()))
        if len(ws) != 16 or not all(np.array_equal(v, first) for v in ws.values()):
            bad.append(g)
    print(f'{len(windows)} groups with a hidden window: window identical in all 16 videos (across set files) in '
          f'{len(windows) - len(bad)}; failing: {bad or "none"}', flush=True)
    data = {'version': 'k2-web-v1', 'n_videos': sum(len(t) for t in trials), 'sets': trials, 'fps': 8, 'segment_frames': N + PAD,
            'video_frames': N, 'what_options': json.loads(manifest[manifest.index('{'):manifest.rindex('}') + 1])['what_options']}
    page = (Path(__file__).parent / 'human_eval_web_k2.html').read_text(); assert page.count('/*MANIFEST*/') == 1
    (OUT / 'index.html').write_text(page.replace('/*MANIFEST*/', 'window.HUMAN_EVAL = ' + json.dumps(data) + ';'))
    print(f'wrote {OUT}/index.html and 16 set files, {sum(sizes):.0f} MB in total', flush=True)
    if bad:
        raise SystemExit(1)


def decode_all(path):
    raw = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, W, W, 3)


if __name__ == '__main__':
    main()
