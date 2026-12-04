#!/usr/bin/env python3
"""Build the human-evaluation package for the k = 2 dataset (run through Slurm, CPU only; see human_eval_k2.slurm).

Output folder dataset_k2/human_eval/ (self-contained: copy it anywhere and open index.html):
  videos/<id>.mp4  browser-playable copy of each of the 512 videos. The dataset videos are lossless RGB H.264, which
                   browsers do not play, so each is re-encoded as H.264 4:2:0 (BT.709), every frame a keyframe (-g 1) at
                   a fixed quantizer (-qp 12). Intra-only + fixed quantizer: identical input frames give identical output
                   frames, so the shared hidden window stays identical in all 16 videos of a group (checked after
                   decoding; the build fails otherwise). Ids are random, so file names do not reveal the answer.
  manifest.js      window.HUMAN_EVAL = {sets: [[trial, ...] x 16], ...}; a trial = {id, shapes, colors}, no answers.
  index.html       the evaluation page (memory_v2/code/human_eval_k2.html with manifest.js inlined; --page-only
                   rebuilds just this file).
Answer key (kept outside the folder, so it is not shipped to participants): dataset_k2/human_eval_key.json.

Sets: 16 sets of 32 videos. Each set holds one video per cell timing x path x occluders x relation (8 conditions x
4 relations: nothing, colours, places, both), so a set is balanced; across the 16 sets every video appears exactly once.
Within a cell (4 layouts x 4 histories) set s takes layout (s + c) % 4 and history (s // 4 + c) % 4, c = cell index,
so each set also has 8 videos per layout. A participant does one set (~32 videos, ~10 minutes).
"""
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path('occlusion_memory_benchmark/memory_v2')
DATA = ROOT / 'dataset_k2'
OUT = DATA / 'human_eval'
FFMPEG = '.local/video/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
LAYOUTS = ('k2_wide', 'k2_staggered', 'k2_close', 'k2_in_line')
CONDS = [(t, p, o) for t in ('normal', 'pause16') for p in ('orbit', 'translation') for o in ('on', 'off')]
WORLDS = ('W0', 'W1', 'W2', 'W3')
WHAT = ['Nothing changed', 'They swapped colors', 'They swapped places', 'They swapped places and colors']
N, W, QP = 64, 512, 12


def decode(path):
    raw = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         check=True, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, W, W, 3); assert len(a) == N, (path, len(a))
    return a


def encode_web(src, dst):
    subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(src),
                    '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                    '-c:v', 'libx264', '-preset', 'slow', '-qp', str(QP), '-g', '1', '-bf', '0', '-threads', '1',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
                    '-movflags', '+faststart', '-an', str(dst)], check=True)


def world_objects(layout, world):
    t = [dict(x) for x in layout['targets']]; i, j = layout['probed_pair']
    if world in ('W1', 'W3'):
        t[i]['color'], t[j]['color'] = t[j]['color'], t[i]['color']
    if world in ('W2', 'W3'):
        t[i]['position'], t[j]['position'] = t[j]['position'], t[i]['position']
    return t


def write_page():
    """index.html = the page with manifest.js inlined, so it works as a single file next to videos/."""
    page = (ROOT / 'code' / 'human_eval_k2.html').read_text(); assert page.count('/*MANIFEST*/') == 1
    (OUT / 'index.html').write_text(page.replace('/*MANIFEST*/', (OUT / 'manifest.js').read_text().strip()))


def main():
    if '--page-only' in sys.argv:  # rebuild index.html from the existing manifest.js (no re-encoding)
        return write_page()
    (OUT / 'videos').mkdir(parents=True, exist_ok=True)
    lays = {l: json.loads((ROOT / 'layouts' / f'{l}.json').read_text()) for l in LAYOUTS}
    key, checks, sizes = {}, {}, []
    for l, (t, p, o) in itertools.product(LAYOUTS, CONDS):
        group = DATA / 'videos' / l / t / p / f'occ_{o}'
        window = json.loads((DATA / 'videos' / l / 'check.json').read_text())[f'{t}/{p}/occ_{o}']['shared_window']
        first = None; same = True; max_err = 0
        for h, f in itertools.product(WORLDS, WORLDS):
            src = group / f'{h}_{f}.mp4'
            vid = hashlib.sha256(f'human-eval-k2/{src}'.encode()).hexdigest()[:12]
            dst = OUT / 'videos' / f'{vid}.mp4'
            encode_web(src, dst); sizes.append(dst.stat().st_size / 1e6)
            web, ref = decode(dst), decode(src)
            max_err = max(max_err, int(np.abs(web.astype(np.int16) - ref).max()))
            if window:
                w = web[window]
                if first is None:
                    first = w
                same &= bool(np.array_equal(w, first))
            hist, end = world_objects(lays[l], h), world_objects(lays[l], f)
            rel = int(h[1]) ^ int(f[1])
            key[vid] = {'video': str(src), 'layout': l, 'timing': t, 'path': p, 'occluders': o, 'history': h, 'ending': f,
                        'relation': rel, 'truth': {'what': WHAT[rel], 'change': 'yes' if rel else 'no',
                                                   **{f'start_{x["shape"]}': x['color'] for x in hist},
                                                   **{f'end_{x["shape"]}': x['color'] for x in end}}}
        checks[f'{l}/{t}/{p}/occ_{o}'] = {'shared_window': window, 'window_identical_in_all_16_after_web_encoding': same,
                                          'max_abs_rgb_error_vs_lossless': max_err}
        print(f'{l} {t}/{p}/occ_{o}: 16 videos encoded; window ({len(window)} frames) identical in all 16: {same}; '
              f'max |RGB error| vs lossless {max_err}/255', flush=True)
    bad = [k for k, c in checks.items() if not c['window_identical_in_all_16_after_web_encoding']]
    # balanced sets
    by_cell = {}
    for vid, k in key.items():
        by_cell.setdefault((k['timing'], k['path'], k['occluders'], k['relation']), {})[(k['layout'], k['history'])] = vid
    cells = sorted(by_cell)
    sets = []
    for s in range(16):
        trials = []
        for c, cell in enumerate(cells):
            l = LAYOUTS[(s + c) % 4]; h = WORLDS[(s // 4 + c) % 4]
            vid = by_cell[cell][(l, h)]
            lay = lays[l]
            trials.append({'id': vid, 'shapes': [x['shape'] for x in lay['targets']], 'colors': sorted(x['color'] for x in lay['targets'])})
            key[vid]['set'] = s
        sets.append(trials)
    assert sorted(v for st in sets for v in (x['id'] for x in st)) == sorted(key), 'sets do not cover every video exactly once'
    manifest = {'version': 'k2-v1', 'n_videos': len(key), 'sets': sets, 'what_options': WHAT, 'fps': 8}
    (OUT / 'manifest.js').write_text('window.HUMAN_EVAL = ' + json.dumps(manifest) + ';\n')
    write_page()
    (OUT / 'results').mkdir(exist_ok=True)
    (DATA / 'human_eval_key.json').write_text(json.dumps({'encoding': f'libx264 yuv420p bt709 intra-only qp {QP}', 'checks': checks,
                                                          'videos': key}, indent=1) + '\n')
    print(f'{len(key)} videos, {sum(sizes):.0f} MB total ({np.mean(sizes):.2f} MB/video), 16 sets of 32; '
          f'groups whose window differs after encoding: {bad or "none"}', flush=True)
    if bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
