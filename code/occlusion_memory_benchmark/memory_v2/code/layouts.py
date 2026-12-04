"""k-object memory layouts: geometry, camera paths and analytic checks (plain Python + numpy; also imported by Blender).

Scene (ground level, camera height 0.5 = object mid-height, 60 deg FOV, 512x512):
  * k unit-size targets with distinct shapes and colours, spread over the floor around the centre C = (0, 0),
    at different depths, yaw within +-15 deg (so a cube or pyramid is at most 1.22 units wide on screen);
  * one grey unit cube occluder per target, on the line from the pause camera to that target;
  * the pause pose: camera at (0, -D) looking at C. Both camera paths pass through it and hide all k targets there.
Camera paths, both parametrised by s in [-1, 1] (s = 0 is the pause pose):
  orbit        camera on a circle of radius D around C, always looking at C, angle s * ORBIT_DEG
  translation  camera at (s * L / 2, -D), always looking along +y (as in the pilot)
Timings over 64 frames: normal (constant speed) and pause16 (s reaches 0 at frame 24, holds to 39, continues).
Checks per layout (kept minimal on purpose; approximate: projected 3D bounding boxes rasterised at 512x512,
the renderer re-measures with ID passes):
  * pause pose: every target's box, grown by 2 px, is covered by nearer occluder boxes (all k hidden at once);
  * the two swapped (probed) targets are each at least COME_OUT_FRACTION visible in at least COME_OUT_FRAMES of the
    24 moving frames before the pause (seen before hiding) and of the 24 after it (they come out again), in both
    paths (translation: smallest L in L_CHOICES that does this).
The two movements differ by construction: the orbit turns the view 2 x ORBIT_DEG around the group while it stays
centred; the translation slides the camera sideways without turning (about 2 x atan(L/2/D) of view change).
Recorded but not required: frames in which each target is clearly visible before/after the pause, order swaps.
Generate: python occlusion_memory_benchmark/memory_v2/code/layouts.py --k 4 --count 1 --seed 0   (through Slurm)
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np

OUT = Path('occlusion_memory_benchmark/memory_v2/layouts')
SHAPES = ['cube', 'sphere', 'cylinder', 'cone', 'pyramid', 'torus']  # torus only when k = 6, rendered standing (lying flat it is 0.3 units tall)
COLORS = {'red': 'D91A1A', 'blue': '1A33D9', 'green': '1AA626', 'yellow': 'F2D91A', 'purple': '8C26B3', 'orange': 'F2800D'}
OCCLUDER_RGB = [0.3, 0.3, 0.3]
W = H = 512
FOV = 60.0
FOCAL = W / 2 / math.tan(math.radians(FOV / 2))
D = 10.0
CAM_Z = 0.5
ORBIT_DEG = 45.0
L_CHOICES = (4.0, 5.0, 6.0, 7.0, 8.0)
N, HOLD = 64, (24, 39)
REGION_BY_K = {2: (3.0, 1.8), 3: (3.5, 2.5), 4: (4.0, 3.0), 5: (4.5, 3.0), 6: (5.0, 3.5)}  # targets: |x|, |y| limits
COME_OUT_FRACTION, COME_OUT_FRAMES = 0.5, 2
MIN_GAP = 0.35               # footprint gap between any two objects (units); covers yaw up to ~20 deg
OCC_FRACTIONS = (0.6, 0.55, 0.65, 0.5, 0.7, 0.45)  # occluder distance from the pause camera, as a fraction of the target's


def schedule(timing):
    """s value shown at each of the 64 frames."""
    if timing == 'normal':
        return [-1 + 2 * i / (N - 1) for i in range(N)]
    a, b = HOLD
    return [-1 + i / a if i < a else 0.0 if i <= b else (i - b) / (N - 1 - b) for i in range(N)]


def pose(path, s, L):
    """Camera location, right, up, forward (world vectors) at parameter s."""
    if path == 'orbit':
        th = math.radians(s * ORBIT_DEG)
        loc = (D * math.sin(th), -D * math.cos(th), CAM_Z)
        right, fwd = (math.cos(th), math.sin(th), 0.0), (-math.sin(th), math.cos(th), 0.0)
    else:
        loc, right, fwd = (s * L / 2, -D, CAM_Z), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    return {'location': loc, 'right': right, 'up': (0.0, 0.0, 1.0), 'forward': fwd}


def quaternion_wxyz(p):
    """Blender camera rotation (local -Z = forward, +Y = up) for a pose."""
    r, u, f = p['right'], p['up'], p['forward']
    m = [[r[i], u[i], -f[i]] for i in range(3)]
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        q = math.sqrt(tr + 1) * 2
        out = [q / 4, (m[2][1] - m[1][2]) / q, (m[0][2] - m[2][0]) / q, (m[1][0] - m[0][1]) / q]
    else:
        i = max(range(3), key=lambda k: m[k][k]); j, k = (i + 1) % 3, (i + 2) % 3
        q = math.sqrt(1 + m[i][i] - m[j][j] - m[k][k]) * 2
        out = [0.0] * 4; out[0] = (m[k][j] - m[j][k]) / q; out[i + 1] = q / 4
        out[j + 1] = (m[j][i] + m[i][j]) / q; out[k + 1] = (m[k][i] + m[i][k]) / q
    n = math.sqrt(sum(v * v for v in out))
    return [v / n for v in out]


def project(pt, p):
    d = [a - b for a, b in zip(pt, p['location'])]
    depth = sum(a * b for a, b in zip(d, p['forward']))
    if depth <= 1e-6:
        return None
    return (W / 2 + FOCAL * sum(a * b for a, b in zip(d, p['right'])) / depth,
            H / 2 - FOCAL * sum(a * b for a, b in zip(d, p['up'])) / depth, depth)


def corners(o):
    x, y, _ = o['position']; c, s = math.cos(o['yaw']), math.sin(o['yaw'])
    return [(x + c * dx - s * dy, y + s * dx + c * dy, z) for dx in (-.5, .5) for dy in (-.5, .5) for z in (0.0, 1.0)]


def box(o, p):
    """Screen rectangle (u0, v0, u1, v1) and depth of the object's centre, or None if behind the camera."""
    pts = [project(c, p) for c in corners(o)]
    if any(q is None for q in pts):
        return None
    us, vs = [q[0] for q in pts], [q[1] for q in pts]
    centre = project(o['position'], p)
    return (min(us), min(vs), max(us), max(vs)), centre[2], centre[0]


def raster(rect, grow=0.0):
    m = np.zeros((H, W), bool)
    u0, v0, u1, v1 = rect
    a, b = max(0, int(math.floor(u0 - grow))), min(W, int(math.ceil(u1 + grow)))
    c, d = max(0, int(math.floor(v0 - grow))), min(H, int(math.ceil(v1 + grow)))
    if a < b and c < d:
        m[c:d, a:b] = True
    return m


def visibility(targets, occluders, p, grow=0.0):
    """Approximate unoccluded fraction of each target, and whether it is fully inside the image."""
    objs = [(o, box(o, p)) for o in targets + occluders]
    out = []
    for t in targets:
        bt = box(t, p)
        if bt is None:
            out.append((0.0, False)); continue
        own = raster(bt[0], grow)
        cover = np.zeros_like(own)
        for o, bo in objs:
            if o is not t and bo is not None and bo[1] < bt[1]:
                cover |= raster(bo[0])
        inside = bt[0][0] >= 1 and bt[0][1] >= 1 and bt[0][2] <= W - 1 and bt[0][3] <= H - 1
        out.append((1 - (own & cover).sum() / max(own.sum(), 1), inside))
    return out


def order(targets, p):
    xs = [box(t, p)[2] for t in targets]
    return {(i, j): xs[i] < xs[j] for i, j in itertools.combinations(range(len(targets)), 2)}


def swaps(targets, p0, p1):
    a, b = order(targets, p0), order(targets, p1)
    return sum(a[k] != b[k] for k in a)


def footprint_gap(a, b):
    dx = abs(a['position'][0] - b['position'][0]) - 1.0
    dy = abs(a['position'][1] - b['position'][1]) - 1.0
    return math.hypot(max(0.0, dx), max(0.0, dy))


def clear_counts(targets, occluders, path, L, thr=0.8):
    """Per target: moving frames (pause16 timing) with the target >= thr visible and inside, before and after the pause."""
    out = []
    for ss in ([-1 + i / HOLD[0] for i in range(HOLD[0])], [(i + 1) / (N - 1 - HOLD[1]) for i in range(N - 1 - HOLD[1])]):
        vis = [visibility(targets, occluders, pose(path, s, L)) for s in ss]
        out.append([sum(v[t][0] >= thr and v[t][1] for v in vis) for t in range(len(targets))])
    return out


# k = 2 layout types (one layout each). Shapes are paired so they never share an eye-level silhouette (cube and
# cylinder both look square, cone and pyramid both look triangular); colour pairs avoid close hues (yellow/orange).
# Each type fixes the x and y ranges in which each of the two targets is placed
# and which occluder distances (fraction of the way from the pause camera to the target) are tried.
K2_TYPES = {
    'wide':      {'shapes': ('cube', 'sphere'), 'colors': ('red', 'blue'), 'occ': (0.55, 0.6), 'max_yaw': 5.0,
                  'xy': (((-2.4, -1.9), (0.2, 0.8)), ((1.9, 2.4), (0.2, 0.8)))},         # far apart (3.8-4.8 units), same depth slightly behind the centre, nearly face-on (scan: .scratch/diag/wide_scan.py)
    'staggered': {'shapes': ('cone', 'cylinder'), 'colors': ('yellow', 'purple'), 'occ': (0.6, 0.55, 0.65),
                  'xy': (((-2.2, -1.2), (-2.0, -1.2)), ((1.2, 2.4), (1.4, 2.4)))},       # one near-left, one far-right
    'close':     {'shapes': ('pyramid', 'sphere'), 'colors': ('green', 'orange'), 'occ': (0.45, 0.62, 0.68),
                  'xy': (((-1.3, -0.7), (-0.6, 0.6)), ((0.7, 1.3), (-0.6, 0.6)))},       # side by side, small gap; one big occluder near the camera, one farther (two would collide)
    'in_line':   {'shapes': ('cylinder', 'pyramid'), 'colors': ('red', 'blue'), 'occ': (0.5, 0.55, 0.6, 0.65),
                  'xy': (((-1.6, -0.6), (-2.2, -1.2)), ((0.4, 1.6), (1.2, 2.4)))},       # nearly one behind the other: their order flips during the orbit
}
NORMAL_HIDDEN_FRAMES = (30, 31, 32, 33)  # normal timing: all targets hidden here, in both geometries (history switches to ending at 32)


def try_layout(k, rng, kind=None):
    region = REGION_BY_K[k]
    shapes, colors = rng.sample(SHAPES if k == 6 else SHAPES[:5], k), rng.sample(list(COLORS), k)
    if kind:
        ty = K2_TYPES[kind]; shapes, colors = list(ty['shapes']), list(ty['colors'])
        if rng.random() < 0.5:  # which shape goes left
            shapes, colors = shapes[::-1], colors[::-1]
    targets = []
    for i in range(k):
        for _ in range(300):
            pos = [rng.uniform(-region[0], region[0]), rng.uniform(-region[1], region[1]), 0.5]
            if kind:
                (x0, x1), (y0, y1) = K2_TYPES[kind]['xy'][i]; pos = [rng.uniform(x0, x1), rng.uniform(y0, y1), 0.5]
            max_yaw = K2_TYPES[kind].get('max_yaw', 15.0) if kind else 15.0
            t = {'id': f'target_{i}', 'shape': shapes[i], 'color': colors[i], 'position': pos, 'yaw': math.radians(rng.uniform(-max_yaw, max_yaw))}
            if all(footprint_gap(t, u) >= MIN_GAP for u in targets):
                targets.append(t); break
        else:
            return None, 'targets do not fit'
    cam = (0.0, -D)
    occluders = []
    for i, t in enumerate(targets):
        for f in (K2_TYPES[kind]['occ'] if kind else OCC_FRACTIONS):
            pos = [cam[0] + f * (t['position'][0] - cam[0]), cam[1] + f * (t['position'][1] - cam[1]), 0.5]
            o = {'id': f'occluder_{i}', 'shape': 'cube', 'color': 'gray', 'position': pos,
                 'yaw': -math.atan2(t['position'][0] - cam[0], t['position'][1] - cam[1])}
            if all(footprint_gap(o, u) >= MIN_GAP for u in targets + occluders):
                occluders.append(o); break
        else:
            return None, 'occluders collide'
    p0 = pose('orbit', 0.0, 0.0)
    if any(v > 0 for v, _ in visibility(targets, occluders, p0, grow=2.0)):
        return None, 'not all hidden at pause pose'
    normal = schedule('normal')
    i, j = sorted(rng.sample(range(k), 2))
    # worlds W2/W3 put each probed target at the other's position (keeping its own shape and yaw): check that geometry too
    swapped = [dict(t) for t in targets]; swapped[i]['position'], swapped[j]['position'] = targets[j]['position'], targets[i]['position']
    if any(v > 0 for v, _ in visibility(swapped, occluders, p0, grow=2.0)):
        return None, 'not all hidden at pause pose (positions swapped)'

    rec = {'k': k, 'targets': targets, 'occluders': occluders, 'D': D, 'orbit_deg': ORBIT_DEG, 'cam_z': CAM_Z, 'probed_pair': [i, j]}

    def come_out(path, L):
        """Frames with each swapped target >= COME_OUT_FRACTION visible: [before i, before j, after i, after j]."""
        before, after = clear_counts(targets, occluders, path, L, COME_OUT_FRACTION)
        return [before[i], before[j], after[i], after[j]]
    def hidden_normal(path, L):
        """Normal timing: frames in which every target is hidden (box grown by 2 px) in both geometries, and whether NORMAL_HIDDEN_FRAMES are among them."""
        hid = [f for f, s in enumerate(normal) if all(v <= 0 for tt in (targets, swapped) for v, _ in visibility(tt, occluders, pose(path, s, L), grow=2.0))]
        return hid, all(f in hid for f in NORMAL_HIDDEN_FRAMES)
    hid, ok = hidden_normal('orbit', 0.0)
    if not ok:
        return None, 'orbit: not all hidden at frames 30-33 of the normal timing'
    co = come_out('orbit', 0.0)
    if min(co[:2]) < COME_OUT_FRAMES:
        return None, 'orbit: a swapped target is not seen before the pause'
    if min(co[2:]) < COME_OUT_FRAMES:
        return None, 'orbit: a swapped target does not come out'
    ends = [pose('orbit', s, 0.0) for s in (-1.0, 1.0)]
    rec['orbit'] = {'L': 0.0, 'normal_all_hidden_frames': hid, 'swapped_targets_visible_frames_before_i_j_after_i_j': co,
                    'clear_frames_before_after_all_targets': clear_counts(targets, occluders, 'orbit', 0.0),
                    'order_swaps_start_to_pause_and_pause_to_end': [swaps(targets, ends[0], p0), swaps(targets, p0, ends[1])]}
    for L in L_CHOICES:
        co = come_out('translation', L); hid, ok = hidden_normal('translation', L)
        if min(co) >= COME_OUT_FRAMES and ok:
            rec['translation'] = {'L': L, 'normal_all_hidden_frames': hid, 'view_turn_deg': 2 * math.degrees(math.atan(L / 2 / D)), 'swapped_targets_visible_frames_before_i_j_after_i_j': co,
                                  'clear_frames_before_after_all_targets': clear_counts(targets, occluders, 'translation', L)}
            break
    else:
        return None, 'translation: a swapped target is not seen before, does not come out, or not hidden at frames 30-33 (normal)'
    return rec, 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, required=True); ap.add_argument('--count', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--kind', choices=list(K2_TYPES), help='k = 2 layout type (named layout file k2_<kind>.json)')
    a = ap.parse_args()
    assert a.kind is None or a.k == 2
    OUT.mkdir(parents=True, exist_ok=True)
    made, tries, reasons = 0, 0, {}
    while made < a.count:
        seed = 20261112_000 + a.k * 100_000 + a.seed * 1000 + tries
        if a.kind:
            seed += 10_000 * (list(K2_TYPES).index(a.kind) + 1)
        rec, why = try_layout(a.k, random.Random(seed), a.kind); tries += 1
        reasons[why] = reasons.get(why, 0) + 1
        if rec is None:
            if tries > 20000:
                raise SystemExit(f'no layout after {tries} tries: {reasons}')
            continue
        rec.update(layout_id=f'k2_{a.kind}' if a.kind else f'k{a.k}_{a.seed + made:02d}', kind=a.kind, seed=seed, tries=tries)
        i, j = rec['probed_pair']
        (OUT / f"{rec['layout_id']}.json").write_text(json.dumps(rec, indent=1, default=lambda o: o.item()) + '\n')
        print(f"layout {rec['layout_id']}: seed {seed}, {tries} tries {reasons}; translation L={rec['translation']['L']}; "
              f"orbit order swaps {rec['orbit']['order_swaps_start_to_pause_and_pause_to_end']}; probed pair {i},{j}; "
              f"shapes {[t['shape'] + '/' + t['color'] for t in rec['targets']]}", flush=True)
        made += 1


if __name__ == '__main__':
    main()
