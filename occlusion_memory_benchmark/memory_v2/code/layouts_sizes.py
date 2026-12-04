"""Set-size series layouts: k = 1, 2, 3, 4, 6 objects built on the same probed pair (run through Slurm, CPU only).

One series per k = 2 layout type (wide, staggered, close, in_line; geometry rules from layouts.K2_TYPES):
  k = 2  the probed pair: two targets placed in the type's ranges, one grey occluder each (as in the k = 2 dataset).
  k = 1  the same scene with one of the pair removed (its occluder stays). The removed object becomes a "ghost": in W1 the
         remaining object takes the ghost's colour, in W2 it moves to the ghost's position, W3 both. Which object stays
         alternates with the type (index 0 for wide/close, 1 for staggered/in_line).
  k = 3, 4, 6  the same pair, camera paths and translation length, plus k - 2 distractor objects (unused shapes and
         colours; never change) each with its own occluder, placed at random in layouts.REGION_BY_K[k].
Occluders: on the line from the pause camera to their object. For the pair every combination of the type's distances is
tried (farthest first); for a distractor see below. Farther occluders (nearer their
object) are tried first: they look smaller, so the objects are hidden for less time and seen for longer.
So within a series only the number of objects changes. Normal timing only (64 frames, constant speed).
Checks (approximate, projected 3D boxes at 512x512 as in layouts.py; the renderer re-measures with ID passes), for every
object, in both geometries the worlds can show (the probed pair at its own positions and with positions exchanged; for
k = 1 the object at its own spot and at the ghost's spot), on both camera paths:
  * hidden: box grown by 2 px fully covered by nearer boxes at the pause pose and at frames 30-33 (history switches at 32);
  * seen (13-14 Nov 2026; the k = 2 dataset asked for 2 frames): the probed object(s) at least SEEN_FRACTION visible and
    fully inside the image in at least 8 of frames 0-29 (before the hiding) and 8 of frames 34-63 (after it), for every k.
    Distractors (k = 3, 4, 6) only have to appear: seen that way in at least MIN_DISTRACTOR_FRAMES frames of the video
    (before + after together), on each path (user, 14 Nov 2026: "as long as they at least appear in the video, the
    important thing is the visibility of the 2 objects that are going to be swapped"). Of the random distractor
    placements, the one showing the pair longest is kept. (13 Nov: a per-half floor for distractors and a 4-frame floor
    for the pair were tried first; a single wall in front of the whole group was also scanned and failed even for k = 2.)
Distractor occluders: the farthest of DISTRACTOR_OCC_FRACTIONS (up to 0.85 of the way to the object) that hides it; a
block near its object covers less of the view, so the object comes out during the translation (with layouts.OCC_FRACTIONS,
at most 0.7, a central distractor showed at most 5% of itself during the whole translation).
The translation length L: the values of layouts.L_CHOICES for which k = 1 and k = 2 pass, longest first (a longer slide
lets the distractors come out); the first one for which every k finds distractors is kept, for the whole series. A base pair is accepted only if distractors are found for every k.
Writes <out>/s<k>_<type>.json. Usage: python layouts_sizes.py --kind wide [--sizes 1,2,3,4,6] [--out dir]   (see layouts_sizes.slurm)
"""
import argparse
import json
from pathlib import Path
import random
import time

import layouts as LY

OUT = Path('occlusion_memory_benchmark/memory_v2/layouts_sizes')
SIZES = (1, 2, 3, 4, 6)
MIN_SEEN_FRAMES, SEEN_FRACTION = 8, 0.5   # probed object(s), k = 1 and 2: 1 s before and 1 s after the hiding
MIN_SEEN_FRAMES_MANY = 8                   # probed pair, k = 3, 4, 6: the same 1 s (see docstring)
MIN_DISTRACTOR_FRAMES = 2                  # distractors: seen in at least 2 frames of the video (before + after together)
HIDDEN_FRAMES = (30, 31, 32, 33)
BEFORE, AFTER = range(0, 30), range(34, 64)
DISTRACTOR_OCC_FRACTIONS = (0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45)  # farthest first: a block near its object hides less of the view
KEEP = {'wide': 0, 'staggered': 1, 'close': 0, 'in_line': 1}
NORMAL = LY.schedule('normal')


def geometries(targets, pair, ghost):
    """The object sets the four worlds can show (only positions matter for visibility)."""
    if ghost is not None:
        return [targets, [dict(targets[0], position=ghost['position'])]]
    i, j = pair
    sw = [dict(t) for t in targets]
    sw[i]['position'], sw[j]['position'] = targets[j]['position'], targets[i]['position']
    return [targets, sw]


def check_path(geos, occluders, path, L):
    """(None, counts) if every object is hidden at the pause and frames 30-33, else (reason, None).
    counts: per geometry, [frames seen before per object, frames seen after per object]."""
    poses = [LY.pose(path, 0.0, L)] + [LY.pose(path, NORMAL[f], L) for f in HIDDEN_FRAMES]
    for g in geos:
        if any(v > 0 for p in poses for v, _ in LY.visibility(g, occluders, p, grow=2.0)):
            return 'not hidden at the pause / frames 30-33', None
    seen = []
    for g in geos:
        counts = []
        for frames in (BEFORE, AFTER):
            vis = [LY.visibility(g, occluders, LY.pose(path, NORMAL[f], L)) for f in frames]
            counts.append([sum(v[t][0] >= SEEN_FRACTION and v[t][1] for v in vis) for t in range(len(g))])
        seen.append(counts)
    return None, seen


def appear(seen, idx):
    """Fewest frames (before + after together, any geometry) in which one of the objects idx is seen."""
    return min(g[0][t] + g[1][t] for g in seen for t in idx)


def fewest(seen, idx):
    """Fewest frames (before or after, any geometry) in which the objects idx are seen."""
    return min(c[t] for g in seen for c in g for t in idx)


def check(scenes, L_choices):
    """scenes: list of (targets, occluders, pair, ghost) that must all pass with the same L. Returns (paths dict, reason)."""
    out = {}
    for path, Ls in (('orbit', [0.0]), ('translation', L_choices)):
        why = None
        for L in Ls:
            res = []
            for targets, occ, pair, ghost in scenes:
                why, seen = check_path(geometries(targets, pair, ghost), occ, path, L)
                if not why and fewest(seen, range(len(targets))) < MIN_SEEN_FRAMES:
                    why = f'an object seen in fewer than {MIN_SEEN_FRAMES} frames before or after'
                if why:
                    break
                res.append(seen)
            if not why:
                out[path] = {'L': L, 'seen_frames': res}
                break
        if why:
            return None, f'{path}: {why}'
    return out, 'ok'


def hidden_orbit(geos, occluders, idx):
    """Objects idx hidden (box grown 2 px) at the pause pose and frames 30-33 of the orbit, in every geometry (quick pre-check)."""
    poses = [LY.pose('orbit', 0.0, 0.0)] + [LY.pose('orbit', NORMAL[f], 0.0) for f in HIDDEN_FRAMES]
    return all(LY.visibility(g, occluders, p, grow=2.0)[i][0] <= 0 for g in geos for p in poses for i in idx)


def occluder(t, i, f):
    cam = (0.0, -LY.D)
    pos = [cam[0] + f * (t['position'][0] - cam[0]), cam[1] + f * (t['position'][1] - cam[1]), 0.5]
    return {'id': f'occluder_{i}', 'shape': 'cube', 'color': 'gray', 'position': pos, 'occ_fraction': f,
            'yaw': -LY.math.atan2(t['position'][0] - cam[0], t['position'][1] - cam[1])}


def base_pair(kind, rng):
    """Two targets in the type's ranges (same sampling as layouts.try_layout); every combination of the type's occluder
    distances is tried, and the first that hides both targets in the orbit (both geometries) is kept."""
    ty = LY.K2_TYPES[kind]; shapes, colors = list(ty['shapes']), list(ty['colors'])
    if rng.random() < 0.5:
        shapes, colors = shapes[::-1], colors[::-1]
    targets = []
    for i in range(2):
        (x0, x1), (y0, y1) = ty['xy'][i]
        targets.append({'id': f'target_{i}', 'shape': shapes[i], 'color': colors[i], 'position': [rng.uniform(x0, x1), rng.uniform(y0, y1), 0.5],
                        'yaw': LY.math.radians(rng.uniform(-ty.get('max_yaw', 15.0), ty.get('max_yaw', 15.0)))})
    if LY.footprint_gap(*targets) < LY.MIN_GAP:
        return None
    geos = geometries(targets, [0, 1], None)
    for fa in sorted(ty['occ'], reverse=True):
        for fb in sorted(ty['occ'], reverse=True):
            occ = [occluder(targets[0], 0, fa), occluder(targets[1], 1, fb)]
            if all(LY.footprint_gap(o, u) >= LY.MIN_GAP for o in occ for u in targets) and LY.footprint_gap(*occ) >= LY.MIN_GAP \
                    and hidden_orbit(geos, occ, [0, 1]):
                return targets, occ
    return None


def add_distractors(k, targets, occluders, L, rng, tries):
    """k - 2 distractors (unused shapes and colours) with their occluders, translation length fixed to L. Of `tries` random
    placements that hide everything and show each distractor >= MIN_DISTRACTOR_FRAMES, keep the one in which the probed
    pair is seen longest (fewest frames over objects, before/after, geometries and paths); it must reach MIN_SEEN_FRAMES_MANY."""
    pool = LY.SHAPES if k == 6 else LY.SHAPES[:5]
    shapes = rng.sample([s for s in pool if s not in {t['shape'] for t in targets}], k - 2)
    colors = rng.sample([c for c in LY.COLORS if c not in {t['color'] for t in targets}], k - 2)
    region = LY.REGION_BY_K[k]; reasons = {}; best = None
    for _ in range(tries):
        ts, os_ = [dict(t) for t in targets], [dict(o) for o in occluders]
        for n in range(k - 2):
            for _ in range(300):
                t = {'id': f'target_{2 + n}', 'shape': shapes[n], 'color': colors[n],
                     'position': [rng.uniform(-region[0], region[0]), rng.uniform(-region[1], region[1]), 0.5],
                     'yaw': LY.math.radians(rng.uniform(-15.0, 15.0))}
                if all(LY.footprint_gap(t, u) >= LY.MIN_GAP for u in ts + os_):
                    o = next((o for f in DISTRACTOR_OCC_FRACTIONS for o in [occluder(t, 2 + n, f)]
                              if all(LY.footprint_gap(o, u) >= LY.MIN_GAP for u in ts + os_ + [t])
                              and hidden_orbit([ts + [t]], os_ + [o], [len(ts)])), None)
                    if o is not None:
                        ts.append(t); os_.append(o); break
            else:
                break
        if len(ts) < k:
            reasons['no room'] = reasons.get('no room', 0) + 1; continue
        paths = {}
        for path, LL in (('orbit', 0.0), ('translation', L)):
            why, seen = check_path(geometries(ts, [0, 1], None), os_, path, LL)
            if why or appear(seen, range(2, k)) < MIN_DISTRACTOR_FRAMES:
                why = f"{path}: {why or f'a distractor seen in fewer than {MIN_DISTRACTOR_FRAMES} frames'}"; break
            paths[path] = {'L': LL, 'seen_frames': [seen]}
        if why:
            reasons[why] = reasons.get(why, 0) + 1; continue
        score = (min(fewest(v['seen_frames'][0], [0, 1]) for v in paths.values()),
                 min(appear(v['seen_frames'][0], range(2, k)) for v in paths.values()))
        if best is None or score > best[0]:
            best = (score, ts, os_, paths)
    if best is None or best[0][0] < MIN_SEEN_FRAMES_MANY:
        reasons['best pair time'] = None if best is None else best[0][0]
        return None, None, None, reasons
    return best[1], best[2], best[3], reasons


def try_base(args):
    """One base pair (seed from the type and try number) and its distractors for k = 3, 4, 6. Returns (records, None) or (None, reason)."""
    kind, b, distractor_tries, sizes = args
    seed = 20261113_000 + 10_000 * list(LY.K2_TYPES).index(kind) + b
    rng = random.Random(seed)
    bp = base_pair(kind, rng)
    if bp is None:
        return None, 'pair does not fit'
    targets, occluders = bp
    keep = KEEP[kind]; other = 1 - keep
    single = [dict(targets[keep], id='target_0')]
    ghost = {'shape': targets[other]['shape'], 'color': targets[other]['color'], 'position': targets[other]['position']}
    why = 'no translation length'
    for L in sorted(LY.L_CHOICES, reverse=True):
        paths, why = check([(targets, occluders, [0, 1], None), (single, occluders, [0], ghost)], (L,))
        if not paths:
            why = f'pair: {why}'; continue
        recs, why = with_distractors(kind, b, seed, targets, occluders, single, ghost, paths, L, distractor_tries, sizes)
        if recs:
            return recs, None
    return None, why


def with_distractors(kind, b, seed, targets, occluders, single, ghost, paths, L, distractor_tries, sizes):
    recs = {1: dict(targets=single, occluders=occluders, probed_pair=[0], ghost=ghost,
                    orbit={'L': 0.0, 'seen_frames': paths['orbit']['seen_frames'][1]},
                    translation={'L': L, 'seen_frames': paths['translation']['seen_frames'][1]}),
            2: dict(targets=targets, occluders=occluders, probed_pair=[0, 1],
                    orbit={'L': 0.0, 'seen_frames': paths['orbit']['seen_frames'][0]},
                    translation={'L': L, 'seen_frames': paths['translation']['seen_frames'][0]})}
    drng = random.Random(seed + 1)
    for k in sorted((k for k in sizes if k > 2), reverse=True):   # hardest first: fail fast
        ts, os_, p, r = add_distractors(k, targets, occluders, L, drng, distractor_tries * (2 if k >= 5 else 1))
        if ts is None:
            return None, f"k={k}: no distractor placement at L={L} (best pair frames {r.get('best pair time')})"
        recs[k] = dict(targets=ts, occluders=os_, probed_pair=[0, 1],
                       orbit={'L': 0.0, 'seen_frames': p['orbit']['seen_frames'][0]},
                       translation={'L': L, 'seen_frames': p['translation']['seen_frames'][0]})
    recs = {k: r for k, r in recs.items() if k in sizes}
    for k, r in recs.items():
        r.update(k=k, layout_id=f's{k}_{kind}', kind=kind, series='sizes_v2', seed=seed, base_tries=b + 1,
                 D=LY.D, orbit_deg=LY.ORBIT_DEG, cam_z=LY.CAM_Z,
                 rule={'min_seen_frames_probed': MIN_SEEN_FRAMES if k <= 2 else MIN_SEEN_FRAMES_MANY,
                       'min_seen_frames_distractors_whole_video': MIN_DISTRACTOR_FRAMES, 'seen_fraction': SEEN_FRACTION,
                       'hidden_frames': list(HIDDEN_FRAMES), 'before': [BEFORE.start, BEFORE.stop - 1], 'after': [AFTER.start, AFTER.stop - 1]})
    return recs, None


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True, choices=list(LY.K2_TYPES))
    ap.add_argument('--base-tries', type=int, default=3000); ap.add_argument('--distractor-tries', type=int, default=300)
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('--sizes', default=','.join(map(str, SIZES)))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args(); sizes = tuple(int(x) for x in a.sizes.split(',')); out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter(); reasons = {}
    with mp.Pool(a.workers) as pool:   # tries run in parallel, results read in try order: the first success is the same as sequential
        for b, (recs, why) in enumerate(pool.imap(try_base, [(a.kind, b, a.distractor_tries, sizes) for b in range(a.base_tries)])):
            if recs is None:
                key = why.split(' (')[0].split(' at L=')[0]; reasons[key] = reasons.get(key, 0) + 1
                if why.startswith('k='):
                    print(f'base try {b}: pair ok but {why}', flush=True)
                continue
            pool.terminate()
            for k, r in recs.items():
                (out / f"{r['layout_id']}.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()) + '\n')
                pr = [fewest(r[p]['seen_frames'], range(min(k, 2))) for p in ('orbit', 'translation')]
                ds = [appear(r[p]['seen_frames'], range(2, k)) for p in ('orbit', 'translation')] if k > 2 else None
                print(f"{r['layout_id']}: {k} objects {[t['shape'] + '/' + t['color'] for t in r['targets']]}"
                      f"{' ghost ' + r['ghost']['shape'] + '/' + r['ghost']['color'] if k == 1 else ''}; translation L={r['translation']['L']}; "
                      f"fewest frames seen before/after (orbit, translation): probed {pr}"
                      f"{', distractors (frames in the whole video) ' + str(ds) if ds else ''}", flush=True)
            print(f'{a.kind}: series accepted at base try {b + 1} (seed {recs[1]["seed"]}) in {time.perf_counter() - t0:.0f}s; rejections {reasons}', flush=True)
            return
    raise SystemExit(f'{a.kind}: no series after {a.base_tries} base tries in {time.perf_counter() - t0:.0f}s; rejections {reasons}')


if __name__ == '__main__':
    main()
