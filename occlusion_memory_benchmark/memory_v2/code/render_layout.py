"""Blender: render one world of a k-object layout along one camera path (64 frames, RGB + ID + per-target reference).

Style as settled in sunpause_test: shaded (matte Principled BSDF, grey sky light, 32 samples, denoised), the sun along
the viewing direction of the pause pose (from behind the camera, 58 deg high), targets invisible to bounced/reflected
light but casting shadows. Grey unit-cube occluders can be switched off (the matched visible control).
Worlds (probed pair i, j from the layout): W0 base, W1 i/j swap colours, W2 i/j swap positions, W3 both swaps.
k = 1 layouts (layouts_sizes.py) have a "ghost" instead: W1 the object takes its colour, W2 its position, W3 both.
Usage (through Slurm, see render_layout.slurm):
  blender --background --factory-startup --python render_layout.py -- --layout <json> --path orbit --timing pause16 \
      --world W0 --occluders on --out <dir>
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path('orbit_translation_pilot/code').resolve()))
sys.path.insert(0, str(Path('occlusion_memory_benchmark/memory_v2/code').resolve()))
import bpy
from mathutils import Quaternion
import numpy as np
from scene import build
from render_worker import index_image, render_log
from pixels import save_mask
import layouts as LY

CFG = Path('occlusion_memory_benchmark/pilot_v1/config.json')
SUN_ELEVATION = 58.0


def world_objects(layout, world):
    t = copy.deepcopy(layout['targets'])
    if 'ghost' in layout:  # k = 1 (layouts_sizes.py): the single object takes the removed object's colour / position
        g = layout['ghost']
        if world in ('W1', 'W3'):
            t[0]['color'] = g['color']
        if world in ('W2', 'W3'):
            t[0]['position'] = list(g['position'])
        return t
    i, j = layout['probed_pair']
    if world in ('W1', 'W3'):
        t[i]['color'], t[j]['color'] = t[j]['color'], t[i]['color']
    if world in ('W2', 'W3'):
        t[i]['position'], t[j]['position'] = t[j]['position'], t[i]['position']
    return t


def spec(o, index, rgb):
    dims = [1.0, 1.0, 0.3] if o['shape'] == 'torus' else [1.0, 1.0, 1.0]
    return {'id': o['id'], 'index': index, 'shape': o['shape'], 'color': o['color'], 'color_rgb': rgb,
            'position': list(o['position']), 'dimensions': dims, 'yaw': o['yaw']}


def main():
    ap = argparse.ArgumentParser()
    for k in ('--layout', '--path', '--timing', '--world', '--occluders', '--out'):
        ap.add_argument(k, required=True)
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    layout = json.loads(Path(a.layout).read_text())
    out = Path(a.out); rec_path = out / 'record.json'
    if rec_path.exists():
        print(f'skip: {rec_path} exists', flush=True); return
    cfg = json.loads(CFG.read_text()); cfg.update(rgb_samples=32, use_denoising=True)
    targets = world_objects(layout, a.world)
    rgbs = {n: [int(h[k:k + 2], 16) / 255 for k in (0, 2, 4)] for n, h in LY.COLORS.items()}
    objs = [spec(t, i + 1, rgbs[t['color']]) for i, t in enumerate(targets)]
    objs += [spec(o, len(targets) + i + 1, LY.OCCLUDER_RGB) for i, o in enumerate(layout['occluders'])]
    scratch = Path(os.environ['TMPDIR']) / 'blender'; scratch.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True); log = out / 'blender.log'
    scene, objects, floor, env = build({'objects': objs}, cfg, scratch, 'CPU')
    k = len(targets); tobj, oobj = objects[:k], objects[k:]
    for o, s in zip(tobj, objs):
        if s['shape'] == 'torus':  # stand the ring up, facing the pause camera
            o.rotation_euler = (math.pi / 2, 0.0, s['yaw'])
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = False
        o.visible_shadow = True
    for o in oobj:
        o.hide_render = a.occluders == 'off'
    sun = next(o for o in scene.objects if o.type == 'LIGHT')
    sun.rotation_euler = (math.radians(90 - SUN_ELEVATION), 0.0, 0.0)
    bpy.context.view_layer.update()
    ss = LY.schedule(a.timing); L = layout[a.path]['L']
    rec = {'layout': layout['layout_id'], 'path': a.path, 'timing': a.timing, 'world': a.world, 'occluders': a.occluders,
           'targets': targets, 'schedule_s': ss, 'L': L, 'environment': env, 'frames': {}}
    done = {}; t0 = time.perf_counter()
    for i, s in enumerate(ss):
        rgb = out / 'rgb' / f'frame_{i:03d}.png'; rgb.parent.mkdir(exist_ok=True)
        if s in done:
            shutil.copyfile(done[s][0], rgb); rec['frames'][i] = done[s][1]; continue
        p = LY.pose(a.path, s, L)
        scene.frame_set(i + 1)
        scene.camera.location = p['location']; scene.camera.rotation_mode = 'QUATERNION'
        scene.camera.rotation_quaternion = Quaternion(LY.quaternion_wxyz(p))
        scene.cycles.seed = (layout['seed'] + round((s + 1) * 100000)) % (2 ** 31)
        bpy.context.view_layer.update()
        scene.view_layers[0].material_override = None
        scene.cycles.samples = cfg['rgb_samples']; scene.cycles.use_denoising = True; scene.render.use_compositing = False
        scene.render.filepath = str(rgb)
        with render_log(log):
            bpy.ops.render.render(write_still=True)
        scene.cycles.samples = cfg['mask_samples']; scene.cycles.use_denoising = False
        scene.view_layers[0].material_override = bpy.data.materials[scene['mask_override_name']]
        ids = index_image(scene, scratch, log)
        idp = out / 'id' / f'frame_{i:03d}.png'; idp.parent.mkdir(exist_ok=True); save_mask(idp, ids)
        hidden_state = [(o, o.visible_camera) for o in objects]
        for o in objects:
            o.visible_camera = False
        row = {}
        for o, sp in zip(tobj, objs):  # reference silhouette: the target alone
            o.visible_camera = True; ref = index_image(scene, scratch, log) == sp['index']; o.visible_camera = False
            vis = int((ids == sp['index']).sum())
            row[sp['id']] = {'reference_px': int(ref.sum()), 'visible_px': vis, 'visible_fraction': vis / max(int(ref.sum()), 1)}
        for o, v in hidden_state:
            o.visible_camera = v
        rec['frames'][i] = row; done[s] = (rgb, row)
        print(f"frame {i:2d} s={s:+.3f}: " + ' '.join(f"{t['shape']}/{t['color']}={row[t['id']]['visible_fraction']:.2f}" for t in targets), flush=True)
    rec['seconds'] = time.perf_counter() - t0
    rec_path.write_text(json.dumps(rec, indent=1) + '\n')
    print(f"{layout['layout_id']} {a.path} {a.timing} {a.world} occluders={a.occluders}: 64 frames ({len(done)} unique) in {rec['seconds']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
