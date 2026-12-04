"""Blender: sun along the viewing direction + camera pause, on the pilot_v1 four-worlds scene (ground views).

Follows leak_test (see ../leak_test/RESULTS.md), which found that with the colour bounce off the only leak is the tip
of the targets' shadows sticking out past the occluders. Here:
  * the sun shines along the camera's viewing direction at the alignment pose (from behind the camera, 58 deg above
    the horizon, the same height as the pilot sun), so each shadow falls straight behind its own target;
  * the targets stay invisible to bounced/reflected light ("bounce_off"), and keep their shadows;
  * two camera timings over the same 64 frames and the same start/end poses:
      normal   pilot_v1 timing, camera at constant speed
      pause16  the camera reaches the alignment pose (targets hidden) at frame 24, stays there for frames 24-39,
               then continues; it moves 1.3x faster in the remaining 48 frames. The fork (frame 32) is inside the pause.
The Cycles seed is tied to the camera pose, so the paused frames are identical images, not re-sampled noise.

One task = one timing x one camera path x one world, all 64 frames, RGB + ID pass.
Run from the repository root through Slurm: occlusion_memory_benchmark/memory_v2/code/sunpause.slurm
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path('orbit_translation_pilot/code').resolve()))
import bpy
from mathutils import Quaternion
from scene import build
from render_worker import index_image, render_log
from geometry import camera_poses, quaternion, rotate
from pixels import save_mask

PILOT = Path('occlusion_memory_benchmark/pilot_v1')
OUT = Path('occlusion_memory_benchmark/memory_v2/sunpause_test')
TIMINGS = ('normal', 'pause16')
PATHS = ('orbit', 'translation')
WORLDS = 'ABCD'
TARGETS = ('obj_01', 'obj_02')
SUN_ELEVATION = 58.0  # degrees; the pilot sun is 58 deg above the horizon too
HOLD = (24, 39)       # pause16: frames held at the alignment pose


def schedule(timing, n, align):
    """Fractional pilot frame index u shown at each output frame i."""
    if timing == 'normal':
        return [float(i) for i in range(n)]
    a, b = HOLD
    return [i * align / a if i < a else float(align) if i <= b else align + (i - b) * (n - 1 - align) / (n - 1 - b) for i in range(n)]


def pose_at(arr, kind, level, cfg, u):
    """geometry.camera_poses evaluated at a fractional frame index u (same formulas)."""
    phi = math.radians(arr['layout_rotation_degrees']); elev = level == 'elevated'
    beta = math.radians(cfg['elevation_degrees']) if elev else 0.0
    R = cfg['orbit_radius'] if kind == 'orbit' else cfg['translation_distance']
    h = cfg['focus_height'] + R * math.tan(beta) if elev else cfg['ground_height']
    t = (u - cfg['alignment_frame']) / (cfg['n_frames'] - 1); d = arr['camera_directions'][kind]
    theta = d * t * math.radians(cfg['orbit_arc_degrees']) if kind == 'orbit' else 0.0
    loc = (R * math.sin(theta), -R * math.cos(theta), h) if kind == 'orbit' else (d * t * cfg['translation_length'], -R, h)
    right = rotate((math.cos(theta), math.sin(theta), 0), phi)
    fwd = rotate((-math.sin(theta) * math.cos(beta), math.cos(theta) * math.cos(beta), -math.sin(beta)), phi)
    up = rotate((-math.sin(theta) * math.sin(beta), math.cos(theta) * math.sin(beta), math.cos(beta)), phi)
    return {'location': list(rotate(loc, phi)), 'rotation_quaternion_wxyz': quaternion(right, up, fwd)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=int, required=True)
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    timing, path, world = TIMINGS[a.task // 8], PATHS[(a.task // 4) % 2], WORLDS[a.task % 4]
    record_path = OUT / 'records' / f'{timing}_{path}_{world}.json'
    if record_path.exists():
        print(f'skip {timing} {path} {world}: {record_path} exists', flush=True); return
    cfg = json.loads((PILOT / 'config.json').read_text())
    scen = json.loads((PILOT / 'scenarios' / 'joint_binding.json').read_text())
    cfg.update(scen['camera_overrides']); cfg.update(rgb_samples=32, use_denoising=True)
    arr = scen['arrangement']; n = cfg['n_frames']
    # the fractional pose function must reproduce the pilot poses at integer frames
    for ref in camera_poses(arr, path, 'ground', cfg):
        p = pose_at(arr, path, 'ground', cfg, float(ref['frame']))
        assert max(abs(x - y) for x, y in zip(p['location'] + p['rotation_quaternion_wxyz'], ref['location'] + ref['rotation_quaternion_wxyz'])) < 1e-9
    scratch = Path(os.environ['TMPDIR']) / f'sunpause-{timing}-{path}-{world}'; scratch.mkdir(parents=True, exist_ok=True)
    log = OUT / 'logs' / f'{timing}_{path}_{world}.blender.log'; log.parent.mkdir(parents=True, exist_ok=True)
    scene, objects, floor, env = build({'objects': scen['states'][world]}, cfg, scratch, 'CPU')
    targets = [o for o in objects if o.name in TARGETS]; assert len(targets) == 2
    for o in targets:  # bounce_off: no coloured light onto other surfaces, shadows kept
        o.visible_diffuse = o.visible_glossy = o.visible_transmission = o.visible_volume_scatter = False
        o.visible_shadow = True
    sun = next(o for o in scene.objects if o.type == 'LIGHT')
    sun.rotation_euler = (math.radians(90 - SUN_ELEVATION), 0.0, math.radians(arr['layout_rotation_degrees']))
    bpy.context.view_layer.update()
    us = schedule(timing, n, cfg['alignment_frame'])
    rec = {'timing': timing, 'path': path, 'level': 'ground', 'world': world, 'schedule_u': us, 'environment': env,
           'sun_rotation_euler_deg': [math.degrees(v) for v in sun.rotation_euler], 'objects': scen['states'][world],
           'visibility': {}, 'rendered_unique_poses': 0}
    done = {}  # u -> (rgb path, visibility): identical poses give identical images, so render once
    t0 = time.perf_counter()
    for i, u in enumerate(us):
        rgb = OUT / 'frames' / timing / path / world / f'frame_{i:03d}.png'; rgb.parent.mkdir(parents=True, exist_ok=True)
        if u in done:
            shutil.copyfile(done[u][0], rgb); rec['visibility'][i] = done[u][1]; continue
        pose = pose_at(arr, path, 'ground', cfg, u)
        scene.frame_set(i + 1)
        scene.camera.location = pose['location']; scene.camera.rotation_mode = 'QUATERNION'
        scene.camera.rotation_quaternion = Quaternion(pose['rotation_quaternion_wxyz'])
        scene.cycles.seed = (arr['seed'] + round(u * 1000)) % (2 ** 31)  # seed follows the pose, same in every world
        bpy.context.view_layer.update()
        scene.view_layers[0].material_override = None
        scene.cycles.samples = cfg['rgb_samples']; scene.cycles.use_denoising = cfg['use_denoising']
        scene.render.use_compositing = False; scene.render.filepath = str(rgb)
        with render_log(log):
            bpy.ops.render.render(write_still=True)
        scene.cycles.samples = cfg['mask_samples']; scene.cycles.use_denoising = False
        scene.view_layers[0].material_override = bpy.data.materials[scene['mask_override_name']]
        ids = index_image(scene, scratch, log)
        idp = OUT / 'id' / timing / path / world / f'frame_{i:03d}.png'; idp.parent.mkdir(parents=True, exist_ok=True)
        save_mask(idp, ids)
        vis = {o.name: int((ids == o.pass_index).sum()) for o in targets}
        rec['visibility'][i] = vis; done[u] = (rgb, vis); rec['rendered_unique_poses'] += 1
        print(f"rendered {timing} {path}-ground world {world} frame {i} (pilot frame {u:.2f}): "
              f"visible px cube={vis['obj_01']} pyramid={vis['obj_02']}", flush=True)
    rec['seconds'] = time.perf_counter() - t0
    print(f"{timing} {path} {world}: {n} frames ({rec['rendered_unique_poses']} unique poses) in {rec['seconds']:.1f}s", flush=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(rec, indent=1) + '\n')


if __name__ == '__main__':
    main()
