"""Blender: leak test for shaded memory videos, on the pilot_v1 four-worlds scene.

Question: when both targets are hidden behind the occluder in a ground view, are the four worlds still
pixel-identical once the targets are shaded (Principled BSDF + sun + grey world light) instead of flat emission?
Shaded objects can leak through (1) their sun/ambient shadows and (2) coloured light bounced onto the floor.

Scene, cameras and frames are those of pilot_v1 `joint_binding` (layout binding_layout000, ground views only),
so the only change from the certified flat-emission pilot is the lighting style. Three lighting variants:
  bounce_on             shaded exactly as static_baseline_v2 "shaded" (2 diffuse + 2 glossy bounces)
  bounce_off            the two targets are invisible to diffuse and glossy rays: no coloured light reaches
                        other surfaces and nothing reflects them; their own shading and their shadows remain
  bounce_off_no_shadow  as bounce_off and the targets also cast no shadow (diagnostic only, not physical)

One task = one camera path x one world, all 3 variants, frames 20-43 (the pilot's hidden window is inside it).
Run from the repository root through Slurm: occlusion_memory_benchmark/memory_v2/code/leak_render.slurm
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path('orbit_translation_pilot/code').resolve()))
import bpy
from mathutils import Quaternion
from scene import build
from render_worker import index_image, render_log
from geometry import camera_poses
from pixels import save_mask

PILOT = Path('occlusion_memory_benchmark/pilot_v1')
OUT = Path('occlusion_memory_benchmark/memory_v2/leak_test')
PATHS = ('orbit', 'translation')
WORLDS = 'ABCD'
FRAMES = range(20, 44)
TARGETS = ('obj_01', 'obj_02')  # cube, pyramid
VARIANTS = {  # ray visibility of the two targets: (diffuse, glossy, shadow)
    'bounce_on': (True, True, True),
    'bounce_off': (False, False, True),
    'bounce_off_no_shadow': (False, False, False),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=int, required=True)
    a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
    path, world = PATHS[a.task // 4], WORLDS[a.task % 4]
    record_path = OUT / 'records' / f'{path}_{world}.json'
    if record_path.exists():
        print(f'skip {path} {world}: {record_path} exists', flush=True); return
    cfg = json.loads((PILOT / 'config.json').read_text())
    scen = json.loads((PILOT / 'scenarios' / 'joint_binding.json').read_text())
    cfg.update(scen['camera_overrides']); cfg.update(rgb_samples=32, use_denoising=True)  # static_baseline_v2 shaded settings
    scratch = Path(os.environ['TMPDIR']) / f'leak-{path}-{world}'; scratch.mkdir(parents=True, exist_ok=True)
    log = OUT / 'logs' / f'{path}_{world}.blender.log'; log.parent.mkdir(parents=True, exist_ok=True)
    arr = scen['arrangement']
    scene, objects, floor, env = build({'objects': scen['states'][world]}, cfg, scratch, 'CPU')
    targets = [o for o in objects if o.name in TARGETS]
    assert len(targets) == 2
    poses = camera_poses(arr, path, 'ground', cfg)
    rec = {'path': path, 'level': 'ground', 'world': world, 'frames': list(FRAMES), 'environment': env,
           'objects': scen['states'][world], 'rgb_samples': cfg['rgb_samples'], 'visibility': {}, 'seconds': {}}
    for variant, (diffuse, glossy, shadow) in VARIANTS.items():
        for o in targets:
            o.visible_diffuse, o.visible_glossy, o.visible_shadow = diffuse, glossy, shadow
            o.visible_transmission = o.visible_volume_scatter = diffuse
        t0 = time.perf_counter()
        for f in FRAMES:
            pose = poses[f]
            scene.frame_set(f + 1)
            scene.camera.location = pose['location']; scene.camera.rotation_mode = 'QUATERNION'
            scene.camera.rotation_quaternion = Quaternion(pose['rotation_quaternion_wxyz'])
            scene.cycles.seed = (arr['seed'] + f) % (2 ** 31)  # same seed in every world, as in pilot_v1
            bpy.context.view_layer.update()
            scene.view_layers[0].material_override = None
            scene.cycles.samples = cfg['rgb_samples']; scene.cycles.use_denoising = cfg['use_denoising']
            scene.render.use_compositing = False
            rgb = OUT / 'frames' / path / variant / world / f'frame_{f:03d}.png'; rgb.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(rgb)
            with render_log(log):
                bpy.ops.render.render(write_still=True)
            if variant == 'bounce_on':  # geometry is the same in every variant, so one ID pass per frame
                scene.cycles.samples = cfg['mask_samples']; scene.cycles.use_denoising = False
                scene.view_layers[0].material_override = bpy.data.materials[scene['mask_override_name']]
                ids = index_image(scene, scratch, log)
                idp = OUT / 'id' / path / world / f'frame_{f:03d}.png'; idp.parent.mkdir(parents=True, exist_ok=True)
                save_mask(idp, ids)
                vis = {o.name: int((ids == o.pass_index).sum()) for o in targets}
                rec['visibility'][f] = vis
            print(f"rendered {path}-ground world {world} {variant} frame {f}: "
                  f"visible px cube={rec['visibility'][f]['obj_01']} pyramid={rec['visibility'][f]['obj_02']}", flush=True)
        rec['seconds'][variant] = time.perf_counter() - t0
        print(f'{path} {world} {variant}: {len(FRAMES)} frames in {rec["seconds"][variant]:.1f}s', flush=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(rec, indent=1) + '\n')


if __name__ == '__main__':
    main()
