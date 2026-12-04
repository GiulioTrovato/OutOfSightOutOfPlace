"""Render one deterministic arrangement and retain every measured attempt."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any,Iterator

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bpy
from mathutils import Quaternion
import numpy as np
from common import data_digest,digest,load_config,save_json,sources
from geometry import arrangement,camera_poses
from labels import acceptance,events
from pixels import measure,save_mask
from scene import build

@contextmanager
def render_log(path: Path) -> Iterator[None]:
    sys.stdout.flush();saved=os.dup(1)
    with path.open('ab') as output:
        os.dup2(output.fileno(),1)
        try:yield
        finally:os.dup2(saved,1);os.close(saved)

def index_image(scene: Any,scratch: Path,verbose_log: Path) -> np.ndarray:
    scene.render.use_compositing=True
    with render_log(verbose_log):bpy.ops.render.render(write_still=False)
    paths=list(scratch.glob('id_*.exr'))
    if len(paths)!=1:raise RuntimeError(f'Expected one IndexOB file, got {paths}')
    image=bpy.data.images.load(str(paths[0]),check_existing=False);image.colorspace_settings.name='Non-Color'
    try:
        w,h=image.size;channels=image.channels
        raw=np.empty(w*h*channels,dtype=np.float32);image.pixels.foreach_get(raw)
        values=raw.reshape(h,w,channels)[:,:,0]
        rounded=np.rint(values)
        if not np.allclose(values,rounded,rtol=0,atol=1e-5):raise AssertionError('Index pass is not an unfiltered integer image')
        result=np.flipud(rounded.astype(np.uint8)).copy()
    finally:bpy.data.images.remove(image);paths[0].unlink()
    return result

def encode_video(root: Path,vid: str,cfg: dict[str,Any],config_path: Path) -> dict[str,Any]:
    configured=(config_path.parent/cfg['ffmpeg']).resolve()
    binary=str(configured) if configured.is_file() else shutil.which('ffmpeg')
    target=root/'videos'/(vid+'.mp4');target.parent.mkdir(exist_ok=True,parents=True)
    if binary:
        tmp=target.with_name(vid+'.encoding.mp4')
        cmd=[binary,'-hide_banner','-loglevel','error','-y','-threads','2','-framerate',str(cfg['fps']),'-i',
            str(root/'frames'/vid/'frame_%03d.png'),'-frames:v',str(cfg['n_frames']),'-c:v','libx264',
            '-crf',str(cfg['video_crf']),'-preset',cfg['video_preset'],'-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
        subprocess.run(cmd,check=True,capture_output=True);tmp.replace(target)
        return {'encoder':'ffmpeg libx264','binary':binary,'version':subprocess.check_output([binary,'-version'],text=True).splitlines()[0],
                'pixel_format':'yuv420p','crf':cfg['video_crf'],'sha256':digest(target)}
    # This fallback uses Blender's sequencer, so it does not require an OpenGL view.
    encoding=bpy.data.scenes.new('PNG sequence encoding');encoding.render.resolution_x=cfg['width']
    encoding.render.resolution_y=cfg['height'];encoding.render.resolution_percentage=100;encoding.render.fps=cfg['fps']
    encoding.frame_start=1;encoding.frame_end=cfg['n_frames'];encoding.render.image_settings.file_format='FFMPEG'
    encoding.render.ffmpeg.format='MPEG4';encoding.render.ffmpeg.codec='H264';encoding.render.ffmpeg.constant_rate_factor='HIGH'
    encoding.render.filepath=str(target);editor=encoding.sequence_editor_create()
    strips=getattr(editor,'strips',getattr(editor,'sequences',None))
    strip=strips.new_image('Rendered frames',str(root/'frames'/vid/'frame_000.png'),channel=1,frame_start=1)
    for f in range(1,cfg['n_frames']):strip.elements.append(f'frame_{f:03d}.png')
    strip.frame_final_duration=cfg['n_frames'];encoding.render.use_sequencer=True
    bpy.ops.render.render(animation=True,scene=encoding.name);bpy.data.scenes.remove(encoding)
    return {'encoder':'Blender built-in FFMPEG fallback','sha256':digest(target),'pixel_format':'Blender H264 default'}

def summarize(label: dict[str,Any],arr: dict[str,Any]) -> str:
    names={o['id']:f"{o['color']} {o['shape']}" for o in arr['objects']}
    target_events=[e for e in label['occlusion_events'] if e['target_event'] and e['status']=='complete']
    if not target_events:return 'No complete designated occlusion measured; see visibility table and QA.'
    e=target_events[0];blocker=arr['designed_occlusion']['occluder'];target=e['occluded_object']
    return f"{target} ({names[target]}) is completely occluded by {blocker} ({names[blocker]}) in inclusive 0-based ranges {e['frame_ranges']}."

def render_video(root: Path,config_path: Path,cfg: dict[str,Any],arr: dict[str,Any],scene: Any,objects: list[Any],floor: Any,
                 kind: str,level: str,scratch: Path,environment: dict[str,Any]) -> dict[str,Any]:
    vid=f"{arr['arrangement_id']}_{kind}_{level}";lp=root/'labels'/(vid+'.json')
    signature={'configuration_sha256':digest(config_path),'arrangement_sha256':data_digest(arr),'source_sha256':sources()}
    if lp.exists():
        saved=json.loads(lp.read_text())
        if saved.get('completion')=='complete' and saved.get('provenance')==signature:
            artifacts=saved['artifact_sha256']
            if all((root/p).exists() and digest(root/p)==sha for p,sha in artifacts.items()):
                logging.info('Verified completed video, skipping %s',vid);return saved
        raise RuntimeError('Existing incomplete or changed video requires explicit attempt archive: '+vid)
    partial=root/'attempts'/arr['arrangement_id']/f'partial-{vid}-{time.time_ns()}'
    for category in ('frames','masks','videos'):
        old=root/category/(vid+'.mp4' if category=='videos' else vid)
        if old.exists():
            dest=partial/category/old.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(old,dest)
    poses=camera_poses(arr,kind,level,cfg);renderer_poses=[]
    visibility={o['id']:[] for o in arr['objects']};hashes={};started=time.perf_counter()
    verbose=root/'logs'/f"blender-{arr['arrangement_id']}-attempt{arr['attempt']:02d}.log"
    for frame,pose in enumerate(poses):
        scene.frame_set(frame+1);scene.camera.location=pose['location'];scene.camera.rotation_mode='QUATERNION'
        scene.camera.rotation_quaternion=Quaternion(pose['rotation_quaternion_wxyz'])
        bpy.context.view_layer.update()
        renderer_poses.append({'frame':frame,'location':list(scene.camera.location),
            'rotation_quaternion_wxyz':list(scene.camera.rotation_quaternion),
            'matrix_world':[list(row) for row in scene.camera.matrix_world]})
        scene.cycles.seed=(arr['seed']+frame)%(2**31)
        floor.hide_render=False
        for obj in objects:obj.hide_render=False;obj.visible_camera=True
        scene.view_layers[0].material_override=None
        scene.cycles.samples=cfg['rgb_samples'];scene.cycles.use_denoising=cfg['use_denoising']
        scene.render.use_compositing=False;rgb=root/'frames'/vid/f'frame_{frame:03d}.png';rgb.parent.mkdir(parents=True,exist_ok=True)
        scene.render.filepath=str(rgb)
        with render_log(verbose):bpy.ops.render.render(write_still=True)
        hashes[str(rgb.relative_to(root))]=digest(rgb)
        scene.cycles.samples=cfg['mask_samples'];scene.cycles.use_denoising=False
        scene.view_layers[0].material_override=bpy.data.materials[scene['mask_override_name']]
        full=index_image(scene,scratch,verbose)
        if not set(np.unique(full)).issubset(set(range(arr['n_objects']+1))):raise AssertionError('Unexpected full-scene IDs')
        id_path=root/'masks'/vid/'id'/f'frame_{frame:03d}.png';save_mask(id_path,full)
        hashes[str(id_path.relative_to(root))]=digest(id_path);floor.hide_render=False
        for obj in objects:obj.visible_camera=False
        for obj,spec in zip(objects,arr['objects']):
            obj.visible_camera=True;ref=index_image(scene,scratch,verbose);obj.visible_camera=False
            if not set(np.unique(ref)).issubset({0,spec['index']}):raise AssertionError('Reference contains another object')
            ref=ref==spec['index'];row=measure(full,ref,spec['index'],frame,cfg)
            refpath=root/'masks'/vid/'reference'/spec['id']/f'frame_{frame:03d}.png';save_mask(refpath,ref.astype(np.uint8)*255)
            row['reference_mask']=str(refpath.relative_to(root));row['id_mask']=str(id_path.relative_to(root))
            visibility[spec['id']].append(row);hashes[str(refpath.relative_to(root))]=digest(refpath)
        for obj in objects:obj.visible_camera=True
        floor.hide_render=False
        logging.info('%s frame=%d/%d elapsed=%.1fs',vid,frame+1,cfg['n_frames'],time.perf_counter()-started)
    video=encode_video(root,vid,cfg,config_path);hashes['videos/'+vid+'.mp4']=video['sha256']
    label={'video_id':vid,'arrangement_id':arr['arrangement_id'],'completion':'complete',
        'camera':{'type':kind,'level':level,'horizontal_fov_degrees':cfg['fov_degrees'],'poses':poses,
            'renderer_poses':renderer_poses,'horizontal_fov_degrees_actual':float(np.degrees(scene.camera.data.angle_x)),
            'pose_precision_note':'poses are nominal mathematical paths; renderer_poses store actual Blender float32 transforms and world matrices',
            'quaternion_convention':'wxyz, local -Z forward, +Y up','roll_degrees':0,
            'elevation_degrees':cfg['elevation_degrees'] if level=='elevated' else 0},
        'render':{'width':cfg['width'],'height':cfg['height'],'n_frames':cfg['n_frames'],'fps':cfg['fps'],
            'engine':cfg['engine'],'blender_version':environment['blender_version'],'rgb_samples':cfg['rgb_samples'],
            'mask_samples':cfg['mask_samples'],'reference_method':'One camera-visible foreground object with unchanged static floor and unchanged BVH geometry; other objects are camera-ray invisible. Actual IndexOB render with identical camera, resolution, sample count, opaque emission override and seed',
            'mask_antialiasing':False,'view_transform':'Standard','video_encoding':video},
        'objects':arr['objects'],'designed_occlusion':arr['designed_occlusion'],'visibility':visibility,
        'occlusion_events':events(visibility,arr),'scene_content_sha256':arr['scene_content_sha256'],
        'provenance':signature,'artifact_sha256':hashes,'elapsed_seconds':time.perf_counter()-started,
        'created_utc':datetime.now(timezone.utc).isoformat()}
    label['occlusion_summary']=summarize(label,arr);label['qa']=acceptance(label,cfg)
    save_json(lp,label);return label

def archive(root: Path,identity: str,attempt: int) -> None:
    destination=root/'attempts'/identity/f'attempt{attempt:02d}';destination.mkdir(parents=True,exist_ok=False)
    for category in ('videos','frames','masks','labels','arrangements'):
        for path in sorted((root/category).glob(identity+'*')):
            target=destination/category/path.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.move(path,target)

def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--index',type=int,required=True);p.add_argument('--device',choices=('AUTO','CPU'),default='AUTO')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);cfg=load_config(a.config);root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    for d in ('videos','frames','masks','labels','arrangements','logs','qa'): (root/d).mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',stream=sys.stdout)
    identity=f'arr{a.index:03d}';existing=root/'arrangements'/(identity+'.json')
    start=json.loads(existing.read_text())['attempt'] if existing.exists() else 0
    with tempfile.TemporaryDirectory(prefix=f'orbit-{identity}-',dir=os.environ.get('SLURM_TMPDIR','/tmp')) as temp:
        for attempt in range(start,cfg['max_attempts']):
            arr=arrangement(a.index,attempt,cfg)
            if existing.exists():assert json.loads(existing.read_text())==arr
            else:save_json(existing,arr)
            scene,objects,floor,env=build(arr,cfg,Path(temp),a.device)
            env.update({'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'slurm_array_job_id':os.environ.get('SLURM_ARRAY_JOB_ID'),
                        'slurm_array_task_id':os.environ.get('SLURM_ARRAY_TASK_ID'),'partition':os.environ.get('SLURM_JOB_PARTITION')})
            save_json(root/'qa'/f'{identity}-environment.json',env)
            labels=[render_video(root,a.config,cfg,arr,scene,objects,floor,kind,level,Path(temp),env)
                    for kind in ('orbit','translation') for level in ('elevated','ground')]
            report={'arrangement_id':identity,'attempt':attempt,'passed':all(l['qa']['passed'] for l in labels),
                    'videos':{l['video_id']:l['qa'] for l in labels},'source_sha256':sources()}
            save_json(root/'qa'/f'{identity}-attempt{attempt:02d}.json',report)
            if report['passed']:
                save_json(root/'qa'/f'{identity}-completed.json',report);logging.info('ARRANGEMENT_PASSED %s attempt=%d',identity,attempt);return
            logging.warning('QA_RETRY %s %s',identity,json.dumps(report['videos']));archive(root,identity,attempt)
        raise RuntimeError(f'{identity} exhausted all {cfg["max_attempts"]} attempts; failed artifacts retained')

if __name__=='__main__':main()
