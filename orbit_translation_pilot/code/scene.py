"""Blender-only primitive creation, fixed lighting, device and ID compositor."""
from __future__ import annotations
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any
import bpy

def linear(c: float) -> float:
    return c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4

def configure_device(scene: Any, requested: str) -> dict[str,Any]:
    scene.render.engine='CYCLES'
    if requested!='CPU':
        prefs=bpy.context.preferences.addons['cycles'].preferences
        for backend in ('OPTIX','CUDA'):
            try:
                prefs.compute_device_type=backend;prefs.refresh_devices()
                devices=[d for d in prefs.devices if d.type==backend]
                for d in prefs.devices:d.use=d.type==backend
                if devices:
                    scene.cycles.device='GPU'
                    return {'backend':backend,'devices':[d.name for d in devices]}
            except (TypeError,RuntimeError):pass
    scene.cycles.device='CPU'
    cpu=platform.processor() or platform.machine()
    info=Path('/proc/cpuinfo')
    if info.exists():
        cpu=next((line.split(':',1)[1].strip() for line in info.read_text().splitlines() if line.startswith('model name')),cpu)
    return {'backend':'CPU','devices':[cpu],'allocated_cpu_threads':int(os.environ.get('SLURM_CPUS_PER_TASK','8'))}

def material(name: str, rgb: list[float], roughness: float) -> Any:
    m=bpy.data.materials.new(name);m.use_nodes=True
    shader=m.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=(*[linear(v) for v in rgb],1)
    shader.inputs['Roughness'].default_value=roughness
    shader.inputs['Metallic'].default_value=0
    return m

def build(arr: dict[str,Any], cfg: dict[str,Any], scratch: Path, device: str) -> tuple[Any,list[Any],Any,dict[str,Any]]:
    bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
    scene=bpy.context.scene;hardware=configure_device(scene,device)
    scene.render.resolution_x=cfg['width'];scene.render.resolution_y=cfg['height'];scene.render.resolution_percentage=100
    scene.render.fps=cfg['fps'];scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='RGB';scene.render.image_settings.color_depth='8'
    scene.render.film_transparent=False;scene.render.use_motion_blur=False
    scene.render.use_persistent_data=True;scene.render.dither_intensity=0
    scene.view_settings.view_transform='Standard';scene.view_settings.look='None'
    scene.view_settings.exposure=0;scene.view_settings.gamma=1
    scene.cycles.use_adaptive_sampling=False;scene.cycles.use_animated_seed=False
    scene.cycles.max_bounces=cfg['max_bounces'];scene.cycles.diffuse_bounces=cfg['diffuse_bounces']
    scene.cycles.glossy_bounces=cfg['glossy_bounces']
    scene.world=bpy.data.worlds.new('Fixed gray world');scene.world.use_nodes=True
    bg=scene.world.node_tree.nodes.get('Background');bg.inputs['Color'].default_value=(*cfg['world_rgb'],1)
    bg.inputs['Strength'].default_value=cfg['world_strength']
    floor_rgb=[int(cfg['floor_srgb'][k:k+2],16)/255 for k in (0,2,4)]
    bpy.ops.mesh.primitive_plane_add(size=cfg['floor_size'],location=(0,0,0));floor=bpy.context.object
    floor.name='Floor';floor.pass_index=0;floor.data.materials.append(material('Mid-gray matte',floor_rgb,cfg['material_roughness']))
    bpy.ops.object.light_add(type='SUN');sun=bpy.context.object;sun.name='Fixed world sun'
    sun.rotation_euler=[math.radians(v) for v in cfg['sun_rotation_degrees']]
    sun.data.energy=cfg['sun_energy'];sun.data.angle=math.radians(cfg['sun_angle_degrees'])
    objects=[]
    for spec in arr['objects']:
        shape=spec['shape'];location=spec['position']
        if shape=='cube':bpy.ops.mesh.primitive_cube_add(size=1,location=location)
        elif shape=='sphere':bpy.ops.mesh.primitive_uv_sphere_add(segments=cfg['sphere_segments'],ring_count=cfg['sphere_rings'],radius=.5,location=location)
        elif shape in ('cylinder','cone'):
            bpy.ops.mesh.primitive_cone_add(vertices=cfg['radial_segments'],radius1=.5,radius2=.5 if shape=='cylinder' else 0,depth=1,location=location)
        elif shape=='pyramid':
            mesh=bpy.data.meshes.new(spec['id']);mesh.from_pydata([(-.5,-.5,-.5),(.5,-.5,-.5),(.5,.5,-.5),(-.5,.5,-.5),(0,0,.5)],[],[(0,3,2,1),(0,1,4),(1,2,4),(2,3,4),(3,0,4)])
            obj=bpy.data.objects.new(spec['id'],mesh);bpy.context.collection.objects.link(obj);obj.location=location
            bpy.context.view_layer.objects.active=obj;obj.select_set(True)
        elif shape=='torus':
            bpy.ops.mesh.primitive_torus_add(major_segments=cfg['radial_segments'],minor_segments=cfg['torus_minor_segments'],
                major_radius=cfg['torus_major_radius'],minor_radius=cfg['torus_minor_radius'],location=location)
        else:raise ValueError(shape)
        obj=bpy.context.object;obj.name=spec['id'];obj.pass_index=spec['index'];obj.rotation_euler=(0,0,spec['yaw'])
        obj.data.materials.append(material(spec['color']+' '+shape,spec['color_rgb'],cfg['material_roughness']))
        if shape in ('sphere','torus'):
            for p in obj.data.polygons:p.use_smooth=True
        objects.append(obj)
    bpy.ops.object.camera_add();camera=bpy.context.object;camera.name='Moving camera';scene.camera=camera
    camera.data.type='PERSP';camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=cfg['camera_sensor_width']
    camera.data.lens=cfg['camera_sensor_width']/(2*math.tan(math.radians(cfg['fov_degrees'])/2));camera.data.dof.use_dof=False
    camera.data.clip_start=cfg['camera_clip_start'];camera.data.clip_end=cfg['floor_size']*cfg['camera_clip_end_floor_multiplier']
    mask=bpy.data.materials.new('Opaque emission for integer ID passes');mask.use_nodes=True;mask.node_tree.nodes.clear()
    emission=mask.node_tree.nodes.new('ShaderNodeEmission');emission.inputs['Color'].default_value=(0,0,0,1)
    material_output=mask.node_tree.nodes.new('ShaderNodeOutputMaterial');mask.node_tree.links.new(emission.outputs[0],material_output.inputs['Surface'])
    scene['mask_override_name']=mask.name
    scene.view_layers[0].use_pass_object_index=True;scene.use_nodes=True;nodes=scene.node_tree.nodes;nodes.clear()
    layers=nodes.new('CompositorNodeRLayers');composite=nodes.new('CompositorNodeComposite')
    scene.node_tree.links.new(layers.outputs['Image'],composite.inputs[0])
    output=nodes.new('CompositorNodeOutputFile');output.base_path=str(scratch);output.file_slots[0].path='id_'
    output.format.file_format='OPEN_EXR';output.format.color_mode='RGBA';output.format.color_depth='32'
    output.format.exr_codec='ZIP';scene.node_tree.links.new(layers.outputs['IndexOB'],output.inputs[0])
    bpy.context.view_layer.update()
    for obj,spec in zip(objects,arr['objects']):
        for a,b in zip(obj.dimensions,spec['dimensions']):assert abs(a-b)<1e-5,(obj.name,tuple(obj.dimensions),spec['dimensions'])
    return scene,objects,floor,{'blender_version':bpy.app.version_string,'blender_build_hash':bpy.app.build_hash.decode(),
        'python_version':sys.version,'platform':platform.platform(),'host':platform.node(),'hardware':hardware}
