"""Deterministic scene geometry, constant-speed cameras and analytic checks."""
from __future__ import annotations
import math
import random
from typing import Any, Iterable
from common import data_digest

Vec = tuple[float,float,float]

def dot(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(x*y for x,y in zip(a,b))

def rotate(v: Iterable[float], angle: float) -> Vec:
    x,y,z = v; c,s = math.cos(angle),math.sin(angle)
    return (c*x-s*y,s*x+c*y,z)

def quaternion(right: Vec, up: Vec, forward: Vec) -> list[float]:
    # Camera columns are local X, local Y, local Z (backward); Blender order wxyz.
    m = [[right[i],up[i],-forward[i]] for i in range(3)]
    tr = sum(m[i][i] for i in range(3))
    if tr > 0:
        s = math.sqrt(tr+1)*2
        q = [s/4,(m[2][1]-m[1][2])/s,(m[0][2]-m[2][0])/s,(m[1][0]-m[0][1])/s]
    else:
        i=max(range(3),key=lambda k:m[k][k]);j=(i+1)%3;k=(i+2)%3
        s=math.sqrt(1+m[i][i]-m[j][j]-m[k][k])*2
        q=[0.0]*4;q[0]=(m[k][j]-m[j][k])/s;q[i+1]=s/4
        q[j+1]=(m[j][i]+m[i][j])/s;q[k+1]=(m[k][i]+m[i][k])/s
    norm=math.sqrt(dot(q,q));return [v/norm for v in q]

def camera_poses(arr: dict[str,Any], kind: str, level: str, cfg: dict[str,Any]) -> list[dict[str,Any]]:
    phi=math.radians(arr['layout_rotation_degrees']); elev=level=='elevated'
    beta=math.radians(cfg['elevation_degrees']) if elev else 0.0
    R=cfg['orbit_radius'] if kind=='orbit' else cfg['translation_distance']
    h=cfg['focus_height']+R*math.tan(beta) if elev else cfg['ground_height']
    result=[];n=cfg['n_frames'];direction=arr['camera_directions'][kind]
    for i in range(n):
        t=(i-cfg['alignment_frame'])/(n-1)
        theta=direction*t*math.radians(cfg['orbit_arc_degrees']) if kind=='orbit' else 0.0
        location=(R*math.sin(theta),-R*math.cos(theta),h) if kind=='orbit' else (direction*t*cfg['translation_length'],-R,h)
        right=rotate((math.cos(theta),math.sin(theta),0),phi)
        forward=rotate((-math.sin(theta)*math.cos(beta),math.cos(theta)*math.cos(beta),-math.sin(beta)),phi)
        up=rotate((-math.sin(theta)*math.sin(beta),math.cos(theta)*math.sin(beta),math.cos(beta)),phi)
        location=rotate(location,phi)
        result.append({'frame':i,'time_seconds':i/cfg['fps'],'location':list(location),
            'rotation_quaternion_wxyz':quaternion(right,up,forward),'right':list(right),'up':list(up),'forward':list(forward)})
    return result

def project(point: Iterable[float], pose: dict[str,Any], cfg: dict[str,Any]) -> tuple[float,float,float]:
    delta=[x-y for x,y in zip(point,pose['location'])];depth=dot(delta,pose['forward'])
    if depth<=0: return (float('inf'),float('inf'),depth)
    f=cfg['width']/(2*math.tan(math.radians(cfg['fov_degrees'])/2))
    return (cfg['width']/2+f*dot(delta,pose['right'])/depth,
            cfg['height']/2-f*dot(delta,pose['up'])/depth,depth)

def box_corners(obj: dict[str,Any]) -> list[Vec]:
    x,y,z=obj['position'];height=obj['dimensions'][2]
    return [(x+dx,y+dy,z+dz) for dx in (-.5,.5) for dy in (-.5,.5) for dz in (-height/2,height/2)]

def footprint_gap(a: dict[str,Any], b: dict[str,Any]) -> float:
    return math.hypot(max(0,abs(a['position'][0]-b['position'][0])-1),max(0,abs(a['position'][1]-b['position'][1])-1))

def arrangement(index: int, attempt: int, cfg: dict[str,Any]) -> dict[str,Any]:
    seed=cfg['seed']+104729*index+1000003*attempt;rng=random.Random(seed)
    blocker=cfg['occluder_shapes'][(index+cfg['occluder_start_offset'])%len(cfg['occluder_shapes'])]
    target=cfg['pilot_target_shape'] if index==0 else rng.choice([s for s in cfg['shapes'] if s!=blocker])
    n=cfg['object_counts'][index]
    shapes=[blocker,target]+rng.sample([s for s in cfg['shapes'] if s not in (blocker,target)],n-2)
    rng.shuffle(shapes);colors=rng.sample(list(cfg['colors']),n)
    phi=rng.choice(cfg['layout_yaw_choices']);angle=math.radians(phi);a=cfg['pair_half_separation']
    slots=rng.sample(cfg['foreground_slots'],n-2);extra=iter(slots);objects=[];pair={}
    for j,(shape,color) in enumerate(zip(shapes,colors)):
        height=2*cfg['torus_minor_radius'] if shape=='torus' else 1.0
        if shape==blocker:local=(0,-a,height/2);pair['occluder']=f'obj_{j+1:02d}'
        elif shape==target:local=(0,a,height/2);pair['occluded']=f'obj_{j+1:02d}'
        else:local=(next(extra)+rng.uniform(-cfg['layout_jitter'],cfg['layout_jitter']),-a+rng.uniform(-cfg['layout_jitter'],cfg['layout_jitter']),height/2)
        hex_color=cfg['colors'][color]
        objects.append({'id':f'obj_{j+1:02d}','index':j+1,'shape':shape,'color':color,'color_hex':'#'+hex_color,
            'color_rgb':[int(hex_color[k:k+2],16)/255 for k in (0,2,4)],'position':list(rotate(local,angle)),
            'local_position':list(local),'yaw':0.0,'dimensions':[1.0,1.0,height]})
    result={'arrangement_id':f'arr{index:03d}','seed':seed,'attempt':attempt,'n_objects':n,'objects':objects,
        'designed_occlusion':pair,'layout_rotation_degrees':phi,
        'camera_directions':{k:rng.choice([-1,1]) for k in ('orbit','translation')},
        'identity_policy':'Distinct shapes and distinct colors within arrangement',
        'geometry_policy':'All primitives fit the unit bounding box; horizontal torus height is 0.30'}
    result['scene_content_sha256']=data_digest({'objects':objects,'lighting':{k:cfg[k] for k in ('sun_energy','sun_angle_degrees','sun_rotation_degrees','world_strength','floor_srgb','material_roughness')}})
    validate_geometry(result,cfg)
    return result

def validate_geometry(arr: dict[str,Any],cfg: dict[str,Any]) -> None:
    objs=arr['objects'];assert len({o['shape'] for o in objs})==len(objs)==len({o['color'] for o in objs})
    for j,a in enumerate(objs):
        assert abs(a['position'][2]-a['dimensions'][2]/2)<1e-10
        for b in objs[:j]: assert footprint_gap(a,b)>=cfg['min_footprint_gap']
    margin=cfg['framing_margin_pixels']
    for kind in ('orbit','translation'):
        for level in ('ground','elevated'):
            for pose in camera_poses(arr,kind,level,cfg):
                for obj in objs:
                    for corner in box_corners(obj):
                        u,v,d=project(corner,pose,cfg)
                        if not (d>0 and margin<=u<=cfg['width']-margin and margin<=v<=cfg['height']-margin):
                            raise ValueError(f"Frustum failure: {arr['arrangement_id']} {kind} {level} {pose['frame']} {obj['id']} {(u,v,d)}")

def intervals(frames: Iterable[int]) -> list[list[int]]:
    result=[]
    for i in sorted(set(frames)):
        if not result or i>result[-1][1]+1:result.append([i,i])
        else:result[-1][1]=i
    return result

def longest_run(frames: Iterable[int]) -> int:
    return max((b-a+1 for a,b in intervals(frames)),default=0)
