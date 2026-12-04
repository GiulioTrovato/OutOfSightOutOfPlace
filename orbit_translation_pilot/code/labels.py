"""Thresholds, inclusive event ranges and acceptance checks; no Blender dependency."""
from __future__ import annotations
from collections import defaultdict
from typing import Any
from geometry import intervals,longest_run

def status(reference: int, visible: int, cfg: dict[str,Any]) -> str:
    if not reference:return 'out_of_frame'
    fraction=visible/reference
    for key in ('complete','mostly','partial'):
        if fraction<=cfg[key+'_threshold']:return key
    return 'visible'

def events(visibility: dict[str,list[dict[str,Any]]], arr: dict[str,Any]) -> list[dict[str,Any]]:
    output=[];pair=arr['designed_occlusion']
    for object_id,rows in visibility.items():
        buckets=defaultdict(list)
        for row in rows:
            if row['status'] not in ('complete','mostly','partial'):continue
            counts=row['occluder_pixel_counts']
            dominant=max(counts,key=counts.get) if counts else None
            buckets[(row['status'],dominant)].append(row['frame'])
        for (state,dominant),frames in sorted(buckets.items()):
            counts=defaultdict(int)
            for f in frames:
                for identity,n in rows[f]['occluder_pixel_counts'].items():counts[identity]+=n
            total=sum(counts.values())
            output.append({'event_id':f'event_{len(output)+1:03d}',
                'target_event':object_id==pair['occluded'] and dominant==pair['occluder'],
                'occluded_object':object_id,'occluders':[{'object':k,'share_of_hidden_pixels':v/total} for k,v in sorted(counts.items(),key=lambda p:(-p[1],p[0]))],
                'status':state,'frame_ranges':intervals(frames),
                'min_visible_fraction':min(rows[f]['visible_fraction'] for f in frames)})
    return output

def acceptance(label: dict[str,Any], cfg: dict[str,Any]) -> dict[str,Any]:
    pair=label['designed_occlusion'];vis=label['visibility'];target=vis[pair['occluded']]
    complete=[r['frame'] for r in target if r['status']=='complete' and r['occluder_pixel_counts'].get(pair['occluder'],0)/max(1,r['reference_pixels']-r['visible_pixels'])>=cfg['minimum_designated_occluder_share']]
    mostly=[r['frame'] for r in target if r['status'] in ('complete','mostly')]
    failures=[];warnings=[]
    if label['camera']['level']=='ground':
        if longest_run(complete)<cfg['minimum_complete_run']:failures.append('Designed blocker lacks three consecutive complete target frames')
        for identity,rows in vis.items():
            if identity!=pair['occluded'] and any(r['status']=='complete' for r in rows):failures.append('Unintended complete occlusion: '+identity)
    else:
        for identity,rows in vis.items():
            if any(r['status'] in ('complete','mostly') for r in rows):warnings.append('Elevated mostly/complete: '+identity)
    if label['camera']['type']=='orbit':
        for identity,rows in vis.items():
            n=sum(r['visible_fraction'] is not None and r['visible_fraction']>=cfg['orbit_visible_threshold'] for r in rows)
            if n<cfg['minimum_orbit_visible_frames']:failures.append(f'{identity} has only {n} orbit frames at least 80% visible')
        if label['camera']['level']=='ground' and complete:
            n=sum(r['visible_fraction'] is not None and r['visible_fraction']>=cfg['orbit_visible_threshold'] and (r['frame']<min(complete) or r['frame']>max(complete)) for r in target)
            if n<cfg['minimum_target_visible_frames']:failures.append('Target lacks visible frames outside its occlusion run')
    if any(r['touches_border'] or r['status']=='out_of_frame' for rows in vis.values() for r in rows):
        failures.append('Reference silhouette cropped or out of frame')
    return {'passed':not failures,'failures':failures,'warnings':warnings,'complete_frames':complete,
        'longest_complete_run':longest_run(complete),'mostly_or_better_frames':mostly,
        'minimum_target_visible_fraction':min((r['visible_fraction'] for r in target if r['visible_fraction'] is not None),default=None)}
