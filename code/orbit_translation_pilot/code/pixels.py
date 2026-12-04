"""Lossless integer masks and rendered-pixel visibility measurements."""
from __future__ import annotations
import struct
import zlib
from pathlib import Path
from typing import Any
import numpy as np
from common import digest
from labels import status

def save_mask(path: Path, pixels: np.ndarray) -> None:
    data=np.asarray(pixels,dtype=np.uint8);h,w=data.shape
    def chunk(kind: bytes,payload: bytes) -> bytes:
        return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
    raw=b''.join(b'\x00'+row.tobytes() for row in data)
    content=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,0,0,0,0))+chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b'')
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)

def measure(full: np.ndarray, reference: np.ndarray, obj_index: int, frame: int, cfg: dict[str,Any]) -> dict[str,Any]:
    reference=reference.astype(bool);visible=full==obj_index
    if np.any(visible & ~reference):raise AssertionError('Full-scene visible mask exceeds object-alone reference')
    ref=int(reference.sum());n=int(visible.sum());hidden=reference & ~visible
    ids,counts=np.unique(full[hidden],return_counts=True)
    if len(ids) and 0 in ids:raise AssertionError('Hidden reference pixels lack an object occluder')
    attribution={f'obj_{int(i):02d}':int(c) for i,c in zip(ids,counts)}
    assert sum(attribution.values())==ref-n
    return {'frame':frame,'reference_pixels':ref,'visible_pixels':n,'visible_fraction':n/ref if ref else None,
        'touches_border':bool(reference[0].any() or reference[-1].any() or reference[:,0].any() or reference[:,-1].any()),
        'status':status(ref,n,cfg),'occluder_pixel_counts':attribution}
