"""Configuration and immutable-input helpers (JSON is a YAML 1.2 subset)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text())
    assert len(cfg['object_counts']) == 12 and cfg['n_frames'] > cfg['alignment_frame'] > 0
    assert cfg['width'] == cfg['height'] and cfg['width'] % 2 == 0
    assert cfg['mask_samples'] == 1
    return cfg

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def data_digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def sources() -> dict[str,str]:
    return {p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
