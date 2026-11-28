"""Shared run metadata and statistics."""
import hashlib
import json
from pathlib import Path
import statistics

SEEDS = (1111, 2222, 3333)
ROOT = Path(__file__).resolve().parent.parent
PATCH = ROOT / 'patches/stanza-1.14.0.patch'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_config(path, configuration):
    if path.is_file():
        if read_json(path) != configuration:
            raise ValueError(f'Settings changed for {path.parent}. Choose another output directory.')
    else:
        write_json(path, configuration)


def describe(values):
    return {'mean': statistics.mean(values),
            'sample_sd': statistics.stdev(values) if len(values) > 1 else None,
            'n': len(values)}


def configure_device(device, memory_gib=None):
    """Select an inference device; physical GPU placement belongs to the caller."""
    import torch
    selected = torch.device(device)
    if selected.type == 'cuda':
        torch.cuda.set_device(selected)
        if memory_gib is not None:
            total = torch.cuda.get_device_properties(selected).total_memory
            fraction = memory_gib * 1024**3 / total
            if not 0 < fraction <= 1:
                raise ValueError('The optional CUDA memory limit must fit the selected device')
            torch.cuda.set_per_process_memory_fraction(fraction, selected)
    return str(selected)
