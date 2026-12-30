"""Verify *local* snapshot bytes against the pinned Hugging Face revision."""
import hashlib
import json
from pathlib import Path
import sys


def verify(root: Path):
    spec = json.loads(Path('checkpoint.json').read_text('utf-8'))
    index = json.loads((root / 'model.safetensors.index.json').read_text('utf-8'))
    shards = {name for name in spec['files'] if name.endswith('.safetensors')}
    if set(index['weight_map'].values()) != shards:
        raise ValueError('Different shard inventory')
    for name, expected in spec['files'].items():
        file = root / name
        if len(expected) == 40:
            digest = hashlib.sha1(f'blob {file.stat().st_size}\0'.encode())
        else:
            digest = hashlib.sha256()
        with file.open('rb') as fp:
            for block in iter(lambda: fp.read(4 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'Checkpoint mismatch {name}: {digest.hexdigest()}')
    return spec


if __name__ == '__main__':
    print(verify(Path(sys.argv[1]))['revision'], 'verified')
