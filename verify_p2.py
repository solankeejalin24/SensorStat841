"""Project 2 part of verify.py (verify.py itself needs all five projects' data)."""
import hashlib, json
import numpy as np
from common import ROOT, SEEDS, load
from p2 import controls

manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
files = [f for f in manifest if f.startswith('project2_') and '/data/' in f]
for f in files:
    assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == manifest[f], f
streams = json.loads((ROOT / 'project2_sensor_drift/data/audit_streams.json').read_text())
total = 0
for t in range(1, 11):
    d = load(2, f'batch{t}.npz'); total += len(d['y'])
    assert d['X'].shape == (128, len(d['y'])) and np.isfinite(d['X']).all()
    if 3 <= t <= 9:
        for s in SEEDS:
            ids = streams[str(s)][str(t)]
            assert len(ids) == len(set(ids)) == 30 and max(ids) < len(d['y'])
assert total == 13910
d = load(2, 'batch2.npz')
for s in SEEDS:
    for name, X, y, orig in controls(d['X'], d['y'], s):
        if name == 'sensor_permutation':
            assert np.array_equal(np.sort(X[:8], axis=1), np.sort(d['X'][:8], axis=1))
            assert np.array_equal(X[8:], d['X'][8:])
        if name == 'class_mix':
            assert np.bincount(y).tolist() == [500] + [100] * 5 and np.array_equal(X, d['X'][:, orig])
print(f'PASS: {len(files)} data checksums, batch shapes, audit streams and both controls.')
