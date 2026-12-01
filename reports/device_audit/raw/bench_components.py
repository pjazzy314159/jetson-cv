"""Component benchmarks (runs ON Jetson Nano, AFTER rerun finishes).

1. Change-signal overhead: cv2 32x32 grayscale diff over spotfull crops (CPU).
2. Classifier-only latency: SmallCNN CUDA, batch=1, warmup + measured iters.
Raw per-iteration samples -> /tmp/bench_components.json. No aggregates
computed on-device; percentiles computed off-device. Reads only.
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.expanduser('~'))
import cv2
import numpy as np
import torch

import nano_replay as N

HOME = os.path.expanduser('~')
SPOT = os.environ.get('SPOT', HOME + '/spotfull')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


manifest = json.load(open(HOME + '/full_days.json'))
keys = sorted(manifest.keys())
paths = []
for k in keys:
    for seg in manifest[k]:
        for rel, _lab in seg:
            paths.append(os.path.join(SPOT, rel))
print('crops: %d' % len(paths), flush=True)

t0 = time.time()
sigs = []
for p in paths[:2000]:
    bgr = cv2.imread(p)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sigs.append(cv2.resize(g, (32, 32)).astype(np.float32))
t1 = time.time()
diffs = []
a = sigs[0]
for b in sigs[1:]:
    t = time.time()
    d = float(np.abs(b - a).mean())
    diffs.append((time.time() - t) * 1000.0)
    a = b
print('signal: %d diffs' % len(diffs), flush=True)

weights = HOME + '/cls_full.pt'
net = N.SmallCNN()
net.load_state_dict(torch.load(weights, map_location='cpu'))
net.eval().cuda()
x = torch.from_numpy(
    cv2.resize(cv2.imread(paths[0]), (128, 128)).astype(np.float32)
    / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()
for _ in range(20):
    with torch.no_grad():
        torch.cuda.synchronize()
        net(x)
        torch.cuda.synchronize()
infer = []
for p in paths[:500]:
    im = cv2.resize(cv2.imread(p), (128, 128)).astype(np.float32) / 255.0
    t = torch.from_numpy(im.transpose(2, 0, 1)).unsqueeze(0).cuda()
    torch.cuda.synchronize()
    s = time.time()
    with torch.no_grad():
        net(t)
    torch.cuda.synchronize()
    infer.append((time.time() - s) * 1000.0)
print('infer: %d iters' % len(infer), flush=True)

out = {
    'provenance': {
        'device': 'jetson-nano-A02',
        'run_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'weights': weights, 'weights_sha256': sha(weights),
        'torch': torch.__version__,
        'cuda_available': True,
        'n_crops_signal': len(diffs), 'n_iters_infer': len(infer),
        'warmup_infer': 20, 'resolution': '128x128', 'batch': 1,
    },
    'signal_diff_ms': diffs,
    'classifier_infer_ms': infer,
}
json.dump(out, open('/tmp/bench_components.json', 'w'))
print('wrote /tmp/bench_components.json', flush=True)
