"""Corrected full-test replay dump (runs ON Jetson Nano).

Follows ~/nano_replay.py main() exactly (same SmallCNN, weights, cv2 pipeline,
same run_policy with corrected NOTHING — logic unchanged), except it dumps
per-observation (label, state, invoked) + provenance instead of computing the
old buggy aggregates. Metrics are computed OFF-device with the corrected
summarize(); this script computes NO aggregates.
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.expanduser('~'))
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
cfg = json.load(open(HOME + '/frozen_full.json'))
weights = HOME + '/cls_full.pt'
net = N.SmallCNN()
net.load_state_dict(torch.load(weights, map_location='cpu'))
net.eval()
if torch.cuda.is_available():
    net = net.cuda()


def clf(x):
    with torch.no_grad():
        return net(x).argmax(1).item()


keys = sorted(manifest.keys())
print('spaces: %d cfg: %s' % (len(keys), json.dumps(cfg)), flush=True)
out = {'policies': {}, 'provenance': {
    'device': 'jetson-nano-A02',
    'run_utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'weights': weights, 'weights_sha256': sha(weights),
    'config': cfg, 'config_src': HOME + '/frozen_full.json',
    'manifest': HOME + '/full_days.json',
    'manifest_n_spaces': len(keys),
    'spot_dir': SPOT,
    'torch': torch.__version__,
    'cuda_available': bool(torch.cuda.is_available()),
    'runner': '/tmp/rerun_full_corrected.py '
              '(nano_replay.run_policy unmodified; no aggregates computed)',
}}
t0 = time.time()
for pol in ('B0', 'B1', 'B2', 'P1'):
    t1 = time.time()
    seqs = []
    for k in keys:
        for seg in manifest[k]:
            seq = []
            for rel, lab in seg:
                bgr = N.cv2.imread(os.path.join(SPOT, rel))
                assert bgr is not None, rel
                seq.append((bgr, lab))
            recs, _S = N.run_policy(seq, clf, pol, cfg, None)
            seqs.append([[r['label'], r['state'], 1 if r['invoked'] else 0]
                         for r in recs])
    out['policies'][pol] = seqs
    print('%s done %d seqs %.1fs' % (pol, len(seqs), time.time() - t1), flush=True)
out['provenance']['elapsed_s'] = round(time.time() - t0, 1)
with open('/tmp/rerun_full_corrected.json', 'w') as f:
    json.dump(out, f)
print('wrote /tmp/rerun_full_corrected.json', flush=True)
