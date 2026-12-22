"""A64.18: V2-Init (V1-Scale) unveraenderlich archivieren + SHA256 + Reproduzierbarkeitscheck."""
import json, hashlib, shutil, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train')
from a64_model_v2 import A64ResidualV2, transfer_from_v1, report as v2report
V1CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
ARCH = Path('/mnt/f/a64data/runs/archive_v2init'); ARCH.mkdir(parents=True, exist_ok=True)
MASK_SCALE = 0.9882413958011831
v1sd = torch.load(V1CKPT, map_location='cpu')
v1_sha = hashlib.sha256(V1CKPT.read_bytes()).hexdigest()
# Referenzmodell aus Transfer
m = A64ResidualV2(); m.load_state_dict(transfer_from_v1(v1sd, MASK_SCALE)); m.eval()
state32 = {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items()}
outpt = ARCH / 'A64ResidualV2_init_from_V1scale.pt'
torch.save(state32, outpt)
# Re-Validierung: Neu laden, Gewichte exakt gleich, Output identisch
m2 = A64ResidualV2(); sd2 = torch.load(outpt, map_location='cpu'); m2.load_state_dict(sd2); m2.eval()
exact = all(torch.equal(state32[k], sd2[k]) for k in state32)
x = torch.from_numpy(np.load('/mnt/e/pxplay/work/a64_materialized/dvb60/input_000.npy')).unsqueeze(0).float()
with torch.no_grad():
    o1 = m(x); o2 = m2(x)
maxdiff = float((o1 - o2).abs().max())
assert exact and maxdiff == 0.0 and bool(torch.isfinite(o2).all())
arch_sha = hashlib.sha256(outpt.read_bytes()).hexdigest()
cfg = {'name': 'A64ResidualV2_init_from_V1scale', 'model': 'A64ResidualV2', 'params': v2report()['params_total'],
       'gops': v2report()['gops_total'], 'input': [1,5,540,960], 'output': [1,4,540,960],
       'init_source_v1_checkpoint': str(V1CKPT), 'init_source_v1_sha256': v1_sha,
       'mask_scale': MASK_SCALE, 'derivation': 'conv0..conv5 = V1; tail.weight[:4], tail.bias[:4] = V1 x mask_scale (V1-Scale); no further training',
       'archive_checkpoint': str(outpt), 'archive_sha256': arch_sha,
       'state_tensors_exact': exact, 'output_maxdiff_vs_transfer_model': maxdiff,
       'note': 'Technical candidate / non-final weights; DVB60 overfit fixture (CC BY 4.0) only.'}
(ARCH / 'config.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
(ARCH / 'README_V2INIT.txt').write_text(
    'A64ResidualV2 Init = V1-Scale weight transfer (no further training)\n'
    'Source V1 checkpoint: %s\nV1 SHA256: %s\nMask scale (train mask mean A64.10): %.16f\n'
    'Archive file: %s\nArchive SHA256: %s\nDerivation: conv0..conv5 identical to V1; tail (24->4) = V1 tail[:4] * mask_scale (weights and bias).\n'
    'Output: 4 residual channels 0.12*tanh(delta); no mask. Technical candidate, not final/commercial weights.\n'
    % (V1CKPT, v1_sha, MASK_SCALE, outpt.name, arch_sha), encoding='utf-8')
print('A64_18_ARCHIVE', json.dumps({k: cfg[k] for k in ('archive_checkpoint','archive_sha256','init_source_v1_sha256','state_tensors_exact','output_maxdiff_vs_transfer_model')}), flush=True)
