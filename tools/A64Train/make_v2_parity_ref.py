"""A64.18: Paritaets-Referenz fuer V2-Init CoreML vs PyTorch float32 erzeugen.
Input: realer materialisierter Holdout-Input (dvb_holdoutE/input_000.npy [5,540,960] fp16).
Referenz: A64ResidualV2 (archivierte V2-Init Gewichte, float32) auf demselben Input.
Erzeugt Rohdateien fuer die CoreMLProbe-App + Report."""
import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train')
from a64_model_v2 import A64ResidualV2
ARCH = Path('/mnt/f/a64data/runs/archive_v2init/A64ResidualV2_init_from_V1scale.pt')
SRC = Path('/mnt/e/pxplay/work/a64_materialized/dvb_holdoutE/input_000.npy')
REPO = Path('/mnt/e/pxplay/work/pylux-repo/tools/CoreMLProbe')
OUT = Path('/mnt/e/pxplay/work/out/a64')
x_np = np.load(SRC).astype(np.float16)
assert x_np.shape == (5, 540, 960) and np.isfinite(x_np).all()
x = torch.from_numpy(x_np).unsqueeze(0).float()  # [1,5,540,960] fp32 (gleiche Werte wie fp16-Input)
sd = torch.load(ARCH, map_location='cpu')
m32 = A64ResidualV2(); m32.load_state_dict(sd); m32.eval()
with torch.no_grad():
    ref = m32(x).numpy().astype(np.float32)          # [1,4,540,960]
    m16 = A64ResidualV2(); m16.load_state_dict(sd); m16 = m16.half(); m16.eval()
    ref16 = m16(x_np[None].astype(np.float16) if False else torch.from_numpy(x_np).unsqueeze(0)).float().numpy()
assert ref.shape == (1, 4, 540, 960) and np.isfinite(ref).all()
inp_b = x_np.tobytes(); ref_b = ref.tobytes()
(REPO / 'A64V2ParityInput.f16').write_bytes(inp_b)
(REPO / 'A64V2ParityRef.f32').write_bytes(ref_b)
d = (ref16 - ref)
rep = {'input_source': str(SRC), 'input_shape': [1, 5, 540, 960], 'input_dtype': 'float16',
       'input_sha256': hashlib.sha256(inp_b).hexdigest(), 'input_bytes': len(inp_b),
       'reference_checkpoint': str(ARCH), 'reference_checkpoint_sha256': hashlib.sha256(ARCH.read_bytes()).hexdigest(),
       'reference_shape': [1, 4, 540, 960], 'reference_dtype': 'float32', 'reference_sha256': hashlib.sha256(ref_b).hexdigest(),
       'reference_bytes': len(ref_b),
       'ref_abs_mean': float(np.abs(ref).mean()), 'ref_rms': float((ref.astype(np.float64)**2).mean()**0.5),
       'ref_min': float(ref.min()), 'ref_max': float(ref.max()),
       'torch_fp16_vs_fp32_max_abs': float(np.abs(d).max()), 'torch_fp16_vs_fp32_mae': float(np.abs(d).mean()),
       'note': 'Parity reference for CoreMLProbe V2 (A64.18); same input bytes fed to CoreML (fp16) and PyTorch fp32.'}
(OUT / 'a64_18_parity_ref.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_18_PARITY_REF', json.dumps({k: rep[k] for k in ('input_sha256','reference_sha256','ref_abs_mean','ref_rms','ref_min','ref_max','torch_fp16_vs_fp32_max_abs','torch_fp16_vs_fp32_mae')}), flush=True)
