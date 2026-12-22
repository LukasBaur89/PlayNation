"""A64.18: V2-Init (eingefrorener V1-Scale-Transfer) nach CoreML mlprogram fp16 konvertieren.
Keine Integration, kein Shipping. Parity-Messung erfolgt auf Geraet (CoreMLProbe)."""
import json, hashlib, shutil, sys, time
from pathlib import Path
import torch, coremltools as ct
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train')
from a64_model_v2 import A64ResidualV2, report as v2report
ARCH = Path('/mnt/f/a64data/runs/archive_v2init')
CKPT = ARCH / 'A64ResidualV2_init_from_V1scale.pt'
OUT = Path('/mnt/e/pxplay/work/ml_a64/A64ResidualV2.mlpackage')
t0 = time.time()
net = A64ResidualV2(); sd = torch.load(CKPT, map_location='cpu'); net.load_state_dict(sd); net.eval()
ck_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
example = torch.rand(1, 5, 540, 960)
tr = getattr(torch.jit, 'trace', None) or torch.jit._trace.trace
traced = tr(net, example)
with torch.no_grad():
    o = traced(example)
assert tuple(o.shape) == (1, 4, 540, 960) and bool(torch.isfinite(o).all())
print('torch out shape', tuple(o.shape), 'abs max', float(o.abs().max()), flush=True)
ml = ct.convert(
    traced,
    inputs=[ct.TensorType(name='input', shape=(1, 5, 540, 960))],
    outputs=[ct.TensorType(name='output')],
    compute_precision=ct.precision.FLOAT16,
    minimum_deployment_target=ct.target.iOS18,
    convert_to='mlprogram',
)
spec = ml.get_spec()
ins = [(i.name, list(i.type.multiArrayType.shape), int(i.type.multiArrayType.dataType)) for i in spec.description.input]
outs = [(o.name, list(o.type.multiArrayType.shape), int(o.type.multiArrayType.dataType)) for o in spec.description.output]
# Op-Zaehlung im mlProgram (Konstanten + Operationen)
ops = None
try:
    prog = spec.mlProgram
    fn = prog.functions['main']
    blk = fn.block
    ops = {'operations': len(blk.operations), 'consts': len(getattr(blk, 'operations', []))}
except Exception as e:
    ops = {'err': repr(e)}
ml.short_description = 'A64ResidualV2: 960x540 pixel-unshuffle luma residual (4ch, bounded 0.12, no mask), C=24; Init=V1-Scale (no finetune)'
if OUT.exists(): shutil.rmtree(OUT)
ml.save(str(OUT))
files = {str(p.relative_to(OUT)): p.stat().st_size for p in OUT.rglob('*') if p.is_file()}
rep = {'name': 'A64ResidualV2', 'model': 'A64ResidualV2 (V1-Scale init, no finetune)', 'arch': v2report(),
       'source_checkpoint': str(CKPT), 'source_checkpoint_sha256': ck_sha,
       'coreml_format': 'mlprogram', 'compute_precision': 'FLOAT16', 'minimum_deployment_target': 'iOS18',
       'spec_inputs': ins, 'spec_outputs': outs, 'ops': ops,
       'package_files': files, 'package_bytes': sum(files.values()),
       'weight_sha256': hashlib.sha256((OUT / 'Data/com.apple.CoreML/weights/weight.bin').read_bytes()).hexdigest() if (OUT / 'Data/com.apple.CoreML/weights/weight.bin').exists() else None,
       'torch': torch.__version__, 'coremltools': ct.__version__, 'convert_s': round(time.time() - t0, 1),
       'note': 'Offline conversion A64.18; no integration/shipping. Parity + M1 profile on device only.'}
Path('/mnt/e/pxplay/work/ml_a64/A64ResidualV2_coreml_report.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/e/pxplay/work/out/a64/a64_18_coreml_v2_report.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('A64_18_CONVERT', json.dumps({k: rep[k] for k in ('spec_inputs','spec_outputs','ops','package_bytes','package_files','weight_sha256','convert_s')}), flush=True)
