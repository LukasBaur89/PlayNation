# -*- coding: utf-8 -*-
"""IQ-014 HEVC-Restoration v2 -> CoreML mlprogram fp16, Input [1,1,1080,1920] Y' -> Output [1,1,1080,1920] Y'.
Ersetzt das v1-Modell unter demselben Bundle-Namen HevcRestoreV1 (gleiche Architektur/Schnittstelle)."""
import json, sys, time, shutil
from pathlib import Path
import torch, coremltools as ct
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hevc_restore_v1 import HevcRestoreV1, count_params

CKPT = Path('/mnt/e/pxplay/work/hevc_restore_v2/best.pt')
OUT = Path('/mnt/e/pxplay/work/pylux-repo/tools/CoreMLProbe/HevcRestoreV1.mlpackage')
t0 = time.time()
ck = torch.load(CKPT, map_location='cpu')
net = HevcRestoreV1(); net.load_state_dict(ck['state']); net.eval()
print('ckpt step', ck.get('step'), 'dev_mae', ck.get('dev_mae'), 'params', count_params(net), flush=True)
example = torch.rand(1, 1, 1080, 1920)
with torch.no_grad():
    o = net(example)
    assert tuple(o.shape) == (1, 1, 1080, 1920) and bool(torch.isfinite(o).all())
traced = torch.jit.trace(net, example)
traced.save('/mnt/e/pxplay/work/hevc_restore_v2/HevcRestoreV1_traced.pt')
ml = ct.convert(
    traced,
    inputs=[ct.TensorType(name='input', shape=(1, 1, 1080, 1920))],
    outputs=[ct.TensorType(name='output')],
    compute_precision=ct.precision.FLOAT16,
    minimum_deployment_target=ct.target.iOS18,
    convert_to='mlprogram',
)
spec = ml.get_spec()
ins = [(i.name, list(i.type.multiArrayType.shape), int(i.type.multiArrayType.dataType)) for i in spec.description.input]
outs = [(o.name, list(o.type.multiArrayType.shape), int(o.type.multiArrayType.dataType)) for o in spec.description.output]
print('spec in', ins, 'out', outs, 'convert_s', round(time.time() - t0, 1), flush=True)
if OUT.exists():
    shutil.rmtree(OUT)
OUT.parent.mkdir(parents=True, exist_ok=True)
ml.save(str(OUT))
rep = {'ckpt': str(CKPT), 'ckpt_step': ck.get('step'), 'dev_mae': ck.get('dev_mae'), 'params': count_params(net),
       'inputs': ins, 'outputs': outs, 'opset': 'iOS18 mlprogram float16', 'model_ver': 'v2'}
(OUT.parent / 'HevcRestoreV1_report.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
print('CONVERT_V2_DONE', OUT, flush=True)
