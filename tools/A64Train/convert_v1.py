import sys
from pathlib import Path
import torch
import coremltools as ct

sys.path.insert(0, str(Path(__file__).parent))
from a64_model_v1 import A64ResidualV1

HERE = Path(__file__).parent
out_path = HERE / 'A64ResidualV1.mlpackage'
net = A64ResidualV1().eval()
net.load_state_dict(torch.load(str(HERE / 'A64ResidualV1_init.pt'), map_location='cpu'))
example = torch.rand(1, 5, 540, 960)
tr = getattr(torch.jit, 'trace', None) or torch.jit._trace.trace
traced = tr(net, example)
o = traced(example)
print('torch out shape', tuple(o.shape), 'res max', float(o[:, 0:4].abs().max()))
ml = ct.convert(
    traced,
    inputs=[ct.TensorType(name='input', shape=(1, 5, 540, 960))],
    outputs=[ct.TensorType(name='output')],
    compute_precision=ct.precision.FLOAT16,
    minimum_deployment_target=ct.target.iOS18,
    convert_to='mlprogram',
)
spec = ml.get_spec()
print('spec inputs:', [(i.name, list(i.type.multiArrayType.shape), i.type.multiArrayType.dataType) for i in spec.description.input])
print('spec outputs:', [(o.name, list(o.type.multiArrayType.shape), o.type.multiArrayType.dataType) for o in spec.description.output])
ml.short_description = 'A64ResidualV1: 960x540 pixel-unshuffle luma residual (4ch, bounded) + reliability mask (1ch), C=24'
if out_path.exists():
    import shutil; shutil.rmtree(out_path)
ml.save(str(out_path))
print('saved', out_path, 'size', sum(f.stat().st_size for f in out_path.rglob('*') if f.is_file()))
