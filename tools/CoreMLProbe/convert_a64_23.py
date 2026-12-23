import sys, json, time, hashlib, shutil
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import coremltools as ct
HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/A64Train')
from a64_model_v2 import A64ResidualV2, RES_SCALE
CKPT = Path('/mnt/e/pxplay/work/a64_training23/v2_20261223/A64ResidualV2_s20261223_best_dev.pt')
OUTPKG = Path('/mnt/e/pxplay/work/pylux-repo/tools/CoreMLProbe/A64ResidualV2.mlpackage')
REPORT = Path('/mnt/e/pxplay/work/out/a64/a64_23_v2_s20261223_coreml_report.json')
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()
ck = torch.load(str(CKPT), map_location='cpu', weights_only=False)
net = A64ResidualV2().eval()
net.load_state_dict(ck['state_dict'])
ck_sha = sha_file(CKPT)
print('checkpoint', CKPT, 'step', ck.get('step'), 'sha', ck_sha, flush=True)
example = torch.rand(1, 5, 540, 960)
traced = torch.jit.trace(net, example)
o = traced(example)
print('torch out shape', tuple(o.shape), 'range', float(o.min()), float(o.max()), flush=True)
t0 = time.time()
ml = ct.convert(traced, inputs=[ct.TensorType(name='input', shape=(1, 5, 540, 960))], outputs=[ct.TensorType(name='output')],
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS18, convert_to='mlprogram')
spec = ml.get_spec()
print('convert_s', round(time.time() - t0, 1), 'input', [(i.name, list(i.type.multiArrayType.shape), i.type.multiArrayType.dataType) for i in spec.description.input])
print('spec outputs', [(x.name, list(x.type.multiArrayType.shape), x.type.multiArrayType.dataType) for x in spec.description.output])
ml.short_description = 'A64.23: A64ResidualV2 (fresh-init, 360 train frames, seeds 20261223, best dev step %s): 540x960 input 5ch -> 4ch residual (tanh*0.12), no mask, C=24' % ck.get('step')
tmp_pkg = Path('/mnt/f/a64data/tmp_regen/A64ResidualV2_new.mlpackage')
if tmp_pkg.exists(): shutil.rmtree(tmp_pkg)
ml.save(str(tmp_pkg))
if OUTPKG.exists(): shutil.rmtree(OUTPKG)
shutil.copytree(tmp_pkg, OUTPKG)
pkg_bytes = sum(f.stat().st_size for f in OUTPKG.rglob('*') if f.is_file())
wbin = OUTPKG / 'Data/com.apple.CoreML/weights/weight.bin'
# Parity: PyTorch FP32 (master) vs simulated CoreML FP16 (weights cast half + fp16 input, FP32 output compare)
dev = torch.device('cuda')
m32 = net.float().to(dev).eval(); m16 = A64ResidualV2().eval().to(dev).half(); m16.load_state_dict({k: v.to(dev).half() for k, v in ck['state_dict'].items()})
# real sample inputs from dev groups
dev_roots = ['/mnt/c/a64tmp/materialized23/a6423_netflix_nocturne_60', '/mnt/c/a64tmp/materialized23/a6423_live_hdr_CourtYard_60']
samples = []
for root in dev_roots:
    for i in (0, 30):
        samples.append(np.load(Path(root) / ('input_%03d.npy' % i)))
stats = {'n': 0, 'max_abs': 0.0, 'sum_abs': 0.0, 'sq': 0.0, 'fp32_min': 1e9, 'fp32_max': -1e9, 'fp16_min': 1e9, 'fp16_max': -1e9, 'nonfinite_fp32': 0, 'nonfinite_fp16': 0}
with torch.no_grad():
    for a in samples:
        x32 = torch.from_numpy(a).unsqueeze(0).float().to(dev); x16 = torch.from_numpy(a).unsqueeze(0).half().to(dev)
        y32 = m32(x32); y16 = m16(x16).float(); d = (y32 - y16).abs()
        stats['n'] += y32.numel(); stats['max_abs'] = max(stats['max_abs'], float(d.max())); stats['sum_abs'] += float(d.sum()); stats['sq'] += float((d * d).sum())
        stats['fp32_min'] = min(stats['fp32_min'], float(y32.min())); stats['fp32_max'] = max(stats['fp32_max'], float(y32.max()))
        stats['fp16_min'] = min(stats['fp16_min'], float(y16.min())); stats['fp16_max'] = max(stats['fp16_max'], float(y16.max()))
        stats['nonfinite_fp32'] += int((~torch.isfinite(y32)).sum()); stats['nonfinite_fp16'] += int((~torch.isfinite(y16)).sum())
parity = {'n_values': stats['n'], 'max_abs_diff_fp32_vs_fp16': stats['max_abs'], 'mean_abs_diff': stats['sum_abs'] / stats['n'], 'rmse_diff': (stats['sq'] / stats['n']) ** 0.5,
          'fp32_output_min': stats['fp32_min'], 'fp32_output_max': stats['fp32_max'], 'fp16_output_min': stats['fp16_min'], 'fp16_output_max': stats['fp16_max'],
          'nonfinite_fp32': stats['nonfinite_fp32'], 'nonfinite_fp16': stats['nonfinite_fp16'], 'res_scale': RES_SCALE,
          'within_res_scale_fp32': stats['fp32_min'] >= -RES_SCALE - 1e-5 and stats['fp32_max'] <= RES_SCALE + 1e-5,
          'note': 'Simulierte CoreML-FLOAT16-Ausfuehrung: Gewichte/Input fp16, FP32-Ausgabe; Vergleich gegen FP32-Master auf 4 realen Dev-Frames (volle 540x960).'}
report = {'name': 'A64ResidualV2_A64.23_s20261223_step%d' % ck.get('step'), 'source_checkpoint': str(CKPT), 'source_checkpoint_sha256': ck_sha, 'step': ck.get('step'),
          'dev_mean_group_mae_at_best': ck.get('dev_mean_group_mae'), 'protocol': 'A64.23', 'coreml_format': 'mlprogram', 'compute_precision': 'FLOAT16', 'minimum_deployment_target': 'iOS18',
          'spec_inputs': [(i.name, list(i.type.multiArrayType.shape), int(i.type.multiArrayType.dataType)) for i in spec.description.input],
          'spec_outputs': [(x.name, list(x.type.multiArrayType.shape), int(x.type.multiArrayType.dataType)) for x in spec.description.output],
          'package_bytes': pkg_bytes, 'weight_sha256': sha_file(wbin) if wbin.exists() else None, 'parity_fp32_vs_fp16_sim': parity,
          'torch': torch.__version__, 'coremltools': ct.__version__, 'converted': time.strftime('%Y-%m-%d %H:%M:%S')}
REPORT.write_text(json.dumps(report, indent=1), encoding='utf-8')
print('PACKAGE', OUTPKG, 'bytes', pkg_bytes, 'weight_sha', report['weight_sha256'], flush=True)
print('PARITY', json.dumps(parity), flush=True)
