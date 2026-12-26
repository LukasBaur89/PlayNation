# -*- coding: utf-8 -*-
"""v2 Detail-Metriken je Gruppe: MAE, PSNR, SSIM (7x7) - restored vs input(Zero), relativ."""
import sys, json, math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hevc_restore_v1 import HevcRestoreV1
ROOT = Path('/mnt/e/pxplay/work/hevc_restore_data/groups')
CK = Path('/mnt/e/pxplay/work/hevc_restore_v2/best.pt')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
net = HevcRestoreV1(); ck = torch.load(CK, map_location='cpu'); net.load_state_dict(ck['state']); net.eval(); net.to(dev)

def ssim_torch(a, b):
    # a,b [1,1,H,W]
    C1 = 0.01**2; C2 = 0.03**2
    mu_a = F.avg_pool2d(a, 7, stride=1, padding=3); mu_b = F.avg_pool2d(b, 7, stride=1, padding=3)
    sa = F.avg_pool2d(a*a, 7, stride=1, padding=3) - mu_a*mu_a
    sb = F.avg_pool2d(b*b, 7, stride=1, padding=3) - mu_b*mu_b
    sab = F.avg_pool2d(a*b, 7, stride=1, padding=3) - mu_a*mu_b
    s = ((2*mu_a*mu_b + C1)*(2*sab + C2)) / ((mu_a*mu_a + mu_b*mu_b + C1)*(sa + sb + C2))
    return s.mean().item()

def psnr(mse): return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)

groups = sorted([d.name for d in ROOT.iterdir() if d.is_dir()])
res = {}
for g in groups:
    d = ROOT / g
    if not (d / 'meta.json').exists(): continue
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    split = meta.get('split')
    if split not in ('dev', 'blind'): continue
    mo = mz = so = sz = po = pz = 0.0; n = 0
    with torch.no_grad():
        for i in range(12):
            x = torch.from_numpy(np.load(d / ('input_%03d.npy' % i))).float()[None, None].to(dev)
            t = torch.from_numpy(np.load(d / ('target_%03d.npy' % i))).float()[None, None].to(dev)
            o = net(x)
            o_c = torch.clamp(o, 0.0, 1.0)
            mo += (o_c - t).abs().mean().item(); mz += (x - t).abs().mean().item()
            so += ssim_torch(o_c, t); sz += ssim_torch(x, t)
            po += psnr(((o_c - t) ** 2).mean().item()); pz += psnr(((x - t) ** 2).mean().item())
            n += 1
    res[g] = {'split': split, 'mae_out': mo/n, 'mae_zero': mz/n, 'rel_mae_pct': (mo - mz) / mz * 100.0,
              'ssim_out': so/n, 'ssim_zero': sz/n, 'd_ssim': (so - sz) / n,
              'psnr_out': po/n, 'psnr_zero': pz/n, 'd_psnr_db': (po - pz) / n}
    r = res[g]
    print('%-26s %-5s MAE %+6.2f%% | PSNR %+.4f dB | dSSIM %+.6f' % (g, split, r['rel_mae_pct'], r['d_psnr_db'], r['d_ssim']), flush=True)
Path('/mnt/e/pxplay/work/hevc_restore_v2/eval_metrics.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print('METRICS_DONE')
