# -*- coding: utf-8 -*-
"""Schaerfe-Deckel-Check v4 (Nutzer-Rote-Linie: keine zusaetzliche Schaerfe):
Gradientenenergie (Sobel) und Hochfrequenzenergie (Laplace-Std) von
restauriert vs. Original (target) vs. Input (Zero). out darf target nicht ueberschreiten."""
import sys, json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hevc_restore_v1 import HevcRestoreV1
ROOT = Path('/mnt/e/pxplay/work/hevc_restore_data/groups')
CK = Path('/mnt/e/pxplay/work/hevc_restore_v4/best.pt')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
net = HevcRestoreV1(); net.load_state_dict(torch.load(CK, map_location='cpu')['state']); net.eval(); net.to(dev)

def grad_mag(x):
    # x [1,1,H,W]
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=x.device).view(1,1,3,3)
    gx = F.conv2d(x, kx, padding=1); gy = F.conv2d(x, kx.transpose(2,3), padding=1)
    return torch.sqrt(gx*gx + gy*gy + 1e-12).mean().item()

def lap_std(x):
    k = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32, device=x.device).view(1,1,3,3)
    l = F.conv2d(x, k, padding=1)
    return l.std().item()

rows = {}
for d in sorted(ROOT.iterdir()):
    m = d / 'meta.json'
    if not d.is_dir() or not m.exists(): continue
    meta = json.loads(m.read_text(encoding='utf-8'))
    if meta.get('split') not in ('dev','blind'): continue
    g = d.name
    G = {'in':0.0,'out':0.0,'tgt':0.0,'l_in':0.0,'l_out':0.0,'l_tgt':0.0}
    with torch.no_grad():
        for i in range(12):
            x = torch.from_numpy(np.load(d/('input_%03d.npy'%i))).float()[None,None].to(dev)
            t = torch.from_numpy(np.load(d/('target_%03d.npy'%i))).float()[None,None].to(dev)
            o = torch.clamp(net(x),0,1)
            G['in']+=grad_mag(x); G['out']+=grad_mag(o); G['tgt']+=grad_mag(t)
            G['l_in']+=lap_std(x); G['l_out']+=lap_std(o); G['l_tgt']+=lap_std(t)
    for k in G: G[k]/=12
    rows[g] = {'split':meta.get('split'), 'grad_in':G['in'],'grad_out':G['out'],'grad_tgt':G['tgt'],
               'grad_out_vs_tgt_pct':(G['out']-G['tgt'])/G['tgt']*100.0, 'grad_out_vs_in_pct':(G['out']-G['in'])/G['in']*100.0,
               'lap_in':G['l_in'],'lap_out':G['l_out'],'lap_tgt':G['l_tgt'],
               'lap_out_vs_tgt_pct':(G['l_out']-G['l_tgt'])/G['l_tgt']*100.0}
    r = rows[g]
    print('%-24s %-5s grad out/tgt %+6.2f%%  grad out/in %+6.2f%%  lap out/tgt %+6.2f%%' % (g, r['split'], r['grad_out_vs_tgt_pct'], r['grad_out_vs_in_pct'], r['lap_out_vs_tgt_pct']), flush=True)
Path('/mnt/e/pxplay/work/hevc_restore_v4/sharpness_check.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
print('SHARPNESS_CHECK_DONE')
