"""A64.5: kleinerer Residual-Kandidat A64ResidualV1 (C=24, gleiche 7-Conv-Topologie)."""
import json, sys
from pathlib import Path
import torch, torch.nn as nn

RES_SCALE = 0.12
CH = 24
IN_CH = 5
OUT_CH = 5

class A64ResidualV1(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.conv0 = nn.Conv2d(IN_CH, ch, 3, padding=1)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv3 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv4 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv5 = nn.Conv2d(ch, ch, 3, padding=1)
        self.tail = nn.Conv2d(ch, OUT_CH, 3, padding=1)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        h0 = self.act(self.conv0(x))
        h1 = self.act(self.conv1(h0)) + h0
        h2 = self.act(self.conv2(h1)) + h1
        h3 = self.act(self.conv3(h2))
        h4 = self.act(self.conv4(h3)) + h3
        h5 = self.act(self.conv5(h4))
        o = self.tail(h5)
        res = torch.tanh(o[:, 0:4]) * RES_SCALE
        mask = torch.sigmoid(o[:, 4:5])
        return torch.cat([res, mask], dim=1)

def report():
    net = A64ResidualV1().eval()
    nparams = sum(p.numel() for p in net.parameters())
    H, W = 540, 960
    px = H * W
    layers = []
    total_mac = 0
    for name, m in net.named_modules():
        if isinstance(m, nn.Conv2d):
            cin, cout, k = m.in_channels, m.out_channels, m.kernel_size[0]
            mac_px = cin * cout * k * k
            mac = mac_px * px
            total_mac += mac
            layers.append({'layer': name, 'in': cin, 'out': cout, 'k': k,
                           'params': sum(p.numel() for p in m.parameters()),
                           'mac_per_px': mac_px, 'macs': mac, 'gops': round(2.0 * mac / 1e9, 3)})
    rep = {'name': 'A64ResidualV1', 'input': [1, IN_CH, H, W], 'output': [1, OUT_CH, H, W],
           'channels': CH, 'params_total': nparams, 'macs_total': total_mac,
           'gops_total': round(2.0 * total_mac / 1e9, 2), 'pixels': px, 'res_scale': RES_SCALE,
           'gops_ratio_vs_v0': round((2.0 * total_mac / 1e9) / 63.83, 3),
           'layers': layers}
    return net, rep

if __name__ == '__main__':
    net, rep = report()
    outdir = sys.argv[1] if len(sys.argv) > 1 else '.'
    with open(outdir + '/A64ResidualV1_report.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'layers'}, indent=1))
    for l in rep['layers']:
        print('  %-8s %dx%d->%d k=%d params=%d MAC/px=%d GOPS=%.2f' % (
            l['layer'], l['in'], l['in'], l['out'], l['k'], l['params'], l['mac_per_px'], l['gops']))
    torch.save(net.state_dict(), outdir + '/A64ResidualV1_init.pt')
    print('saved init')
