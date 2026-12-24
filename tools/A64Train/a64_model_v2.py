"""A64.14: A64ResidualV2 – reine Residualarchitektur ohne Maske (4 Output-Kanaele, C=24)."""
import torch, torch.nn as nn
RES_SCALE = 0.12
CH = 24; IN_CH = 5; OUT_CH = 4

class A64ResidualV2(nn.Module):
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
        return torch.tanh(self.tail(h5)) * RES_SCALE

def transfer_from_v1(v1_state, mask_scale=1.0):
    sd = {k: v.clone() for k, v in v1_state.items() if not k.startswith('tail.')}
    w = v1_state['tail.weight'][:4].clone(); b = v1_state['tail.bias'][:4].clone()
    sd['tail.weight'] = w * float(mask_scale); sd['tail.bias'] = b * float(mask_scale)
    return sd

def report():
    net = A64ResidualV2().eval(); px = 540 * 960; layers = []; total_mac = 0
    for name, m in net.named_modules():
        if isinstance(m, nn.Conv2d):
            cin, cout, k = m.in_channels, m.out_channels, m.kernel_size[0]
            mac_px = cin * cout * k * k; total_mac += mac_px * px
            layers.append({'layer': name, 'in': cin, 'out': cout, 'k': k,
                           'params': sum(p.numel() for p in m.parameters()), 'mac_per_px': mac_px,
                           'gops': round(2.0 * mac_px * px / 1e9, 3)})
    return {'name': 'A64ResidualV2', 'channels': CH, 'out_channels': OUT_CH,
            'input': [1, 5, 540, 960], 'output': [1, 4, 540, 960], 'mask': False,
            'params_total': sum(p.numel() for p in net.parameters()), 'macs_total': total_mac,
            'gops_total': round(2.0 * total_mac / 1e9, 2), 'res_scale': RES_SCALE,
            'v1_params': 28229, 'v1_gops': 29.11, 'params_delta': sum(p.numel() for p in net.parameters()) - 28229,
            'gops_delta_pct': round((2.0 * total_mac / 1e9 / 29.11 - 1.0) * 100.0, 3), 'layers': layers}

if __name__ == '__main__':
    import json, sys
    rep = report(); print(json.dumps({k: v for k, v in rep.items() if k != 'layers'}, indent=1))
    if len(sys.argv) > 1:
        open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(rep, indent=1))
