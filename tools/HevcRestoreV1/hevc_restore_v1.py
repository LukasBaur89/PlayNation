"""IQ-014 HEVC-Restoration v1 (ChatGPT Runde 60): kompaktes Laplacian-Residualnetz, nur Luma.
Input [1,1,1080,1920] fp16 (Y' limited norm 0..1). Output = Input + r_fine + r_mid (Restoration, keine Detailerfindung).
MRLN-inspiriert: getrennte Frequenzbaender, je ein kleiner Residual-Branch; letzte Conv zero-init -> Start = Identitaet.
"""
import torch, torch.nn as nn, torch.nn.functional as F

CH = 16

class HevcRestoreV1(nn.Module):
    def __init__(self, ch=CH):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(ch, 1, 3, padding=1))
        self.mid = nn.Sequential(nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(ch, 1, 3, padding=1))
        for branch in (self.fine, self.mid):
            nn.init.zeros_(branch[-1].weight); nn.init.zeros_(branch[-1].bias)
        self.pad = 1

    def _blur(self, x):
        return F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)

    def forward(self, x):
        # reflect-pad 4 -> reduced border artifacts in eval too (cheap)
        p = 4
        xp = F.pad(x, (p, p, p, p), mode='reflect')
        b1 = self._blur(xp); l1 = xp - b1
        b2 = self._blur(b1); l2 = b1 - b2
        out = xp + self.fine(l1) + self.mid(l2)
        out = out[:, :, p:-p, p:-p]
        return out

def count_params(m):
    return sum(p.numel() for p in m.parameters())
