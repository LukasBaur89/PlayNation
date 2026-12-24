import numpy as np
import torch
from PIL import Image

CROPS = {'Flowers': (380, 700, 420, 600), 'Porsche': (360, 760, 420, 600)}
DEFAULT = (360, 700, 420, 600)

def _to8(a):
    if torch.is_tensor(a):
        v = torch.clamp(a, 0, 1)[0, 0].detach().cpu().numpy()
    else:
        v = np.clip(a, 0, 1)
    return (v ** (1 / 2.2) * 255.0).astype(np.uint8)

def save_crop(path, fr, name, extra=None):
    y0, x0, h, w = CROPS.get(name, DEFAULT)
    panels = [('target', _to8(fr['t'])), ('lanczos', _to8(fr['base'])), ('easu_pq', _to8(fr['easu_pq'])), ('easu_lin', _to8(fr['easu_lin']))]
    if extra:
        for lab, arr in extra.items():
            panels.append((lab, _to8(arr)))
    gap = 6
    sheet = np.full((h, w * len(panels) + gap * (len(panels) - 1)), 20, np.uint8)
    for i, (_, p) in enumerate(panels):
        sheet[:, i * (w + gap):i * (w + gap) + w] = p[y0:y0 + h, x0:x0 + w]
    Image.fromarray(sheet).save(path)
    return sheet.shape
