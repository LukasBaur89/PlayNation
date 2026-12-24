import sys
sys.path.insert(0, '/mnt/e/pxplay/work')
import numpy as np
from PIL import Image, ImageDraw
import chroma_eval as ce

OUT = ce.ROOT / 'crops'

def u8(rgb):
    return (np.clip(rgb / 1023.0, 0.0, 1.0) ** 0.75 * 255.0 + 0.5).astype(np.uint8)

def diffmap(rec, truth, gain=6.0):
    d = np.abs(rec - truth).mean(axis=2) * gain
    return np.clip(d, 0, 255).astype(np.uint8)

REGIONS = {
    'hud_chart': [
        ('bigtext', 55, 35, 880, 140, 2),
        ('vlines', 80, 345, 520, 265, 2),
        ('smalltext', 90, 895, 860, 120, 2),
    ],
    'ugc_concert': [
        ('sign', 320, 420, 760, 300, 2),
        ('phone', 0, 560, 420, 420, 2),
    ],
    'flowers': [('center', 620, 360, 760, 400, 2)],
    'meridian': [('truck', 760, 380, 760, 400, 2)],
    'sparks': [('center', 580, 340, 760, 400, 2)],
    'dvb_harbor': [('boats', 500, 480, 900, 400, 2)],
}

for name, regs in REGIONS.items():
    d = ce.ROOT / name
    if not (d / 'meta.json').exists(): continue
    ty = np.load(d / 'truth_y.npy')[0]; tcb = np.load(d / 'truth_cb.npy')[0]; tcr = np.load(d / 'truth_cr.npy')[0]
    Yd, Cbd, Crd = ce.read_yuv420(d / 'dec_left.yuv', 3)[0]
    rgb_truth = ce.yuv_to_rgb_codes(ty, tcb, tcr)
    rec_cur = ce.reconstruct('bilateral_current', Yd, Cbd, Crd)
    rec_bil = ce.reconstruct('bilinear_left', Yd, Cbd, Crd)
    rec_lan = ce.reconstruct('lanczos3_left', Yd, Cbd, Crd)
    rgb_cur = ce.yuv_to_rgb_codes(Yd, *rec_cur)
    rgb_bil = ce.yuv_to_rgb_codes(Yd, *rec_bil)
    rgb_lan = ce.yuv_to_rgb_codes(Yd, *rec_lan)
    panels = [('TRUTH 444', rgb_truth), ('CURRENT 6572', rgb_cur), ('bilinear left', rgb_bil), ('lanczos3 left', rgb_lan)]
    for (rname, x, y, w, h, z) in regs:
        imgs = []
        for lab, rgb in panels:
            crop = rgb[y:y + h, x:x + w]
            im = Image.fromarray(u8(crop)).resize((w * z, h * z), Image.NEAREST)
            imgs.append((lab, im))
        # amplified abs diff panels (vs truth), single-channel
        for lab, rgb in [('|CURRENT-TRUTH| x6', rgb_cur), ('|LANCZOS3-TRUTH| x6', rgb_lan)]:
            dm = diffmap(rgb[y:y + h, x:x + w], rgb_truth[y:y + h, x:x + w], 6.0)
            im = Image.fromarray(dm, 'L').resize((w * z, h * z), Image.NEAREST)
            imgs.append((lab, im.convert('RGB')))
        gap = 6
        Wtot = len(imgs) * w * z + (len(imgs) - 1) * gap
        sheet = Image.new('RGB', (Wtot, h * z + 22), (20, 20, 20))
        dr = ImageDraw.Draw(sheet)
        for i, (lab, im) in enumerate(imgs):
            sheet.paste(im, (i * (w * z + gap), 22)); dr.text((i * (w * z + gap) + 4, 4), lab, fill=(255, 255, 255))
        path = OUT / ('%s_%s_x%d.png' % (name, rname, z))
        sheet.save(path)
        # numeric region stats
        m_cur = np.abs(rgb_cur[y:y + h, x:x + w] - rgb_truth[y:y + h, x:x + w]).mean()
        m_bil = np.abs(rgb_bil[y:y + h, x:x + w] - rgb_truth[y:y + h, x:x + w]).mean()
        m_lan = np.abs(rgb_lan[y:y + h, x:x + w] - rgb_truth[y:y + h, x:x + w]).mean()
        print('%s %s: RGB MAE vs truth cur %.3f bil_left %.3f lan_left %.3f -> %s' % (name, rname, m_cur, m_bil, m_lan, path), flush=True)
print('VISUAL_EXTRA_DONE', flush=True)
