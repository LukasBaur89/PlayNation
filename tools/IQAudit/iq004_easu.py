"""Official AMD FidelityFX FSR1 EASU (ffx_fsr1.h v1.20210629, MIT) as a vectorized PyTorch implementation.
Two paths:
  - easu_gray(x): single-channel perceptual input (luma only; weights from luma, equivalent to grayscale RGB EASU)
  - easu_rgb(x): 3-channel RGB input (official luma = 0.5R+G+0.5B)
Input x: (H, W) or (3, H, W) float tensor normalized to ~[0, 1] (perceptual/gamma-like or linear-light as chosen by caller).
Output: same shape at (out_h, out_w); output clamped to [min4, max4] of the 4 nearest texels per channel (deringing).
"""
import torch

def _con(in_w, in_h, out_w, out_h):
    return (float(in_w) / out_w, float(in_h) / out_h,
            0.5 * in_w / out_w - 0.5, 0.5 * in_h / out_h - 0.5)

def easu_gray(x, out_w, out_h, chunk=96):
    """x: (H,W) float tensor on device. Returns (out_h,out_w)."""
    dev = x.device
    in_h, in_w = x.shape
    c0 = _con(in_w, in_h, out_w, out_h)
    # pad with replicate to allow flat clamped indexing for offsets -1..2
    P = torch.nn.functional.pad(x[None, None], (1, 2, 1, 2), mode='replicate')[0, 0]  # top,left +1; bottom,right +2
    def tap(dx, dy):
        return P[1 + dy:1 + dy + in_h, 1 + dx:1 + dx + in_w]
    # build padded-of-output-sized tap lookup per chunk via index arrays
    # Instead precompute fp_x, fp_y for all output pixels once (int) may be 4.2M ints = 17MB each, fine
    xs = torch.arange(out_w, device=dev, dtype=torch.float32)
    ys = torch.arange(out_h, device=dev, dtype=torch.float32)
    pp_x = xs * c0[0] + c0[2]
    pp_y = ys * c0[1] + c0[3]
    fpx = torch.floor(pp_x).long()  # (outW,)
    fpy = torch.floor(pp_y).long()  # (outH,)
    fx = (pp_x - fpx.float())[None, :]  # (1,outW)
    fy = (pp_y - fpy.float())[:, None]  # (outH,1)
    out = torch.empty((out_h, out_w), dtype=torch.float32, device=dev)
    Pflat = P.reshape(-1)
    PW = P.shape[1]
    def get(dx, dy, y0, y1):
        yy = (fpy[y0:y1] + dy + 1).clamp(0, P.shape[0] - 1)[:, None]
        xx = (fpx[None, :] + dx + 1).clamp(0, PW - 1)
        return Pflat[(yy * PW + xx)].reshape(y1 - y0, out_w)
    for y0 in range(0, out_h, chunk):
        y1 = min(out_h, y0 + chunk)
        py = fy[y0:y1]
        px = fx
        b = get(0, -1, y0, y1); c = get(1, -1, y0, y1)
        e = get(-1, 0, y0, y1); f = get(0, 0, y0, y1); g = get(1, 0, y0, y1); h = get(2, 0, y0, y1)
        i = get(-1, 1, y0, y1); j = get(0, 1, y0, y1); k = get(1, 1, y0, y1); l = get(2, 1, y0, y1)
        n = get(0, 2, y0, y1); o = get(1, 2, y0, y1)
        # official luma for gray RGB is 2*value; use scaled luma for weights, unscaled values as tap colours
        bL, cL, eL, fL, gL, hL, iL, jL, kL, lL, nL, oL = [v * 2.0 for v in (b, c, e, f, g, h, i, j, k, l, n, o)]
        # official FsrEasuSetF (luma values; for gray luma=L is proportional to value)
        dirx = torch.zeros_like(f); diry = torch.zeros_like(f); leng = torch.zeros_like(f)
        def eset(biS, biT, biU, biV, lA, lB, lC, lD, lE):
            nonlocal dirx, diry, leng
            if biS: w = (1 - px) * (1 - py)
            elif biT: w = px * (1 - py)
            elif biU: w = (1 - px) * py
            else: w = px * py
            dc = lD - lC; cb = lC - lB
            lenX = torch.maximum(dc.abs(), cb.abs())
            lenX = torch.where(lenX > 0, 1.0 / lenX.clamp_min(1e-30), torch.zeros_like(lenX))
            dirX = lD - lB
            dirx = dirx + dirX * w
            lenX = torch.clamp((dirX * lenX).abs(), 0, 1); lenX = lenX * lenX
            leng = leng + lenX * w
            ec = lE - lC; ca = lC - lA
            lenY = torch.maximum(ec.abs(), ca.abs())
            lenY = torch.where(lenY > 0, 1.0 / lenY.clamp_min(1e-30), torch.zeros_like(lenY))
            dirY = lE - lA
            diry = diry + dirY * w
            lenY = torch.clamp((dirY * lenY).abs(), 0, 1); lenY = lenY * lenY
            leng = leng + lenY * w
        eset(True, False, False, False, bL, eL, fL, gL, jL)
        eset(False, True, False, False, cL, fL, gL, hL, kL)
        eset(False, False, True, False, fL, iL, jL, kL, nL)
        eset(False, False, False, True, gL, jL, kL, lL, oL)
        dir2x = dirx * dirx; dir2y = diry * diry
        dirR = dir2x + dir2y
        zro = dirR < (1.0 / 32768.0)
        dirR = torch.rsqrt(dirR.clamp_min(1e-20))
        dirR = torch.where(zro, torch.ones_like(dirR), dirR)
        dirx = torch.where(zro, torch.ones_like(dirx), dirx)
        dirx = dirx * dirR; diry = diry * dirR
        leng = leng * 0.5; leng = leng * leng
        stretch = (dirx * dirx + diry * diry) / torch.maximum(dirx.abs(), diry.abs()).clamp_min(1e-20)
        len2x = 1.0 + (stretch - 1.0) * leng
        len2y = 1.0 - 0.5 * leng
        lob = 0.5 + ((0.25 - 0.04) - 0.5) * leng
        clp = 1.0 / lob
        min4 = torch.minimum(torch.minimum(f, k), torch.minimum(j, g))
        max4 = torch.maximum(torch.maximum(f, k), torch.maximum(j, g))
        aC = torch.zeros_like(f); aW = torch.zeros_like(f)
        def tapf(offx, offy, col):
            nonlocal aC, aW
            ox = offx - px; oy = offy - py
            vx = (ox * dirx + oy * diry) * len2x
            vy = (ox * (-diry) + oy * dirx) * len2y
            d2 = vx * vx + vy * vy
            d2 = torch.minimum(d2, clp)
            wB = (2.0 / 5.0) * d2 - 1.0
            wA = lob * d2 - 1.0
            wB = wB * wB; wA = wA * wA
            wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0)
            w = wB * wA
            aC = aC + col * w; aW = aW + w
        tapf(0.0, -1.0, b); tapf(1.0, -1.0, c)
        tapf(-1.0, 1.0, i); tapf(0.0, 1.0, j)
        tapf(0.0, 0.0, f); tapf(-1.0, 0.0, e)
        tapf(1.0, 1.0, k); tapf(2.0, 1.0, l)
        tapf(2.0, 0.0, h); tapf(1.0, 0.0, g)
        tapf(1.0, 2.0, o); tapf(0.0, 2.0, n)
        pix = torch.minimum(max4, torch.maximum(min4, aC / aW.clamp_min(1e-20)))
        out[y0:y1] = pix
    return out


def easu_rgb(x, out_w, out_h, chunk=64):
    """x: (3,H,W) float tensor. Official RGB EASU (luma = 0.5R+G+0.5B). Returns (3,out_h,out_w)."""
    dev = x.device
    in_h, in_w = x.shape[1:]
    c0 = _con(in_w, in_h, out_w, out_h)
    P = torch.nn.functional.pad(x[None], (1, 2, 1, 2), mode='replicate')[0]  # (3, H+3, W+3)
    xs = torch.arange(out_w, device=dev, dtype=torch.float32)
    ys = torch.arange(out_h, device=dev, dtype=torch.float32)
    pp_x = xs * c0[0] + c0[2]; pp_y = ys * c0[1] + c0[3]
    fpx = torch.floor(pp_x).long(); fpy = torch.floor(pp_y).long()
    fx = (pp_x - fpx.float())[None, :]; fy = (pp_y - fpy.float())[:, None]
    PH, PW = P.shape[1:]
    def get(dx, dy, y0, y1):
        yy = (fpy[y0:y1] + dy + 1).clamp(0, PH - 1)[:, None]
        xx = (fpx[None, :] + dx + 1).clamp(0, PW - 1)
        idx = (yy * PW + xx).reshape(-1)
        return P.reshape(3, -1)[:, idx].reshape(3, y1 - y0, out_w)
    out = torch.empty((3, out_h, out_w), dtype=torch.float32, device=dev)
    for y0 in range(0, out_h, chunk):
        y1 = min(out_h, y0 + chunk)
        py = fy[y0:y1]; px = fx
        taps = {}
        for nm, (dx, dy) in dict(b=(0, -1), c=(1, -1), e=(-1, 0), f=(0, 0), g=(1, 0), h=(2, 0),
                                 i=(-1, 1), j=(0, 1), k=(1, 1), l=(2, 1), n=(0, 2), o=(1, 2)).items():
            taps[nm] = get(dx, dy, y0, y1)
        # luma per tap
        L = {nm: 0.5 * v[0] + v[1] + 0.5 * v[2] for nm, v in taps.items()}
        bL, cL, eL, fL, gL, hL, iL, jL, kL, lL, nL, oL = [L[k] for k in 'bcefghijklno']
        dirx = torch.zeros_like(fL); diry = torch.zeros_like(fL); leng = torch.zeros_like(fL)
        def eset(biS, biT, biU, biV, lA, lB, lC, lD, lE):
            nonlocal dirx, diry, leng
            if biS: w = (1 - px) * (1 - py)
            elif biT: w = px * (1 - py)
            elif biU: w = (1 - px) * py
            else: w = px * py
            dc = lD - lC; cb = lC - lB
            lenX = torch.maximum(dc.abs(), cb.abs())
            lenX = torch.where(lenX > 0, 1.0 / lenX.clamp_min(1e-30), torch.zeros_like(lenX))
            dirX = lD - lB
            dirx = dirx + dirX * w
            lenX = torch.clamp((dirX * lenX).abs(), 0, 1); lenX = lenX * lenX
            leng = leng + lenX * w
            ec = lE - lC; ca = lC - lA
            lenY = torch.maximum(ec.abs(), ca.abs())
            lenY = torch.where(lenY > 0, 1.0 / lenY.clamp_min(1e-30), torch.zeros_like(lenY))
            dirY = lE - lA
            diry = diry + dirY * w
            lenY = torch.clamp((dirY * lenY).abs(), 0, 1); lenY = lenY * lenY
            leng = leng + lenY * w
        eset(True, False, False, False, bL, eL, fL, gL, jL)
        eset(False, True, False, False, cL, fL, gL, hL, kL)
        eset(False, False, True, False, fL, iL, jL, kL, nL)
        eset(False, False, False, True, gL, jL, kL, lL, oL)
        dirR = dirx * dirx + diry * diry
        zro = dirR < (1.0 / 32768.0)
        dirR = torch.rsqrt(dirR.clamp_min(1e-20))
        dirR = torch.where(zro, torch.ones_like(dirR), dirR)
        dirx = torch.where(zro, torch.ones_like(dirx), dirx)
        dirx = dirx * dirR; diry = diry * dirR
        leng = leng * 0.5; leng = leng * leng
        stretch = (dirx * dirx + diry * diry) / torch.maximum(dirx.abs(), diry.abs()).clamp_min(1e-20)
        len2x = 1.0 + (stretch - 1.0) * leng
        len2y = 1.0 - 0.5 * leng
        lob = 0.5 + ((0.25 - 0.04) - 0.5) * leng
        clp = 1.0 / lob
        fk = torch.stack([taps['f'], taps['k'], taps['j'], taps['g']], 0)
        min4 = fk.min(dim=0).values; max4 = fk.max(dim=0).values
        aC = torch.zeros_like(taps['f']); aW = torch.zeros_like(fL)
        def tapf(offx, offy, col):
            nonlocal aC, aW
            ox = offx - px; oy = offy - py
            vx = (ox * dirx + oy * diry) * len2x
            vy = (ox * (-diry) + oy * dirx) * len2y
            d2 = torch.minimum(vx * vx + vy * vy, clp)
            wB = (2.0 / 5.0) * d2 - 1.0
            wA = lob * d2 - 1.0
            wB = wB * wB; wA = wA * wA
            wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0)
            w = wB * wA
            aC = aC + col * w[None]; aW = aW + w
        tapf(0.0, -1.0, taps['b']); tapf(1.0, -1.0, taps['c'])
        tapf(-1.0, 1.0, taps['i']); tapf(0.0, 1.0, taps['j'])
        tapf(0.0, 0.0, taps['f']); tapf(-1.0, 0.0, taps['e'])
        tapf(1.0, 1.0, taps['k']); tapf(2.0, 1.0, taps['l'])
        tapf(2.0, 0.0, taps['h']); tapf(1.0, 0.0, taps['g'])
        tapf(1.0, 2.0, taps['o']); tapf(0.0, 2.0, taps['n'])
        pix = torch.minimum(max4, torch.maximum(min4, aC / aW.clamp_min(1e-20)[None]))
        out[:, y0:y1] = pix
    return out
