#!/usr/bin/env python3
"""Color normalization helpers for IQ-AUDIT-007 pair evaluation (pure numpy, offline).

Rules:
  - Never silently assume a transfer curve, matrix, range or primaries; everything comes from
    media metadata (ffprobe) and is reported in the returned normalization_report.
  - HDR (PQ) is converted to linear light in BT.2020 with 1.0 = 10000 nits (BT.2100 units).
  - SDR is converted to linear light with 1.0 = SDR white; if paired with HDR, SDR white is mapped
    to `sdr_white_nits` (default 203 nits) and flagged as an explicit assumption.
  - Primaries BT.709 <-> BT.2020 conversion is done in linear light (D65).
  - Missing/unknown metadata is an error, never a guess. SDR vs HDR mismatches are flagged.
"""
import numpy as np

M1 = 2610.0 / 16384.0
M2 = 2523.0 / 4096.0 * 128.0
C1 = 3424.0 / 4096.0
C2 = 2413.0 / 4096.0 * 32.0
C3 = 2392.0 / 4096.0 * 32.0

# BT.709 -> BT.2020 linear RGB (D65); rows: output RGB = M @ input RGB
M_709_TO_2020 = np.array([
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
], dtype=np.float64)

PQ = {'smpte2084', 'smpte-st-2084', 'st2084', 'pq', 'st2084pq'}
SDR_709 = {'bt709', 'bt1886', 'gamma2.4', '1'}
SRGB = {'iec61966-2-1', 'srgb', 'iec61966_2_1'}
HLG = {'arib-std-b67', 'hlg'}


def norm(x):
    x = str(x or '').strip().lower()
    return x


def transfer_class(transfer):
    t = norm(transfer)
    if t in PQ:
        return 'pq'
    if t in SRGB:
        return 'srgb'
    if t in SDR_709:
        return 'gamma24'
    if t in HLG:
        return 'hlg'
    return 'unknown'


def meta_from_probe(probe_json):
    v = probe_json.get('video', probe_json)
    return {'transfer': v.get('color_transfer'), 'primaries': v.get('color_primaries'), 'matrix': v.get('color_space'),
            'range': v.get('color_range'), 'bit_depth': v.get('bit_depth'), 'pix_fmt': v.get('pix_fmt'),
            'width': v.get('width'), 'height': v.get('height'), 'fps': v.get('fps')}


def check_meta(meta):
    errs = []
    tc = transfer_class(meta.get('transfer'))
    if tc == 'unknown': errs.append('unknown transfer: %r' % meta.get('transfer'))
    if tc == 'hlg': errs.append('HLG not supported by this framework')
    pr = norm(meta.get('primaries'))
    if pr not in ('bt2020', 'bt.2020', 'bt709', 'bt.709'):
        errs.append('unsupported/unknown primaries: %r' % meta.get('primaries'))
    return errs


def to_linear(code, transfer):
    """code: normalized RGB code values [0,1] in the stream's transfer curve -> linear light.
    PQ: 1.0 = 10000 nits (BT.2100). SDR: 1.0 = SDR white (0..1 relative linear)."""
    x = np.clip(np.asarray(code, dtype=np.float64), 0.0, 1.0)
    tc = transfer_class(transfer)
    if tc == 'pq':
        p = np.power(x, 1.0 / M2)
        return np.power(np.maximum(p - C1, 0.0) / np.maximum(C2 - C3 * p, 1e-12), 1.0 / M1)
    if tc == 'srgb':
        return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
    if tc == 'gamma24':
        return np.power(x, 2.4)
    raise ValueError('unsupported transfer for to_linear: %r' % transfer)


def from_linear(lin, transfer):
    """inverse of to_linear."""
    y = np.maximum(np.asarray(lin, dtype=np.float64), 0.0)
    tc = transfer_class(transfer)
    if tc == 'pq':
        L = np.clip(y, 0.0, 1.0)
        p = np.power(L, M1)
        return np.power((C1 + C2 * p) / (1.0 + C3 * p), M2)
    if tc == 'srgb':
        y = np.clip(y, 0.0, 1.0)
        return np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(y, 1.0 / 2.4) - 0.055)
    if tc == 'gamma24':
        return np.power(np.clip(y, 0.0, 1.0), 1.0 / 2.4)
    raise ValueError('unsupported transfer for from_linear: %r' % transfer)


def primaries_to_bt2020(lin, primaries):
    p = norm(primaries)
    if p in ('bt709', 'bt.709'):
        return np.tensordot(lin, M_709_TO_2020.T, axes=([-1], [0]))
    if p in ('bt2020', 'bt.2020'):
        return lin
    raise ValueError('unsupported primaries: %r' % primaries)


def normalize_pair(ref_code, cap_code, ref_meta, cap_meta, sdr_white_nits=203.0, hdr_peak_nits=10000.0):
    """Convert two RGB code arrays (each (...,3) or (H,W,3) in [0,1]) to a common linear working space:
      common space = BT.2020 linear in HDR 10000-nit units if either side is PQ; otherwise BT.2020 linear SDR (white=1).
      SDR side paired with HDR is scaled by sdr_white_nits/hdr_peak_nits and flagged.
    Returns (ref_lin, cap_lin, report)."""
    rep = {'ref_meta': ref_meta, 'cap_meta': cap_meta, 'warnings': [], 'assumptions': []}
    for lab, m in (('ref', ref_meta), ('cap', cap_meta)):
        errs = check_meta(m)
        if errs:
            rep['warnings'] += ['%s: %s' % (lab, e) for e in errs]
            raise ValueError('%s metadata unsupported/incomplete: %s' % (lab, errs))
    rt = transfer_class(ref_meta.get('transfer')); ct = transfer_class(cap_meta.get('transfer'))
    hdr_any = (rt == 'pq') or (ct == 'pq')
    hdr_both = (rt == 'pq') and (ct == 'pq')
    ref_lin = primaries_to_bt2020(to_linear(ref_code, ref_meta.get('transfer')), ref_meta.get('primaries'))
    cap_lin = primaries_to_bt2020(to_linear(cap_code, cap_meta.get('transfer')), cap_meta.get('primaries'))
    if hdr_any:
        unit = 'BT.2020 linear, HDR 10000-nit units (1.0 = 10000 nits)'
        if not hdr_both:
            s = sdr_white_nits / hdr_peak_nits
            if rt == 'pq': cap_lin = cap_lin * s
            if ct == 'pq': ref_lin = ref_lin * s
            rep['warnings'].append('mixed HDR/SDR pair: SDR side mapped with SDR white = %.1f nits to HDR scale' % sdr_white_nits)
            rep['assumptions'].append('SDR white = %.1f nits (explicit default; adjust only with calibration)' % sdr_white_nits)
    else:
        unit = 'BT.2020 linear, SDR relative units (SDR white = 1.0)'
        if rt != ct:
            rep['warnings'].append('both SDR but different transfer curves (%s vs %s); converted to linear' % (ref_meta.get('transfer'), cap_meta.get('transfer')))
    rep['working_space'] = unit
    rep['mixed_hdr_sdr'] = bool(hdr_any and not hdr_both)
    rep['color_domain_match'] = bool(norm(ref_meta.get('transfer')) == norm(cap_meta.get('transfer')) and norm(ref_meta.get('primaries')) == norm(cap_meta.get('primaries')))
    rep['sdr_white_nits'] = sdr_white_nits if hdr_any else None
    rep['hdr_verified_both'] = bool(rt == 'pq' and ct == 'pq' and (ref_meta.get('bit_depth') or 0) >= 10 and (cap_meta.get('bit_depth') or 0) >= 10
                                    and norm(ref_meta.get('primaries')) in ('bt2020', 'bt.2020') and norm(cap_meta.get('primaries')) in ('bt2020', 'bt.2020'))
    return ref_lin, cap_lin, rep


def luma_from_linear(rgb_lin):
    w = np.array([0.2627, 0.6780, 0.0593], dtype=np.float64)  # Rec.2020 luma
    return np.tensordot(rgb_lin, w, axes=([-1], [0]))


if __name__ == '__main__':
    # quick self-check roundtrips
    x = np.array([0.0, 0.01, 0.1, 0.5, 0.75, 1.0])
    for tr in ('smpte2084', 'bt709', 'iec61966-2-1'):
        lin = to_linear(x, tr); back = from_linear(lin, tr)
        print(tr, 'roundtrip max abs', float(np.abs(back - x).max()))
