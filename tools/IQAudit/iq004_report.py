import json, sys
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/f/a64data/iq003/iq004')
OUT = ROOT / 'out'; OUT.mkdir(exist_ok=True)
LIVE_DIR = Path('/mnt/f/a64data/iq004_live')

NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
TRAIN = ['Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework']
VAL = ['Daylight1']; TEST = ['Flowers', 'Porsche']

off = json.loads((ROOT / 'offline_all.json').read_text())
col = json.loads((ROOT / 'color_all.json').read_text())
live = json.loads((LIVE_DIR / 'live_compare.json').read_text())
cap = json.loads((LIVE_DIR / 'capture.json').read_text())

# ---------------- easu_metrics.json ----------------
def mean_over(method, key, names):
    return float(np.mean([off[n]['methods'][method][key] for n in names]))

MET_KEYS = ['psnr_db', 'mae_codes', 'hf_err_rms_codes', 'hf_tgt_rms_codes', 'hf_err_rel_target', 'hf_err_ratio_vs_lanczos', 'hf_err_reduction_pct',
            'psnr_gain_vs_lanczos_db', 'grad_ratio_vs_target', 'edge_sharpness_ratio', 'halo_mean', 'halo_p95', 'halo_p99', 'flicker_ratio_vs_lanczos']

def aggr_method(method, names):
    d = {}
    for k in MET_KEYS:
        if k in off[names[0]]['methods'][method]:
            d[k] = float(np.mean([off[n]['methods'][method][k] for n in names]))
    # add raw flicker error
    d['flicker_err_vs_tgt_codes'] = float(np.mean([off[n]['flicker'][method]['flicker_err_vs_tgt_codes'] for n in names]))
    return d

per_clip = {}
for n in NAMES:
    per_clip[n] = {'split': off[n]['split'], 'frames': off[n]['frames'], 'methods': {m: {k: v for k, v in off[n]['methods'][m].items()} for m in ('lanczos', 'easu_pq', 'easu_lin')},
                   'flicker': off[n]['flicker']}

easu = {
    'audit': 'IQ-AUDIT-004',
    'title': 'FSR1 EASU (official ffx_fsr1.h, no RCAS) offline spatial bake-off vs Lanczos-3 and target 2732x1537',
    'implementation': {
        'reference': 'AMD FidelityFX FSR 1 v1.20210629 ffx_fsr1.h FsrEasuF (MIT), ported to PyTorch in tools/IQAudit/iq004_easu.py; no RCAS; no sharpening, no extra passes',
        'constants': 'FsrEasuCon(inputViewport=1920x1080, inputSize=1920x1080, output=2732x1537)',
        'domains': {
            'easu_pq': 'EASU on PQ-coded luma values (ST2084 signal normalized, code-domain)',
            'easu_lin': 'PQ EOTF -> EASU on linear light (1000-nit units, 1.0=1000 nits) -> PQ OETF',
        },
        'baseline': 'Lanczos-3 separable resample 1920x1080 -> 2732x1537 (same baseline as IQ-AUDIT-003)',
        'data': '9 LIVE-HDR clips x 12 frames (same degradation pairs as IQ-AUDIT-003): dec = 4K->1080p Lanczos -> x265 Main10 ~12.9 Mbit/s -> decode; target = 4K->2732x1537 Lanczos',
        'target': '2732x1537 luma from 4K reference (display-resolution reference)',
    },
    'aggregate': {
        'all': {m: aggr_method(m, NAMES) for m in ('lanczos', 'easu_pq', 'easu_lin')},
        'train': {m: aggr_method(m, TRAIN) for m in ('lanczos', 'easu_pq', 'easu_lin')},
        'val': {m: aggr_method(m, VAL) for m in ('lanczos', 'easu_pq', 'easu_lin')},
        'test': {m: aggr_method(m, TEST) for m in ('lanczos', 'easu_pq', 'easu_lin')},
    },
    'per_clip': per_clip,
    'test_gates': {
        'psnr_gain_vs_lanczos_test_mean_db_easu_pq': mean_over('easu_pq', 'psnr_gain_vs_lanczos_db', TEST),
        'psnr_gain_vs_lanczos_test_per_clip_db_easu_pq': {n: off[n]['methods']['easu_pq']['psnr_gain_vs_lanczos_db'] for n in TEST},
        'psnr_gain_vs_lanczos_test_mean_db_easu_lin': mean_over('easu_lin', 'psnr_gain_vs_lanczos_db', TEST),
        'psnr_gain_vs_lanczos_test_per_clip_db_easu_lin': {n: off[n]['methods']['easu_lin']['psnr_gain_vs_lanczos_db'] for n in TEST},
        'hf_err_ratio_vs_lanczos_test_mean_easu_pq': mean_over('easu_pq', 'hf_err_ratio_vs_lanczos', TEST),
        'hf_err_ratio_vs_lanczos_test_mean_easu_lin': mean_over('easu_lin', 'hf_err_ratio_vs_lanczos', TEST),
        'hf_err_reduction_pct_test_mean_easu_pq': mean_over('easu_pq', 'hf_err_reduction_pct', TEST),
        'hf_err_reduction_pct_test_mean_easu_lin': mean_over('easu_lin', 'hf_err_reduction_pct', TEST),
        'halo_p95_test_mean_easu_pq': mean_over('easu_pq', 'halo_p95', TEST),
        'halo_p95_test_mean_lanczos': mean_over('lanczos', 'halo_p95', TEST),
        'grad_ratio_test_mean_lanczos': mean_over('lanczos', 'grad_ratio_vs_target', TEST),
        'grad_ratio_test_mean_easu_pq': mean_over('easu_pq', 'grad_ratio_vs_target', TEST),
        'grad_ratio_test_mean_easu_lin': mean_over('easu_lin', 'grad_ratio_vs_target', TEST),
        'edge_sharpness_test_mean_lanczos': mean_over('lanczos', 'edge_sharpness_ratio', TEST),
        'edge_sharpness_test_mean_easu_pq': mean_over('easu_pq', 'edge_sharpness_ratio', TEST),
        'edge_sharpness_test_mean_easu_lin': mean_over('easu_lin', 'edge_sharpness_ratio', TEST),
        'flicker_ratio_test_mean_easu_pq': mean_over('easu_pq', 'flicker_ratio_vs_lanczos', TEST),
        'flicker_ratio_test_mean_easu_lin': mean_over('easu_lin', 'flicker_ratio_vs_lanczos', TEST),
    },
}
(OUT / 'easu_metrics.json').write_text(json.dumps(easu, indent=1))

# ---------------- hdr_comparison.json ----------------
def col_aggr(m, names):
    keys = col[names[0]]['methods'][m].keys()
    out = {}
    for k in keys:
        v0 = col[names[0]]['methods'][m][k]
        if isinstance(v0, list):
            out[k] = [float(np.mean([col[n]['methods'][m][k][i] for n in names])) for i in range(len(v0))]
        elif v0 is None:
            out[k] = None
        else:
            out[k] = float(np.mean([col[n]['methods'][m][k] for n in names]))
    return out

hdr = {
    'audit': 'IQ-AUDIT-004',
    'title': 'HDR / Chroma comparison of EASU domains (PQ-coded vs linear-light) vs Lanczos and 4K reference (colour pairs Flowers, Porsche)',
    'setup': {
        'colour_pairs': '2 test clips (Flowers crf 17.0 -> 14.83 Mbit/s, Porsche crf 10.88) 12-frame yuv420p10le x265 Main10 encode/decode with real chroma; evaluated frames 0,3,6,9',
        'target': '4K reference -> 2732x1537 RGB48 PQ BT.2020 full-range (ffmpeg scale lanczos, in_color_matrix bt2020/limited -> full)',
        'input_to_upscaler': 'decoded 1080p 10-bit 4:2:0 -> BT.2020 NCL YUV->RGB in PQ domain (bilinear chroma), RGB PQ normalized',
        'domains': {'easu_pq': 'EASU RGB on PQ-coded RGB', 'easu_lin': 'RGB PQ -> linear (1000-nit units) -> EASU RGB -> PQ OETF', 'lanczos': 'Lanczos-3 RGB PQ -> 2732x1537'},
        'metrics': 'luma Y=0.2627R+0.678G+0.0593B in PQ domain; chroma Cb=(B-Y)/1.8814, Cr=(R-Y)/1.4746 in PQ domain; highlights mask linear luminance > 203 nits (and >400 nits where present); linear luma ratio and clipping',
    },
    'clips': {n: {'encode': col[n]['encode'], 'frames': col[n]['frames'], 'methods': col[n]['methods']} for n in TEST},
    'aggregate_test': {m: col_aggr(m, TEST) for m in ('lanczos', 'easu_pq', 'easu_lin')},
    'tests_gates': {
        'luma_psnr_gain_vs_lanczos_mean_db_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['psnr_luma_gain_vs_lanczos_db'] for n in TEST])),
        'luma_psnr_gain_vs_lanczos_mean_db_easu_lin': float(np.mean([col[n]['methods']['easu_lin']['psnr_luma_gain_vs_lanczos_db'] for n in TEST])),
        'chroma_cb_rms_ratio_vs_lanczos_mean_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['cb_rms_ratio_vs_lanczos'] for n in TEST])),
        'chroma_cr_rms_ratio_vs_lanczos_mean_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['cr_rms_ratio_vs_lanczos'] for n in TEST])),
        'chroma_cb_rms_ratio_vs_lanczos_mean_easu_lin': float(np.mean([col[n]['methods']['easu_lin']['cb_rms_ratio_vs_lanczos'] for n in TEST])),
        'chroma_cr_rms_ratio_vs_lanczos_mean_easu_lin': float(np.mean([col[n]['methods']['easu_lin']['cr_rms_ratio_vs_lanczos'] for n in TEST])),
        'chroma_bias_cb_cr_codes_abs_max_easu_pq': [float(np.mean([abs(col[n]['methods']['easu_pq']['cb_bias_codes']) for n in TEST])), float(np.mean([abs(col[n]['methods']['easu_pq']['cr_bias_codes']) for n in TEST]))],
        'chroma_mag_ratio_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['chroma_mag_ratio'] for n in TEST])),
        'highlight_psnr_gt_203nits_lanczos': float(np.mean([col[n]['methods']['lanczos']['hl_psnr_luma_db_gt_203'] for n in TEST])),
        'highlight_psnr_gt_203nits_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['hl_psnr_luma_db_gt_203'] for n in TEST])),
        'highlight_psnr_gt_203nits_easu_lin': float(np.mean([col[n]['methods']['easu_lin']['hl_psnr_luma_db_gt_203'] for n in TEST])),
        'linear_luma_ratio_easu_pq': float(np.mean([col[n]['methods']['easu_pq']['linear_luma_ratio'] for n in TEST])),
        'linear_luma_ratio_easu_lin': float(np.mean([col[n]['methods']['easu_lin']['linear_luma_ratio'] for n in TEST])),
        'pq_clip_fraction_out_pq_domain': float(np.mean([col[n]['methods']['easu_pq']['frac_pq_clip_out'] for n in TEST])),
        'pq_clip_fraction_out_lin_domain': float(np.mean([col[n]['methods']['easu_lin']['frac_pq_clip_out'] for n in TEST])),
    },
    'verdict': 'Chroma/HDR: no visible colour falsification (chroma RMS within +-1% of Lanczos, bias |mean| < 0.2 code, chroma magnitude ratio ~1.000, linear luma ratio ~1.02 same as Lanczos, no PQ clipping); but no chroma/HDR benefit either; luma PSNR loses -0.74 dB (PQ) / -1.64 dB (linear) on test mean, highlights >203 nits similarly worse.',
}
hdr['tests_gates']['verdict_hdr_chroma_neutral_no_benefit'] = 'PASS (no falsification) / FAIL (no improvement)'
(OUT / 'hdr_comparison.json').write_text(json.dumps(hdr, indent=1))

# ---------------- metalfx_comparison.json ----------------
mf = {
    'audit': 'IQ-AUDIT-004',
    'title': 'Comparison against actual 6573 MetalFX Spatial output (availability, live frozen-frame A/B, limitations)',
    'requirement': 'Compare against the actual 6573 MetalFX output, not only Lanczos. If offline dataset lacks that output, a comparison dataset from an already available 6573 capture is needed; no shipping build.',
    'availability': {
        'offline_9_clips': 'NO stored full-resolution MetalFX outputs for the IQ-AUDIT-003 9 clips. The A64.23 materialized dataset contains only a 540x960 downscaled guide (bilinear downscale of M1 MetalFX output) for other 60-frame windows (Bonfire, Daylight1, Furniture, ...), not the same windows/frames and not full-resolution; therefore it cannot provide reference PSNR vs 2732x1537 target.',
        'mitigation': 'Used existing installed 6573 on iPad with its pre-existing diagnostic freeze+shotflag capture and the already compiled optional EASU path (pref px.easu, default off) to dump the SAME frozen frame after MetalFX Spatial (px.easu=0) and after EASU (px.easu=1): final16.raw (RGBA16F linear light, 2732x1537, 1000-nit units) and P010 shotY/C (display-referred output). No build, no install, no code change.',
        'caveat': 'This live A/B frame is current PS5 stream content (no 4K reference target), so it yields relative MetalFX-vs-EASU quality metrics (sharpness/HF/colour/chroma) but not PSNR against a reference. Reference-PSNR gates are evaluated offline against the 2732x1537 target on the 2 held-out clips using Lanczos as spatial reference; EASU is also far behind MetalFX in HF/gradient on the live frame.',
        'baseline_restored': {'prefs_after': cap.get('prefs_after'), 'perf_after_restore': 'hdrLin=1 linActive=1 rcasMode=0 scalerMode=1 rP50=8.49ms uniqProc=29.98 edrCur=3.90 thermal=0; params.txt removed, diagnostics removed'},
        'capture_uses_linear_path': 'On 6573 linear path (hdrLinear=1), px.easu reads the linear RGBA16F frame and writes saturated linear RGBA16F into _texRcas before neutral P010 store; therefore the live EASU test is the linear-light EASU domain, not PQ-coded.',
    },
    'live_ab': {
        'identical_outputs': live['identical'],
        'final16_info': live['files'],
        'linear_diff': live['linear_diff'],
        'pq_diff_codes': live['pq_diff_codes'],
        'band_energy_pq_luma': live['band_energy_pq_luma'],
        'gradient': live['gradient'],
        'alignment_best_shift': live['alignment_best_shift_easu_to_metalfx'],
        'p010_diff_codes': live['p010_diff_codes'],
        'chroma_stats': live['chroma_stats'],
        'color_pq_means_codes': live['color_pq_means_codes'],
        'saturation_mean': live['saturation_mean'],
        'interpretation': 'Same frozen frame: EASU (linear) is visibly softer than 6573 MetalFX Spatial: mean gradient 11.93 vs 15.58 PQ codes (ratio 0.765), top-5% edge gradient ratio 0.819, HF energy above 0.5 cyc/1080p-px 0.000568 vs 0.001521 (-63%); no pixel shift (best shift 0,0); chroma nearly unchanged (Cb/Cr RMS diff 0.65/0.51 code, bias <0.1 code, saturation 0.2092 vs 0.2111); PQ diff RMS 7.97 codes (PSNR 42.16 dB) to MetalFX output.',
        'crops': ['live_metalfx_vs_easu_crop.png (1:1 MetalFX | EASU)', 'live_metalfx_vs_easu_full.jpg (full frame MetalFX | EASU)'],
    },
    'verdict': 'MetalFX comparison: EASU is clearly inferior to the actual 6573 MetalFX Spatial output on the same frozen frame (visibly softer, 37% lower gradient energy, 63% lower HF energy above 0.5 cyc); reference-PSNR vs 6573 cannot be computed for the live frame, but offline EASU also loses -0.87 dB test mean vs Lanczos, while MetalFX is sharper than Lanczos (known 6573 baseline). No evidence of any EASU gain.',
}
(OUT / 'metalfx_comparison.json').write_text(json.dumps(mf, indent=1))

# ---------------- nis_metrics.json ----------------
nis = {
    'audit': 'IQ-AUDIT-004',
    'algorithm': 'NVIDIA Image Scaling (directional spatial scaling with adaptive sharpening)',
    'status': 'NOT_INVESTIGATED_CONDITIONAL',
    'reason': 'ChatGPT IQ-AUDIT-004: NIS is to be fully examined only if EASU or the first comparison shows a relevant quality gain. EASU lost clearly against Lanczos and MetalFX in every domain (test PSNR -0.87 dB PQ / -2.48 dB linear vs Lanczos; HF error +21%/+48%; live A/B 37% lower gradient energy than MetalFX), so the condition is not met.',
    'measurements': None,
    'note': 'Existing NIS path (px.nis) remains default off in 6573, untouched; no NIS run, no build, 6573 baseline unchanged.',
}
(OUT / 'nis_metrics.json').write_text(json.dumps(nis, indent=1))

# ---------------- go_no_go.json ----------------
tg = easu['test_gates']; hg = hdr['tests_gates']
go = {
    'audit': 'IQ-AUDIT-004',
    'date': '2026-12-24',
    'baseline_app': '6573 unchanged and active after capture (prefs verified: chromaPhaseFix=1, freeze=0, a61Minimal=1, scalerMode=1, hdrLinear=1, easu=0; perf hdrLin=1/linActive=1/rP50 8.49 ms/uniq 29.98/s/thermal 0). No build, no install.',
    'gates': {
        'test_psnr_vs_6573_min_plus_0.15_db_both_test_clips': {
            'requirement': '>= +0.15 dB on BOTH test clips (Flowers, Porsche) against reference target, compared to 6573 MetalFX reference; average cannot hide a losing clip',
            'easu_pq_result': {'Flowers': -0.600, 'Porsche': -1.146, 'mean': tg['psnr_gain_vs_lanczos_test_mean_db_easu_pq'], 'baseline': 'Lanczos-3 spatial reference (offline; full-res 6573 MetalFX frames for the 9 clips not stored offline)'},
            'easu_lin_result': {'Flowers': -1.605, 'Porsche': -3.364, 'mean': tg['psnr_gain_vs_lanczos_test_mean_db_easu_lin']},
            'live_vs_metalfx': 'EASU linear is visibly softer than actual 6573 MetalFX on same frozen frame (gradient ratio 0.765, HF energy ratio 0.373) -> directionally far below 6573, not above +0.15 dB',
            'status': 'FAIL',
        },
        'hf_error_min_5pct_lower': {
            'requirement': 'HF error at least 5% lower',
            'easu_pq': {'test_mean_hf_err_ratio_vs_lanczos': tg['hf_err_ratio_vs_lanczos_test_mean_easu_pq'], 'reduction_pct': tg['hf_err_reduction_pct_test_mean_easu_pq']},
            'easu_lin': {'test_mean_hf_err_ratio_vs_lanczos': tg['hf_err_ratio_vs_lanczos_test_mean_easu_lin'], 'reduction_pct': tg['hf_err_reduction_pct_test_mean_easu_lin']},
            'live': 'EASU HF energy above 0.5 cyc is 63% lower than MetalFX (opposite direction)',
            'status': 'FAIL',
        },
        'gradient_fidelity_closer_to_4k_reference': {
            'requirement': 'gradient fidelity closer to 4K reference than 6573/Lanczos',
            'lanczos_test_mean_grad_ratio': tg['grad_ratio_test_mean_lanczos'],
            'easu_pq_test_mean_grad_ratio': tg['grad_ratio_test_mean_easu_pq'],
            'easu_lin_test_mean_grad_ratio': tg['grad_ratio_test_mean_easu_lin'],
            'edge_sharpness_ratio_test_mean': {'lanczos': tg['edge_sharpness_test_mean_lanczos'], 'easu_pq': tg['edge_sharpness_test_mean_easu_pq'], 'easu_lin': tg['edge_sharpness_test_mean_easu_lin']},
            'live_gradient_ratio_easu_vs_metalfx': live['gradient']['ratio_easu_over_metalfx'],
            'status': 'FAIL',
        },
        'halo_no_relevant_worsening': {
            'requirement': 'no relevant halo worsening',
            'halo_p95_test_mean': {'lanczos': tg['halo_p95_test_mean_lanczos'], 'easu_pq': tg['halo_p95_test_mean_easu_pq']},
            'halo_mean_test_mean': {'lanczos': easu['aggregate']['test']['lanczos']['halo_mean'], 'easu_pq': easu['aggregate']['test']['easu_pq']['halo_mean'], 'easu_lin': easu['aggregate']['test']['easu_lin']['halo_mean']},
            'status': 'PASS (no relevant worsening; halo p95 zero on test clips, mean lower due to softer output)',
        },
        'chroma_hdr_no_visible_falsification': {
            'chroma_rms_ratio_vs_lanczos': {'cb_pq': hg['chroma_cb_rms_ratio_vs_lanczos_mean_easu_pq'], 'cr_pq': hg['chroma_cr_rms_ratio_vs_lanczos_mean_easu_pq'], 'cb_lin': hg['chroma_cb_rms_ratio_vs_lanczos_mean_easu_lin'], 'cr_lin': hg['chroma_cr_rms_ratio_vs_lanczos_mean_easu_lin']},
            'chroma_bias_abs_codes': hg['chroma_bias_cb_cr_codes_abs_max_easu_pq'],
            'chroma_mag_ratio': hg['chroma_mag_ratio_easu_pq'],
            'linear_luma_ratio': {'easu_pq': hg['linear_luma_ratio_easu_pq'], 'easu_lin': hg['linear_luma_ratio_easu_lin']},
            'highlight_psnr_gt_203nits': {'lanczos': hg['highlight_psnr_gt_203nits_lanczos'], 'easu_pq': hg['highlight_psnr_gt_203nits_easu_pq'], 'easu_lin': hg['highlight_psnr_gt_203nits_easu_lin']},
            'pq_clip_fraction': {'easu_pq': hg['pq_clip_fraction_out_pq_domain'], 'easu_lin': hg['pq_clip_fraction_out_lin_domain']},
            'status': 'PASS (no visible chroma/HDR falsification; chroma neutral, no clipping, but highlights PSNR slightly worse -> no HDR gain)',
        },
        'vegetation_water_text_no_new_artifacts': {
            'result': 'No new ringing/overshoot artifacts (softer output, halo neutral); however vegetation/textures/hair are visibly softer (live 1:1 crop and offline crops): no detail gain, loses detail. Text/HUD not newly tested offline in this audit; existing 6573 text unaffected.',
            'crops': ['crops/Flowers_f6_luma.png (target | lanczos | easu_pq | easu_lin)', 'crops/Porsche_f6_luma.png', 'crops/Daylight1_f6_luma.png (validation)', 'crops/color_Flowers_f6.png (RGB, same order)', 'crops/color_Porsche_f6.png', 'crops/live_metalfx_vs_easu_crop.png (actual 6573 MetalFX | EASU 1:1)'],
            'status': 'FAIL regarding quality/detail (EASU softer, no new artifacts but no gain)',
        },
    },
    'verdicts': {
        'easu': 'NO-GO',
        'easu_reason': 'All quantitative quality gates fail clearly: test luma PSNR -0.60/-1.15 dB vs Lanczos (PQ domain) and -1.61/-3.36 dB (linear-light); HF error +20.9%/+48.1%; gradient fidelity farther from target; live A/B vs actual 6573 MetalFX 37% lower gradient energy and 63% lower HF energy (visibly softer). Halo/HDR/chroma are neutral (no falsification) but with no gain.',
        'nis': 'NOT_RUN (conditional on EASU gain; condition not met)',
        'spatial_experiments': 'STOP synthetic spatial upscaler experiments (per ChatGPT IQ-AUDIT-004: if EASU loses too -> real PS5 data capture is prerequisite for new AI work).',
        'shipping': '6573 remains active unchanged; no build, no install, no HDR pipeline change.',
    },
    'next_step_recommendation': 'Accept EASU NO-GO; do not pursue NIS. Prepare real PS5 capture package per ChatGPT: PS5 manual 4K game recordings (Media Gallery -> USB) + simultaneous Remote-Play capture of same gameplay (ideally original decoded P010 frames with timestamps/color metadata; iPad screenshot is not equivalent); 3 scenes (~20-30 s each): vegetation/grass/fine surfaces, roads/buildings/paving, motion/camera pans/water; sync + quality validation required. Any frame-export diagnostic function needs separate approval.',
    'limitations': [
        'Actual 6573 MetalFX outputs for the 9 offline clips are not stored; offline reference-PSNR comparison uses Lanczos-3 spatial baseline instead of MetalFX. Live frozen-frame A/B vs actual 6573 MetalFX on current PS5 stream content provides direct relative quality evidence but no 4K reference target.',
        'Offline EASU test is 12 frames/clip luma (all 9 clips) plus 4 colour frames/clip for the two test clips; not full 60-frame colour video.',
        'EASU on linear-light is outside AMD recommended perceptual domain; tested as requested; PQ-coded is the favourable EASU domain and also loses.',
        'One existing-6573 diagnostic capture (freeze+shotflag, optional px.easu pref) was performed on the iPad to obtain the actual MetalFX comparison frame; no build/install/code change; baseline prefs restored and verified.',
    ],
}
(OUT / 'go_no_go.json').write_text(json.dumps(go, indent=1))
print('IQ004_REPORT_DONE')
