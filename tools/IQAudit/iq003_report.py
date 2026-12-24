import json, sys, math
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/f/a64data/iq003')
OUT = ROOT / 'iq003_out'
OUT.mkdir(exist_ok=True)

NAMES = ['Bonfire', 'Chasing4', 'CourtYard', 'Daylight1', 'firework', 'Flowers', 'football1', 'Furniture', 'Porsche']
TRAIN = ['Bonfire', 'Chasing4', 'CourtYard', 'Furniture', 'football1', 'firework']
VAL = ['Daylight1']
TEST = ['Flowers', 'Porsche']

freq = json.loads((ROOT / 'frequency_analysis.json').read_text())
prep = json.loads((ROOT / 'prep_summary.json').read_text())

# ---------- temporal ----------
temporal = {}
for n in NAMES:
    temporal[n] = json.loads((ROOT / 'temporal' / f'{n}.json').read_text())
refine = {}
rf = ROOT / 'temporal_refine.json'
if rf.exists():
    refine = json.loads(rf.read_text())

def agg_temporal(method_keys, variant):
    """aggregate temporal/<clip>.json metrics for given keys"""
    per = {}
    for n in NAMES:
        m = temporal[n]['metrics']
        per[n] = {k: {
            'psnr_db': m[k]['psnr'], 'psnr_gain_vs_lanczos_db': m[k]['psnr_gain_vs_lanczos'],
            'mae_codes': m[k]['mae_codes'], 'hf_err_rms_codes': m[k]['hf_err_rms_codes'],
            'hf_err_ratio_vs_lanczos': m[k]['hf_err_ratio_vs_lanczos'], 'hf_err_rel_target': m[k]['hf_err_rel_target'],
            'grad_ratio': m[k]['grad_ratio'], 'halo_p95': m[k]['halo_p95'], 'halo_mean': m[k]['halo_mean'],
        } for k in method_keys}
        per[n]['lanczos'] = {
            'psnr_db': m['lanczos']['psnr'], 'mae_codes': m['lanczos']['mae_codes'],
            'hf_err_rms_codes': m['lanczos']['hf_err_rms_codes'], 'hf_tgt_rms_codes': m['lanczos']['hf_tgt_rms_codes'],
            'hf_err_rel_target': m['lanczos']['hf_err_rel_target'], 'grad_ratio': m['lanczos']['grad_ratio'],
            'halo_p95': m['lanczos']['halo_p95'],
        }
        per[n]['flow_fidelity_codes'] = {
            'warp_err_clean_with_oracle_flow': temporal[n]['flow_warp_err_clean_with_oracle_codes'],
            'warp_err_dec_with_oracle_flow': temporal[n]['flow_warp_err_dec_with_oracle_codes'],
            'warp_err_dec_with_flow': temporal[n]['flow_warp_err_dec_with_flow_codes'],
            'warp_err_clean_with_flow': temporal[n]['flow_warp_err_clean_with_flow_codes'],
        }
        per[n]['flicker'] = temporal[n]['metrics']['flicker']
        if refine:
            per[n]['conservative_refine'] = refine.get(n, {}).get('configs', {})
    return per

def mean_over_clips(per, key, field, clips=NAMES):
    return float(np.mean([per[c][key][field] for c in clips]))

tp_or = agg_temporal(['oracle_s0.02', 'oracle_s0.04'], 'oracle')
tp_fl = agg_temporal(['flow_s0.02', 'flow_s0.04'], 'flow')

def temporal_summary(per, key):
    vals = [per[n][key]['psnr_gain_vs_lanczos_db'] for n in NAMES]
    return {
        'mean_psnr_gain_vs_lanczos_db': float(np.mean(vals)),
        'min_psnr_gain_vs_lanczos_db': float(min(vals)),
        'max_psnr_gain_vs_lanczos_db': float(max(vals)),
        'clips_with_positive_gain': [n for n in NAMES if per[n][key]['psnr_gain_vs_lanczos_db'] > 0],
        'mean_hf_err_ratio_vs_lanczos': mean_over_clips(per, key, 'hf_err_ratio_vs_lanczos'),
        'mean_grad_ratio': mean_over_clips(per, key, 'grad_ratio'),
        'mean_halo_p95': mean_over_clips(per, key, 'halo_p95'),
        'mean_flicker_err_ratio_vs_base': float(np.mean([temporal[n]['metrics']['flicker']['oracle_ratio' if 'oracle' in key else 'flow_ratio'] for n in NAMES])),
        'per_clip_psnr_gain_db': {n: per[n][key]['psnr_gain_vs_lanczos_db'] for n in NAMES},
    }

refine_stats = None
if refine:
    bo = {}; bf = {}
    for n in NAMES:
        cfg = refine[n]['configs']
        ob = max(((v['psnr_gain_vs_lanczos'], k, v) for k, v in cfg.items() if k.startswith('oracle')), key=lambda x: x[0])
        fb = max(((v['psnr_gain_vs_lanczos'], k, v) for k, v in cfg.items() if k.startswith('flow')), key=lambda x: x[0])
        bo[n] = {'best_config': ob[1], 'psnr_gain_vs_lanczos_db': ob[0], 'hf_err_ratio_vs_lanczos': ob[2]['hf_err_ratio_vs_lanczos'], 'grad_ratio': ob[2]['grad_ratio']}
        bf[n] = {'best_config': fb[1], 'psnr_gain_vs_lanczos_db': fb[0], 'hf_err_ratio_vs_lanczos': fb[2]['hf_err_ratio_vs_lanczos'], 'grad_ratio': fb[2]['grad_ratio']}
    fixed = {}
    for variant in ('oracle', 'flow'):
        for cfgname in refine[NAMES[0]]['configs']:
            if not cfgname.startswith(variant): continue
            g = [refine[n]['configs'][cfgname]['psnr_gain_vs_lanczos'] for n in NAMES]
            hr = [refine[n]['configs'][cfgname]['hf_err_ratio_vs_lanczos'] for n in NAMES]
            fixed[cfgname] = {'mean_psnr_gain_db': float(np.mean(g)), 'min_psnr_gain_db': float(np.min(g)), 'max_psnr_gain_db': float(np.max(g)), 'mean_hf_err_ratio_vs_lanczos': float(np.mean(hr))}
    refine_stats = {
        'configs': 'conservative fusion: ks=(-1,+1), alpha cap 0.25/0.5, sigma 0.005/0.01/0.02, reliability smoothed 5x5',
        'oracle_best_per_clip_upper_bound': bo,
        'flow_best_per_clip_upper_bound': bf,
        'oracle_best_per_clip_mean_gain_db': float(np.mean([v['psnr_gain_vs_lanczos_db'] for v in bo.values()])),
        'oracle_best_per_clip_max_gain_db': float(np.max([v['psnr_gain_vs_lanczos_db'] for v in bo.values()])),
        'oracle_clips_reaching_plus_0.20_db': [n for n, v in bo.items() if v['psnr_gain_vs_lanczos_db'] >= 0.20],
        'oracle_clips_positive': [n for n, v in bo.items() if v['psnr_gain_vs_lanczos_db'] > 0],
        'flow_best_per_clip_mean_gain_db': float(np.mean([v['psnr_gain_vs_lanczos_db'] for v in bf.values()])),
        'flow_best_per_clip_max_gain_db': float(np.max([v['psnr_gain_vs_lanczos_db'] for v in bf.values()])),
        'flow_minus_oracle_mean_gain_db': float(np.mean([bf[n]['psnr_gain_vs_lanczos_db'] - bo[n]['psnr_gain_vs_lanczos_db'] for n in NAMES])),
        'fixed_config_aggregate': fixed,
    }

temporal_oracle = {
    'audit': 'IQ-AUDIT-003',
    'branch': 'Temporal Oracle reconstruction (known motion from clean 1080p reference frames)',
    'setup': {
        'window': '5 frames (t-2..t+2), ks=(-2,-1,0,1,2) with flow composition for +-2',
        'oracle_motion': 'dense block-matching flow (quarter-res search +-24px, half-res refine +-2, full-res refine +-1, smoothed) estimated between CLEAN 1080p reference frames; used to warp DEGRADED (dec) neighbour frames into frame t',
        'fusion': 'reliability-weighted recursive/weighted average at 1080p: w=exp(-(smooth5x5|warped-center|/sigma)^2), sigma 0.02/0.04, then Lanczos-3 upsample 1920x1080 -> 2732x1537',
        'evaluated_frames_per_clip': 8, 'clips': NAMES, 'target': '4K->2732x1537 Lanczos luma',
        'no_flicker': 'flicker error vs target temporal difference, consecutive central frames',
    },
    'summary': {
        'lanczos_baseline_mean_psnr_db': mean_over_clips(tp_or, 'lanczos', 'psnr_db'),
        'oracle_s0.02': temporal_summary(tp_or, 'oracle_s0.02'),
        'oracle_s0.04': temporal_summary(tp_or, 'oracle_s0.04'),
        'conservative_refine': refine_stats,
    },
    'per_clip': tp_or,
    'conservative_refine_raw': refine if refine else 'not_run',
    'verdict': None,  # filled in go_no_go
}
(OUT / 'temporal_oracle.json').write_text(json.dumps(temporal_oracle, indent=1))

temporal_flow = {
    'audit': 'IQ-AUDIT-003',
    'branch': 'Practical Optical Flow reconstruction (flow estimated from degraded frames themselves)',
    'setup': {
        'window': '5 frames (t-2..t+2), flow composed for +-2',
        'motion': 'dense block-matching flow estimated on DEGRADED 1080p frames (same estimator/params as oracle)',
        'fusion': 'same reliability weighting sigma 0.02/0.04 and Lanczos-3 upsample as oracle',
        'clips': NAMES, 'evaluated_frames_per_clip': 8,
    },
    'summary': {
        'lanczos_baseline_mean_psnr_db': mean_over_clips(tp_fl, 'lanczos', 'psnr_db'),
        'flow_s0.02': temporal_summary(tp_fl, 'flow_s0.02'),
        'flow_s0.04': temporal_summary(tp_fl, 'flow_s0.04'),
        'flow_minus_oracle_psnr_db_s0.02': {n: tp_fl[n]['flow_s0.02']['psnr_db'] - tp_or[n]['oracle_s0.02']['psnr_db'] for n in NAMES},
        'flow_minus_oracle_psnr_db_s0.04': {n: tp_fl[n]['flow_s0.04']['psnr_db'] - tp_or[n]['oracle_s0.04']['psnr_db'] for n in NAMES},
        'mean_flow_minus_oracle_s0.02_db': float(np.mean([tp_fl[n]['flow_s0.02']['psnr_db'] - tp_or[n]['oracle_s0.02']['psnr_db'] for n in NAMES])),
        'mean_flow_minus_oracle_s0.04_db': float(np.mean([tp_fl[n]['flow_s0.04']['psnr_db'] - tp_or[n]['oracle_s0.04']['psnr_db'] for n in NAMES])),
    },
    'per_clip': tp_fl,
    'verdict': None,
}
(OUT / 'temporal_flow.json').write_text(json.dumps(temporal_flow, indent=1))

# ---------- SR baseline ----------
sr_path = ROOT / 'sr' / 'sr_results.json'
sr = json.loads(sr_path.read_text()) if sr_path.exists() else None
sr_out = {'audit': 'IQ-AUDIT-003', 'branch': 'Single-frame neural SR feasibility (RFDN-lite, 1080p -> 2732x1537, residual + confidence)'}
if sr is None:
    sr_out['status'] = 'missing'
else:
    # param/FLOP accounting
    c = 24
    f_mac_per_px = (9 * 1 * c) + 6 * (9 * c + c * c) + (9 * c) + (9 * c * 2) * (2732 * 1537) / (1920 * 1080)
    gflops_1080p = 2.0 * f_mac_per_px * 1920 * 1080 / 1e9
    sr_out.update({
        'model': {
            'architecture': 'RFDN-lite: head Conv3x3 1->24; 6 residual blocks (DW3x3 24ch + PW1x1 24ch); pre-tail DW3x3; bilinear feature upsample to 2732x1537; tail Conv3x3 24->2 (residual tanh*0.10 + confidence sigmoid)',
            'params': sr['params'], 'receptive_field_input_px': '>=17 (head 3 + 6*2 + pre-tail 2 + tail ~1.4 target px)',
            'mac_per_input_px_approx': round(f_mac_per_px, 1),
            'gflops_per_1080p_frame_approx': round(gflops_1080p, 1),
            'base': 'Lanczos-3 upsample of degraded 1080p luma (identity-start residual)',
            'training': {'steps_run': sr['steps_run'], 'max_steps_planned': 12000, 'batch': 16, 'input_crop': 192, 'target_crop': 273,
                         'optimizer': 'Adam lr 5e-4 cosine -> 5e-5', 'eval_every': 500, 'early_stopping_evals_without_improvement': 4,
                         'loss': '1.00 Charbonnier + 0.10 multi-scale gradient (scales 1,2,4) + 0.02 halo (local min/max 7x7 overshoot) + 0.02 LPIPS-proxy (multi-scale Laplacian L1)',
                         'lpips_note': 'real LPIPS not available offline (no lpips package / pretrained VGG weights, no network install); a normalized Laplacian perceptual proxy is used instead - LPIPS gate remains NOT MEASURED',
                         'best_step': sr['best_step'], 'best_val_psnr_gain_db': sr['best_val_psnr_gain'],
                         'history': sr['history'],
                         'data_split': {'train': TRAIN, 'val': VAL, 'test': TEST}},
        },
        'val': sr['val_full'],
        'test': sr['test'],
        'hud_test': sr.get('hud_test', {}),
    })
    # gate summary on TEST clips
    def mean_test(field):
        return float(np.mean([sr['test'][n][field] for n in TEST]))
    gates = {
        'psnr_gain_db_test_mean': float(np.mean([sr['test'][n]['psnr_out'] - sr['test'][n]['psnr_base'] for n in TEST])),
        'psnr_gain_db_test_per_clip': {n: sr['test'][n]['psnr_out'] - sr['test'][n]['psnr_base'] for n in TEST},
        'psnr_gate_min_plus_0.20_db': None,
        'hf_err_ratio_test_mean': mean_test('hf_err_ratio'),
        'hf_err_reduction_pct_test_mean': mean_test('hf_err_reduction_pct'),
        'hf_gate_min_10pct_reduction': None,
        'lpips_gate_min_3pct_improvement': 'NOT_MEASURED (offline LPIPS proxy only)',
        'halo_p95_test_base': mean_test('halo_base_p95'), 'halo_p95_test_out': mean_test('halo_out_p95'),
        'halo_gate_no_worse': None,
        'flicker_ratio_test_mean': mean_test('flicker_ratio_out_over_base'),
        'flicker_gate_not_worse': None,
        'hud_gate_no_visible_falsification': {},
    }
    gates['psnr_gate_min_plus_0.20_db'] = bool(gates['psnr_gain_db_test_mean'] >= 0.20)
    gates['hf_gate_min_10pct_reduction'] = bool(gates['hf_err_reduction_pct_test_mean'] >= 10.0)
    gates['halo_gate_no_worse'] = bool(gates['halo_p95_test_out'] <= gates['halo_p95_test_base'] + 1e-6)
    gates['flicker_gate_not_worse'] = bool(gates['flicker_ratio_test_mean'] <= 1.0 + 1e-6)
    for n, h in sr.get('hud_test', {}).items():
        gates['hud_gate_no_visible_falsification'][n] = {
            'hud_wmae_base_codes': h['hud_wmae_base_codes'], 'hud_wmae_out_codes': h['hud_wmae_out_codes'],
            'hud_resid_abs_mean_codes': h['hud_resid_abs_mean_codes'], 'hud_conf_mean': h['hud_conf_mean'],
            'no_strong_alteration': bool(h['hud_resid_abs_mean_codes'] < 1.0 or h['hud_wmae_out_codes'] <= h['hud_wmae_base_codes'] + 0.5),
        }
    sr_out['gates_test'] = gates
    sr_out['performance_gate_projection'] = {
        'target': 'CoreML P95 <= 6 ms per unique frame; total P95 <= 12 ms; P99 <= 16.7 ms',
        'offline_projection_only': True,
        'projection': '~%.1f GFLOPs/frame at 1080p input (C=24, 6 blocks, 24->2 tail at 2732x1537) is in the same order as the failed A64 V2 (~29 GFLOPs -> 13.7 ms P50 CoreML/ANE on M1). Likely >6 ms P95; model compression/reduction (C=16, 540p feature domain, fewer blocks) or CoreML measurement needed before any preview build.' % gflops_1080p,
    }
(OUT / 'sr_baseline.json').write_text(json.dumps(sr_out, indent=1))

# ---------- go / no go ----------
ref_headroom = {
    'target_hf_rms_codes_mean': freq['aggregate']['mean_target_hf_rms_codes'],
    'baseline_hf_err_rms_codes_mean': freq['aggregate']['mean_baseline_hf_err_rms_codes'],
    'baseline_hf_err_ratio_rel_target_mean': freq['aggregate']['mean_baseline_hf_err_ratio_rel_target'],
    'baseline_hf_capture_fraction_mean': freq['aggregate']['mean_baseline_hf_capture_fraction'],
    'mean_compression_hf_loss_pct': freq['aggregate']['mean_compression_hf_loss_pct'],
    'interpretation': 'Spatial/Lanczos baseline recovers only ~32% of the target high-frequency energy above 1080p Nyquist on average; target contains measurable HF energy above 0.5 cyc/1080p-px (mean 0.345% of AC energy, RMS 5.67 codes) and compression removes ~35% of 0.375-0.5 cyc band energy -> a measurable reconstruction headroom exists in the reference pairs.',
}
oracle_best_gain = max([temporal_oracle['summary']['oracle_s0.02']['max_psnr_gain_vs_lanczos_db'], temporal_oracle['summary']['oracle_s0.04']['max_psnr_gain_vs_lanczos_db']])
oracle_mean_gain = max([temporal_oracle['summary']['oracle_s0.02']['mean_psnr_gain_vs_lanczos_db'], temporal_oracle['summary']['oracle_s0.04']['mean_psnr_gain_vs_lanczos_db']])
flow_mean_gain = max([temporal_flow['summary']['flow_s0.02']['mean_psnr_gain_vs_lanczos_db'], temporal_flow['summary']['flow_s0.04']['mean_psnr_gain_vs_lanczos_db']])

refine_mean = refine_stats['oracle_best_per_clip_mean_gain_db'] if refine_stats else None
refine_max = refine_stats['oracle_best_per_clip_max_gain_db'] if refine_stats else None
refine_flow_mean = refine_stats['flow_best_per_clip_mean_gain_db'] if refine_stats else None
go = {
    'audit': 'IQ-AUDIT-003',
    'date': '2026-12-24',
    'baseline_app': '6573 unchanged, active; no build, no training of the production model',
    'reference_pairs_feasibility': {
        'dataset': '9 LIVE-HDR clips, 12 frames each, 4K->1080p x265 Main10 ~12.9 Mbit/s degraded input, 4K->2732x1537 display target',
        'headroom': ref_headroom,
        'dataset_gate': 'PASS - measurable HF reconstruction headroom exists (frequency gap + compression loss)',
    },
    'temporal_oracle': {
        'gate': 'oracle must show a sufficiently large temporal advantage over single-frame spatial baseline (working target: >= +0.20 dB mean PSNR vs Lanczos with HF error reduction and no flicker penalty)',
        'standard_fusion_5frame_best_mean_psnr_gain_db': oracle_mean_gain,
        'standard_fusion_5frame_best_single_clip_gain_db': oracle_best_gain,
        'conservative_refine_best_per_clip_mean_gain_db': refine_mean,
        'conservative_refine_best_per_clip_max_gain_db': refine_max,
        'conservative_refine_clips_reaching_plus_0.20_db': refine_stats['oracle_clips_reaching_plus_0.20_db'] if refine_stats else None,
        'conservative_refine_positive_clips': (len(refine_stats['oracle_clips_positive']) if refine_stats else None),
        'result': 'FAIL - standard 5-frame fusion (sigma 0.02/0.04) degrades PSNR on 8/9 clips (mean best-config gain %.3f dB). Conservative capped fusion with oracle flow is positive on 9/9 clips but tiny: best-per-clip (optimistic, config chosen per clip on the test data) mean +%.3f dB, max +%.3f dB; only 1/9 clips reaches +0.20 dB; HF error reduction <=1%% mean. Flow-based practical variant is weaker (mean best +%.3f dB).' % (oracle_mean_gain, refine_mean or 0.0, refine_max or 0.0, refine_flow_mean or 0.0),
        'verdict': 'NO-GO for temporal branch (Temporal Oracle shows only marginal +0.08 dB optimistic upper bound and flow even less; no sufficiently large temporal advantage).',
    },
    'temporal_flow': {
        'mean_psnr_gain_db_best_config_standard_fusion': flow_mean_gain,
        'mean_psnr_gain_db_best_per_clip_conservative_refine': refine_flow_mean,
        'mean_flow_minus_oracle_db_conservative_refine': refine_stats['flow_minus_oracle_mean_gain_db'] if refine_stats else None,
        'mean_flow_minus_oracle_db_s0.02': temporal_flow['summary']['mean_flow_minus_oracle_s0.02_db'],
        'verdict': 'NO-GO - practical optical flow stays close to the oracle (about 0.04 dB below on conservative refine) but both deliver only marginal gains; no temporal reconstruction branch to pursue at this stage',
    },
    'single_frame_sr': {
        'verdict': 'PENDING' if sr is None else ('GO' if (sr_out['gates_test']['psnr_gate_min_plus_0.20_db'] and sr_out['gates_test']['hf_gate_min_10pct_reduction'] and sr_out['gates_test']['halo_gate_no_worse'] and sr_out['gates_test']['flicker_gate_not_worse']) else 'NO-GO'),
        'gates_test': sr_out.get('gates_test', {}),
        'training_status': 'missing' if sr is None else {'steps_run': sr['steps_run'], 'best_step': sr['best_step'], 'best_val_psnr_gain_db': sr['best_val_psnr_gain']},
        'unmeasured_gates': ['LPIPS >=3% (not available offline; proxy used)', 'text/HUD visual inspection on iPad', 'vegetation/water subjective on iPad', 'CoreML P95<=6 ms / total P95<=12 ms / P99<=16.7 ms (no build/inference on M1)', 'thermal/frametiming on device'],
        'verdict_note': 'Offline gates only (test clips Flowers, Porsche); no preview build or training of production model is authorized by a negative offline result.',
    },
    'next_step_recommendation': None,
}
if sr is not None:
    g = sr_out['gates_test']
    if go['single_frame_sr']['verdict'] == 'GO':
        go['next_step_recommendation'] = 'Offline SR gates passed on test clips; before any preview build: quantify CoreML latency budget (likely need smaller C/feature-domain variant), measure real LPIPS, verify HUD/text crops, then request opt-in preview approval.'
    else:
        go['next_step_recommendation'] = 'Single-frame RFDN-lite did NOT reach the hard gates offline (see gates_test) and temporal branch is NO-GO; do not build/train further blindly. Report failure analysis and options (more/diverse real data incl. PS5 captures, larger/multi-scale architecture, but budget/latency limits) to ChatGPT for decision.'

(OUT / 'go_no_go.json').write_text(json.dumps(go, indent=1))
print('REPORT_DONE')
print('SR test gates:', json.dumps(go.get('single_frame_sr', {}).get('gates_test', {}), indent=1))
