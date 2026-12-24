"""A64.16: Ursachenanalyse V2-Init(V1-Scale) vs V2-Step-2500 (nur Analyse, kein Training)."""
import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
REPO = Path('/mnt/e/pxplay/work/pylux-repo'); sys.path.insert(0, str(REPO / 'tools/A64Train')); sys.path.insert(0, '/mnt/e/pxplay/work/ml_a64')
from a64_model_v2 import A64ResidualV2, transfer_from_v1
V1CKPT = Path('/mnt/f/a64data/runs/a64_10_overfit/A64ResidualV1_dvb60_overfit.pt')
V2CKPT = Path('/mnt/f/a64data/runs/a64_15_v2_overfit/A64ResidualV2_dvb60_overfit.pt')
BASE = Path('/mnt/e/pxplay/work/a64_materialized')
DEV = torch.device('cuda'); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
MASK_SCALE = 0.9882413958011831
v1sd = torch.load(V1CKPT, map_location='cpu')
init_sd = transfer_from_v1(v1sd, MASK_SCALE); fin_sd = torch.load(V2CKPT, map_location='cpu')
m_init = A64ResidualV2(); m_init.load_state_dict(init_sd); m_init = m_init.to(DEV).half().eval()
m_fin = A64ResidualV2(); m_fin.load_state_dict(fin_sd); m_fin = m_fin.to(DEV).half().eval()
def eval_frames(mat, n, start=0):
    X = torch.from_numpy(np.stack([np.load(mat / ('input_%03d.npy' % i)) for i in range(n)])).to(DEV)
    T = torch.from_numpy(np.stack([np.load(mat / ('target_%03d.npy' % i)) for i in range(n)])).to(DEV)
    S = {k: 0.0 for k in ('abs0','absI','absF','sqI','sqF','diffIF')}; n4 = 0; nf = 0; per = []
    with torch.no_grad():
        for i in range(n):
            tb = T[i:i+1].float(); oi = m_init(X[i:i+1]).float(); of = m_fin(X[i:i+1]).float()
            if not (bool(torch.isfinite(oi).all()) and bool(torch.isfinite(of).all())): nf += 1
            ei = (oi-tb).abs(); ef = (of-tb).abs(); e0 = tb.abs()
            S['abs0'] += float(e0.sum()); S['absI'] += float(ei.sum()); S['absF'] += float(ef.sum())
            S['sqI'] += float(((oi-tb)**2).sum()); S['sqF'] += float(((of-tb)**2).sum()); S['diffIF'] += float((of-oi).abs().sum())
            n4 += tb.numel(); per.append({'frame': i, 'source_frame': start+i,
                'rel_init': float(1-ei.mean()/e0.mean()), 'rel_final': float(1-ef.mean()/e0.mean()),
                'delta_rel': float((1-ef.mean()/e0.mean()) - (1-ei.mean()/e0.mean())),
                'mae_init': float(ei.mean()), 'mae_final': float(ef.mean()), 'mae_zero': float(e0.mean()),
                'mean_abs_resid_change': float((of-oi).abs().mean())})
    agg = {'frames': n, 'pixels_4ch': n4, 'nonfinite': nf, 'mae_zero': S['abs0']/n4,
           'mae_init': S['absI']/n4, 'mae_final': S['absF']/n4,
           'rmse_init': (S['sqI']/n4)**0.5, 'rmse_final': (S['sqF']/n4)**0.5,
           'rel_init': 1-S['absI']/S['abs0'], 'rel_final': 1-S['absF']/S['abs0'],
           'delta_rel': (1-S['absF']/S['abs0']) - (1-S['absI']/S['abs0']),
           'mean_abs_resid_change': S['diffIF']/n4,
           'frames_improved': sum(1 for x in per if x['delta_rel'] > 0), 'frames_worsened': sum(1 for x in per if x['delta_rel'] < 0)}
    return agg, per
train_agg, train_per = eval_frames(BASE/'dvb60', 60, 1500)
print('TRAIN_INIT_VS_FINAL', json.dumps(train_agg), flush=True)
clips = [('H12_f2500','dvb_holdout12',2500), ('A_f1700','dvb_holdoutA',1700), ('B_f2000','dvb_holdoutB',2000), ('C_f2900','dvb_holdoutC',2900)]
hold = []
for name, dn, start in clips:
    a, p = eval_frames(BASE/dn, 12, start); hold.append({'clip': name, 'aggregate': a, 'per_frame': p})
    print('HOLD', name, json.dumps(a), flush=True)
# Parameter-/Schrittweitenanalyse
param_stats = []; tot_n = tot_d = tot_w = 0.0; n_changed_01 = n_changed_05 = n_total = 0
for k in init_sd:
    wi = init_sd[k].float(); df = (fin_sd[k].float() - wi)
    wn = float(wi.norm()); dn = float(df.norm()); mabs = float(df.abs().mean()); mx = float(df.abs().max())
    n = df.numel(); tot_n += wn*wn; tot_d += dn*dn; tot_w += n; n_total += n
    n_changed_01 += int((df.abs() > 0.01).sum()); n_changed_05 += int((df.abs() > 0.05).sum())
    cos = float((wi*df).sum() / max(1e-12, wn*dn))
    param_stats.append({'layer': k, 'params': n, 'weight_l2': wn, 'delta_l2': dn, 'rel_delta': dn/max(1e-12,wn),
                        'mean_abs_delta': mabs, 'max_abs_delta': mx, 'cos_init_delta': cos,
                        'effective_per_step_mean': mabs/2500.0})
tot_n = tot_n**0.5; tot_d = tot_d**0.5
curve = {'steps': 2500, 'lr': 1e-3, 'init_to_final_l2': tot_d, 'init_norm_l2': tot_n, 'rel_l2_change': tot_d/max(1e-12,tot_n),
         'params_total': n_total, 'params_abs_delta_gt_0.01': n_changed_01, 'params_abs_delta_gt_0.05': n_changed_05,
         'mean_effective_update_per_step_l2': tot_d/2500.0}
# Lernkurve aus A64.15 metrics/config
cfg = json.loads((REPO/'tools/A64Train/a64_15_training_config.json').read_text(encoding='utf-8'))
met = json.loads((REPO/'tools/A64Train/a64_15_training_metrics.json').read_text(encoding='utf-8'))
losses = met.get('losses') or cfg.get('per_frame_loss') or []
evals = met.get('evals') or cfg.get('eval_history') or []
import statistics
curve['loss_n'] = len(losses); curve['loss_first'] = losses[0] if losses else None; curve['loss_last'] = losses[-1] if losses else None
if losses:
    curve['loss_mean_first100'] = float(np.mean(losses[:100])); curve['loss_mean_last100'] = float(np.mean(losses[-100:]))
    curve['loss_min'] = float(np.min(losses)); curve['loss_max'] = float(np.max(losses)); curve['loss_std_last500'] = float(np.std(losses[-500:]))
    curve['loss_window_250_means'] = [float(np.mean(losses[i:i+250])) for i in range(0, len(losses), 250)]
curve['eval_history'] = [{'step': e['step'], 'mae': e['mae_effective'], 'rel_vs_zero': e['rel_improvement_vs_zero']} for e in evals]
curve['best_eval_step'] = max(evals, key=lambda e: e['rel_improvement_vs_zero'])['step'] if evals else None
curve['init_is_train_better'] = train_agg['mae_init'] <= train_agg['mae_final']
rep = {'run': 'A64.16_v2_finetune_analysis_ONLY', 'v1_checkpoint_sha256': hashlib.sha256(V1CKPT.read_bytes()).hexdigest(),
       'v2_checkpoint_sha256': hashlib.sha256(V2CKPT.read_bytes()).hexdigest(),
       'train_dvb60': {'aggregate': train_agg, 'per_frame': train_per}, 'holdout': hold,
       'holdout_summary': {'delta_rel_mean': float(np.mean([h['aggregate']['delta_rel'] for h in hold])),
                           'clips_improved': sum(1 for h in hold if h['aggregate']['delta_rel'] > 0),
                           'clips_worsened': sum(1 for h in hold if h['aggregate']['delta_rel'] < 0),
                           'frames_improved': sum(h['aggregate']['frames_improved'] for h in hold),
                           'frames_worsened': sum(h['aggregate']['frames_worsened'] for h in hold)},
       'parameter_update': {'summary': curve, 'per_layer': param_stats}, 'learning_curve': curve,
       'note': 'Analysis only; no training/loss change/CoreML/shipping.'}
Path('/mnt/e/pxplay/work/out/a64/a64_16_analysis.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
Path('/mnt/f/a64data/runs/a64_16_analysis.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
hs = rep['holdout_summary']
print('A64_16_SUMMARY', json.dumps({'train': train_agg, 'holdout': hs, 'param': {k: curve[k] for k in ('init_to_final_l2','rel_l2_change','mean_effective_update_per_step_l2','params_abs_delta_gt_0.01','loss_mean_first100','loss_mean_last100','loss_std_last500','best_eval_step')}}), flush=True)
