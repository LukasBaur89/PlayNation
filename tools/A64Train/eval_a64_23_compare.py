"""A64.23: Vergleich alter A64.22-Checkpoints (V1/V2 x 3 Seeds) auf erweitertem Dev-Bestand
(4 Gruppen x 60 Frames = 240) sowie neuer A64.23 V2-Checkpoints auf demselben Dev-Bestand.
Zusaetzlich optional Blind (4x12=48) einmalig fuer Bericht (nicht zur Selektion)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import train_a64_23 as T23
from a64_model_v1 import A64ResidualV1, RES_SCALE
from a64_model_v2 import A64ResidualV2


def eff_from_o(o, variant):
    if variant == 'V1':
        res = torch.tanh(o[:, 0:4].float()) * RES_SCALE; mask = torch.sigmoid(o[:, 4:5].float()); return mask * res
    return o[:, 0:4].float()


@torch.no_grad()
def eval_ext(model, variant, Xs_cpu, Ts_cpu, names, chunk=4):
    dev = torch.device('cuda'); model.eval(); per = []
    for gname, X, T in zip(names, Xs_cpu, Ts_cpu):
        nf = X.shape[0]; fm = []; zm = []; sq = []
        for s in range(0, nf, chunk):
            xb = X[s:s + chunk].float().to(dev); tb = T[s:s + chunk].float().to(dev)
            o = model(xb); eff = eff_from_o(o, variant); d = eff - tb
            fm.extend(d.abs().mean(dim=(1, 2, 3)).cpu().tolist()); zm.extend(tb.abs().mean(dim=(1, 2, 3)).cpu().tolist()); sq.extend((d * d).mean(dim=(1, 2, 3)).cpu().tolist())
            del xb, tb, o, eff, d
        g = {'group': gname, 'frames': nf, 'mae_effective': float(np.mean(fm)), 'mae_zero_baseline': float(np.mean(zm)), 'rmse_effective': float(np.sqrt(np.mean(sq))), 'worst_frame_mae': float(np.max(fm)), 'per_frame_mae': fm}
        g['rel_improvement_vs_zero'] = 1.0 - g['mae_effective'] / g['mae_zero_baseline']; per.append(g)
    mg = float(np.mean([g['mae_effective'] for g in per])); mz = float(np.mean([g['mae_zero_baseline'] for g in per])); mr = float(np.mean([g['rmse_effective'] for g in per]))
    torch.cuda.empty_cache()
    return {'mean_group_mae': mg, 'mean_group_zero_baseline': mz, 'mean_group_rmse': mr, 'rel_improvement_vs_zero_mean_groups': 1.0 - mg / mz, 'worst_frame_mae': float(np.max([g['worst_frame_mae'] for g in per])), 'groups': per}


def load_ckpt(path, variant):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = (A64ResidualV1() if variant == 'V1' else A64ResidualV2()).float(); m.load_state_dict(ck['state_dict']); m = m.to('cuda'); return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-dir', default='/mnt/e/pxplay/work/a64_training')
    ap.add_argument('--new-dir', default='/mnt/e/pxplay/work/a64_training23')
    ap.add_argument('--out', default='/mnt/e/pxplay/work/out/a64/a64_23_dev_comparison.json')
    ap.add_argument('--with-blind', action='store_true')
    a = ap.parse_args(); assert torch.cuda.is_available()
    # Extended Dev (CPU fp16)
    Xd, Td, dinfo = T23.load_groups(T23.DEV_GROUPS, 'cpu', 60); dnames = [d['group'] for d in dinfo]
    # Old Dev (A64.22) 12 frames per group
    Xd_old, Td_old, _ = T23.load_groups(T23.DEV_GROUPS, 'cpu', 12)
    runs = []
    old = []
    for variant in ('V1', 'V2'):
        for seed in T23.SEEDS:
            ck = Path(a.old_dir) / ('%s_%d' % (variant.lower(), seed)) / ('A64Residual%s_s%d_best_dev.pt' % (variant, seed))
            if not ck.exists(): print('missing old', ck); continue
            m, meta = load_ckpt(ck, variant)
            ev12 = eval_ext(m, variant, Xd_old, Td_old, dnames); ev60 = eval_ext(m, variant, Xd, Td, dnames)
            old.append({'variant': variant, 'seed': seed, 'checkpoint': str(ck), 'checkpoint_sha256': T23.sha256_file(ck), 'selected_step': meta.get('step'),
                        'dev_ext_240': ev60, 'dev_old_12f_check': {'mean_group_mae': ev12['mean_group_mae'], 'rel_improvement_vs_zero_mean_groups': ev12['rel_improvement_vs_zero_mean_groups']}})
            print('OLD', variant, seed, 'step', meta.get('step'), 'dev240 mae %.6f rel %.4f | dev12 check mae %.6f rel %.4f' % (ev60['mean_group_mae'], ev60['rel_improvement_vs_zero_mean_groups'], ev12['mean_group_mae'], ev12['rel_improvement_vs_zero_mean_groups']), flush=True)
            del m; torch.cuda.empty_cache()
    new = []
    for seed in T23.SEEDS:
        ck = Path(a.new_dir) / ('v2_%d' % seed) / ('A64ResidualV2_s%d_best_dev.pt' % seed)
        if not ck.exists(): print('missing new', ck); continue
        m, meta = load_ckpt(ck, 'V2'); ev = eval_ext(m, 'V2', Xd, Td, dnames)
        new.append({'variant': 'V2', 'seed': seed, 'checkpoint': str(ck), 'checkpoint_sha256': T23.sha256_file(ck), 'selected_step': meta.get('step'), 'dev_ext_240': ev})
        print('NEW V2', seed, 'step', meta.get('step'), 'dev240 mae %.6f rel %.4f' % (ev['mean_group_mae'], ev['rel_improvement_vs_zero_mean_groups']), flush=True)
        del m; torch.cuda.empty_cache()
    blind = None
    if a.with_blind:
        Xb, Tb, binfo = T23.load_groups(T23.BLIND_GROUPS, 'cpu', 12); bnames = [b['group'] for b in binfo]
        blind = []
        for variant in ('V1', 'V2'):
            for seed in T23.SEEDS:
                ck = Path(a.old_dir) / ('%s_%d' % (variant.lower(), seed)) / ('A64Residual%s_s%d_best_dev.pt' % (variant, seed))
                if not ck.exists(): continue
                m, meta = load_ckpt(ck, variant); ev = eval_ext(m, variant, Xb, Tb, bnames)
                blind.append({'set': 'A64.22_' + variant, 'seed': seed, 'mean_group_mae': ev['mean_group_mae'], 'rel': ev['rel_improvement_vs_zero_mean_groups'], 'groups': {g['group']: g['mae_effective'] for g in ev['groups']}})
                print('BLIND old', variant, seed, '%.6f rel %.4f' % (ev['mean_group_mae'], ev['rel_improvement_vs_zero_mean_groups']), flush=True); del m; torch.cuda.empty_cache()
        for seed in T23.SEEDS:
            ck = Path(a.new_dir) / ('v2_%d' % seed) / ('A64ResidualV2_s%d_best_dev.pt' % seed)
            if not ck.exists(): continue
            m, meta = load_ckpt(ck, 'V2'); ev = eval_ext(m, 'V2', Xb, Tb, bnames)
            blind.append({'set': 'A64.23_V2', 'seed': seed, 'mean_group_mae': ev['mean_group_mae'], 'rel': ev['rel_improvement_vs_zero_mean_groups'], 'groups': {g['group']: g['mae_effective'] for g in ev['groups']}})
            print('BLIND new V2', seed, '%.6f rel %.4f' % (ev['mean_group_mae'], ev['rel_improvement_vs_zero_mean_groups']), flush=True); del m; torch.cuda.empty_cache()
    summary = {'old_22': {v: {'dev240_mae_mean': float(np.mean([r['dev_ext_240']['mean_group_mae'] for r in old if r['variant'] == v])),
                                 'dev240_rel_mean': float(np.mean([r['dev_ext_240']['rel_improvement_vs_zero_mean_groups'] for r in old if r['variant'] == v]))} for v in ('V1', 'V2')},
               'new_23_v2': {'dev240_mae_mean': float(np.mean([r['dev_ext_240']['mean_group_mae'] for r in new])) if new else None,
                              'dev240_rel_mean': float(np.mean([r['dev_ext_240']['rel_improvement_vs_zero_mean_groups'] for r in new])) if new else None}}
    out = {'old_checkpoints_on_extended_dev': old, 'new_v2_checkpoints_on_extended_dev': new, 'summary': summary, 'blind_report_only': blind,
           'dev_extended_groups': dnames, 'note': 'A64.23: Checkpoint-Selektion nur auf Dev (240 Frames, 4 Gruppen gleich); Blind nur Bericht, keine Anpassung.'}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('SUMMARY', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
