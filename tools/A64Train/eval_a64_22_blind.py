"""A64.22: Einmalige Blind-Evaluation der sechs Dev-selektierten Checkpoints (V1/V2 x 3 Seeds)
auf den vier eingefrorenen Blind-Gruppen (A64.21c Freeze 7bf2d893...). Keine Anpassung danach.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_a64_22 as T
from a64_model_v1 import A64ResidualV1
from a64_model_v2 import A64ResidualV2


def load_ckpt(path, variant):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = (A64ResidualV1() if variant == 'V1' else A64ResidualV2()).float()
    m.load_state_dict(ck['state_dict']); m.eval()
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-dir', default='/mnt/e/pxplay/work/a64_training')
    ap.add_argument('--out', default='/mnt/e/pxplay/work/out/a64/a64_22_blind_eval.json')
    a = ap.parse_args()
    assert torch.cuda.is_available(); dev = torch.device('cuda')
    Xb, Tb, binfo = T.load_groups(T.BLIND_GROUPS, dev); bnames = [b['group'] for b in binfo]
    runs = []
    for variant in ('V1', 'V2'):
        for seed in T.SEEDS:
            ck = Path(a.train_dir) / ('%s_%d' % (variant.lower(), seed)) / ('A64Residual%s_s%d_best_dev.pt' % (variant, seed))
            assert ck.exists(), ck
            m, meta = load_ckpt(ck, variant); m = m.to(dev)
            ev = T.eval_groups(m, variant, Xb, Tb, bnames)
            # also residual statistics on blind
            runs.append({'variant': variant, 'seed': seed, 'checkpoint': str(ck), 'checkpoint_sha256': T.sha256_file(ck),
                         'selected_step': meta.get('step'), 'dev_mean_group_mae_at_selection': meta.get('dev_mean_group_mae'),
                         'blind': ev})
            print('BLIND', variant, seed, 'step', meta.get('step'), 'mean_group_mae', round(ev['mean_group_mae'], 6),
                  'zero', round(ev['mean_group_zero_baseline'], 6), 'rel', round(ev['rel_improvement_vs_zero_mean_groups'], 4),
                  {g['group']: round(g['mae_effective'], 6) for g in ev['groups']}, flush=True)
            del m; torch.cuda.empty_cache()
    # Zusammenfassung je Variante ueber Seeds (keine Modellauswahl auf Blind!)
    summ = {}
    for variant in ('V1', 'V2'):
        rr = [r for r in runs if r['variant'] == variant]
        summ[variant] = {'mean_group_mae_seed_mean': float(np.mean([r['blind']['mean_group_mae'] for r in rr])),
                         'mean_group_mae_seed_std': float(np.std([r['blind']['mean_group_mae'] for r in rr])),
                         'rel_improvement_seed_mean': float(np.mean([r['blind']['rel_improvement_vs_zero_mean_groups'] for r in rr])),
                         'per_group_mean': {g: float(np.mean([next(x['mae_effective'] for x in r['blind']['groups'] if x['group'] == g) for r in rr])) for g in bnames}}
    out = {'protocol': 'A64.22', 'blind_freeze_sha256': '7bf2d893d7c4f16d4f1301efec1d25891d76ffdead99f9642a68ea10fdf588d2',
           'blind_groups': bnames, 'note': 'Einmalige Evaluation der sechs Dev-selektierten Checkpoints; keine Anpassung anhand dieser Ergebnisse.',
           'runs': runs, 'summary_by_variant': summ, 'completed': time.strftime('%Y-%m-%d %H:%M:%S')}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('BLIND_EVAL_DONE', json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
