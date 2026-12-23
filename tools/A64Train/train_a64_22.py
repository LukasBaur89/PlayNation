"""A64.22: kontrolliertes V1/V2-Training auf dem abgenommenen 14-Gruppen-Datensatz (A64.21c).
Protokoll: C=24, 128x128 Patches, Batch 8, Adam lr=1e-3 eps=1e-4, Grad-Clip 1.0,
Mixed Precision (FP32-Master + Adam, FP16-Autocast Forward, FP32-Loss, GradScaler),
3 gepaarte Seeds (20261221/22/23), identische Init der gemeinsamen Hidden+4 Residualkanaele
und identische Patch-Koordinaten/Frame-Reihenfolge V1/V2 je Seed, separate RNG fuer Init und
Sampling, kein Masken-Regularizer (nur L1 auf effektiver Korrektur), Dev-Eval alle 250 Steps
(Full-Frame 540x960 FP32, 4 Dev-Gruppen gleich gewichtet), max. 8000 Steps, Early-Stopping-
Patience 1000 Steps ohne Verbesserung. V1 = 5 Output-Kanaele (4 Residuum + Sigmoid-Maske),
V2 = 4 Output-Kanaele direkt (keine Maske). Kein CoreML/Shipping.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a64_model_v1 import A64ResidualV1, RES_SCALE as RES1
from a64_model_v2 import A64ResidualV2, RES_SCALE as RES2
assert RES1 == RES2 == 0.12
RES_SCALE = 0.12

IN_H, IN_W = 540, 960; IN_CH = 5; OUT_CH = 4; PATCH = 128; BATCH = 8
MAX_STEPS = 8000; EVAL_EVERY = 250; PATIENCE = 1000; LR = 1e-3; EPS = 1e-4; CLIP = 1.0
SEEDS = (20261221, 20261222, 20261223)
TRAIN_GROUPS = [
    ('netflix_sparks', '/mnt/e/pxplay/work/a64_materialized_new/netflix_sparks_6000'),
    ('netflix_meridian', '/mnt/e/pxplay/work/a64_materialized_new/netflix_meridian_11988'),
    ('netflix_chimera', '/mnt/e/pxplay/work/a64_materialized_new/netflix_chimera_500'),
    ('live_hdr_Bonfire', '/mnt/d/a64data/materialized_new/live_hdr_Bonfire_300'),
    ('live_hdr_Furniture', '/mnt/d/a64data/materialized_new/live_hdr_Furniture_326'),
    ('live_hdr_Daylight1', '/mnt/d/a64data/materialized_new/live_hdr_Daylight1_112'),
]
DEV_GROUPS = [
    ('netflix_nocturne', '/mnt/e/pxplay/work/a64_materialized_new/netflix_nocturne_4000_s4'),
    ('live_hdr_CourtYard', '/mnt/d/a64data/materialized_new/live_hdr_CourtYard_496'),
    ('live_hdr_Flowers', '/mnt/d/a64data/materialized_new/live_hdr_Flowers_484'),
    ('live_hdr_Chasing4', '/mnt/d/a64data/materialized_new/live_hdr_Chasing4_357'),
]
BLIND_GROUPS = [
    ('netflix_sollevante', '/mnt/e/pxplay/work/a64_materialized_new/netflix_sollevante_2160'),
    ('live_hdr_firework', '/mnt/d/a64data/materialized_new/live_hdr_firework_390'),
    ('live_hdr_football1', '/mnt/d/a64data/materialized_new/live_hdr_football1_455'),
    ('live_hdr_Porsche', '/mnt/d/a64data/materialized_new/live_hdr_Porsche_126'),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def init_seeds(seed: int):
    # Separate, reproducible RNG seeds fuer Initialisierung und Datensampling
    return {'init_seed': int(seed), 'mask_seed': int(seed) + 1000003, 'sample_seed': int(seed) + 2000003}


def make_initial_state(seed: int):
    """Frische Initialisierung: gemeinsame Hidden-Layer + 4 Residual-Ausgangskanaele aus init_seed;
    V1-Maskenkanal separat aus mask_seed. Kein Warmstart/alter Checkpoint."""
    s = init_seeds(seed)
    torch.manual_seed(s['init_seed'])
    base = A64ResidualV2()  # conv0..5 + 4-Kanal tail (Residuum)
    shared = {k: v.detach().clone() for k, v in base.state_dict().items()}
    torch.manual_seed(s['mask_seed'])
    mconv = nn.Conv2d(24, 1, 3, padding=1)  # Maskenkanal-Kopf (V1)
    mask_w = mconv.weight.detach().clone(); mask_b = mconv.bias.detach().clone()
    # Hashes (bitidentisch pruefbar)
    hshared = hashlib.sha256()
    for k in sorted(shared.keys()):
        hshared.update(k.encode()); hshared.update(shared[k].cpu().numpy().tobytes())
    hmask = hashlib.sha256(mask_w.cpu().numpy().tobytes() + mask_b.cpu().numpy().tobytes()).hexdigest()
    return shared, (mask_w, mask_b), {'init_shared_sha256': hshared.hexdigest(), 'mask_channel_sha256': hmask, 'rng_seeds': s}


def build_model(variant: str, shared, mask, seed_meta):
    if variant == 'V1':
        m = A64ResidualV1()
        sd = m.state_dict()
        for k in shared:
            if k == 'tail.weight':
                sd['tail.weight'][:4] = shared['tail.weight']
            elif k == 'tail.bias':
                sd['tail.bias'][:4] = shared['tail.bias']
            else:
                sd[k] = shared[k]
        sd['tail.weight'][4:5] = mask[0]; sd['tail.bias'][4:5] = mask[1]
        m.load_state_dict(sd)
    elif variant == 'V2':
        m = A64ResidualV2()
        m.load_state_dict(shared)
    else:
        raise ValueError(variant)
    m = m.float()
    return m


def model_state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def verify_paired_init(shared, mask, variant):
    """Prueft: gemeinsame Hidden + 4 Residualkanaele bitidentisch V1/V2; V1-Maske getrennt."""
    m1 = build_model('V1', shared, mask, None); m2 = build_model('V2', shared, mask, None)
    s1, s2 = m1.state_dict(), m2.state_dict()
    ok = True
    for k in s2:
        if k == 'tail.weight': ok = ok and bool(torch.equal(s1[k][:4], s2[k]))
        elif k == 'tail.bias': ok = ok and bool(torch.equal(s1[k][:4], s2[k]))
        else: ok = ok and bool(torch.equal(s1[k], s2[k]))
    return {'shared_hidden_and_residual_bitidentical': ok,
            'v1_state_sha256': model_state_hash(m1), 'v2_state_sha256': model_state_hash(m2),
            'mask_channel_sha256': None if mask is None else hashlib.sha256(mask[0].numpy().tobytes() + mask[1].numpy().tobytes()).hexdigest()}


def build_schedule(seed: int, steps: int = MAX_STEPS, batch: int = BATCH, patch: int = PATCH):
    """Deterministischer, clip-balancierter Sample-Plan (6 Clips exakt gleichgewichtet):
    pro Zyklus von 6 Samples eine zufaellige Permutation der 6 Clips; Frame 0..11, y 0..412, x 0..832.
    Unabhaengig vom Modell (identisch fuer V1 und V2 desselben Seeds)."""
    rng = np.random.default_rng(init_seeds(seed)['sample_seed'])
    total = steps * batch
    arr = np.empty((total, 4), dtype=np.int32)
    t = 0
    while t < total:
        perm = rng.permutation(len(TRAIN_GROUPS))
        for c in perm:
            if t >= total: break
            arr[t, 0] = int(c)
            arr[t, 1] = int(rng.integers(0, 12))
            arr[t, 2] = int(rng.integers(0, IN_H - patch + 1))
            arr[t, 3] = int(rng.integers(0, IN_W - patch + 1))
            t += 1
    sched = arr.reshape(steps, batch, 4)
    return sched, sha256_bytes(sched.tobytes())


def load_groups(groups, device):
    Xs, Ts, info = [], [], []
    for name, p in groups:
        p = Path(p); xs, ts = [], []
        for i in range(12):
            a = np.load(p / ('input_%03d.npy' % i)); b = np.load(p / ('target_%03d.npy' % i))
            assert a.shape == (5, 540, 960) and a.dtype == np.float16, (name, i, a.shape, a.dtype)
            assert b.shape == (4, 540, 960) and b.dtype == np.float16, (name, i, b.shape, b.dtype)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            xs.append(torch.from_numpy(a)); ts.append(torch.from_numpy(b))
        X = torch.stack(xs).to(device).contiguous(); T = torch.stack(ts).to(device).contiguous()
        Xs.append(X); Ts.append(T); info.append({'group': name, 'frames': 12})
    return Xs, Ts, info


def effective_from_output(o, variant):
    if variant == 'V1':
        res = torch.tanh(o[:, 0:4].float()) * RES_SCALE
        mask = torch.sigmoid(o[:, 4:5].float())
        return mask * res
    return o[:, 0:4].float()


@torch.no_grad()
def eval_groups(model, variant, Xs, Ts, names):
    """Full-Frame 540x960, FP32, alle 4 Kanaele. Pro Gruppe ueber 12 Frames mitteln,
    danach Gruppen gleich gewichten. Y_out = Y_spatial + delta_effective (Basis 540x960)."""
    was_training = model.training; model.eval()
    per_group = []
    for gname, X, T in zip(names, Xs, Ts):
        fm = []; zero_m = []; sq = []; mn = 1e9; mx = -1e9
        for i in range(12):
            x = X[i:i+1].float(); t = T[i:i+1].float()
            o = model(x)
            eff = effective_from_output(o, variant)
            assert eff.shape == t.shape
            d = (eff - t)
            fm.append(float(d.abs().mean().item())); zero_m.append(float(t.abs().mean().item()))
            sq.append(float((d * d).mean().item())); mn = min(mn, float(eff.min().item())); mx = max(mx, float(eff.max().item()))
        g_mae = float(np.mean(fm)); g_zero = float(np.mean(zero_m)); g_rmse = float(np.sqrt(np.mean(sq)))
        per_group.append({'group': gname, 'mae_effective': g_mae, 'mae_zero_baseline': g_zero,
                          'rmse_effective': g_rmse, 'rel_improvement_vs_zero': 1.0 - g_mae / max(1e-12, g_zero),
                          'worst_frame_mae': float(np.max(fm)), 'per_frame_mae': fm,
                          'effective_min': mn, 'effective_max': mx})
    mean_group_mae = float(np.mean([g['mae_effective'] for g in per_group]))
    mean_group_zero = float(np.mean([g['mae_zero_baseline'] for g in per_group]))
    mean_group_rmse = float(np.mean([g['rmse_effective'] for g in per_group]))
    all_frames = [v for g in per_group for v in g['per_frame_mae']]
    if was_training: model.train()
    return {'mean_group_mae': mean_group_mae, 'mean_group_zero_baseline': mean_group_zero,
            'mean_group_rmse': mean_group_rmse,
            'rel_improvement_vs_zero_mean_groups': 1.0 - mean_group_mae / max(1e-12, mean_group_zero),
            'mean_all_frames_mae': float(np.mean(all_frames)), 'worst_frame_mae': float(np.max(all_frames)),
            'groups': per_group, 'weighting': 'equal per dev group (4 groups each 12 frames), FP32 full 540x960'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=['V1', 'V2'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--max-steps', type=int, default=MAX_STEPS)
    ap.add_argument('--patience', type=int, default=PATIENCE)
    ap.add_argument('--eval-every', type=int, default=EVAL_EVERY)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    if a.smoke: a.max_steps = min(a.max_steps, 20); a.eval_every = 10
    assert torch.cuda.is_available(), 'CUDA unavailable'
    dev = torch.device('cuda')
    t_all = time.time()
    # --- Init & paarige Verifikation ---
    shared, mask, init_meta = make_initial_state(a.seed)
    pair_check = verify_paired_init(shared, mask, a.variant)
    assert pair_check['shared_hidden_and_residual_bitidentical'], 'shared init mismatch'
    model = build_model(a.variant, shared, mask, init_meta).to(dev)
    init_hash = model_state_hash(model)
    # --- Daten (nur Train + Dev; Blind bleibt bis Abschluss-Eval ungeladen) ---
    Xtr, Ttr, tr_info = load_groups(TRAIN_GROUPS, dev)
    Xtr = torch.stack(Xtr).reshape(len(TRAIN_GROUPS) * 12, 5, IN_H, IN_W)  # [clip*12+frame, C, H, W] fp16
    Ttr = torch.stack(Ttr).reshape(len(TRAIN_GROUPS) * 12, 4, IN_H, IN_W)
    Xd, Td, dev_info = load_groups(DEV_GROUPS, dev)
    dev_names = [d['group'] for d in dev_info]
    print('data train', tuple(Xtr.shape), tuple(Ttr.shape), 'dev', [tuple(x.shape) for x in Xd], 'cuda', torch.cuda.get_device_name(0), flush=True)
    sched, sched_hash = build_schedule(a.seed, a.max_steps, BATCH, PATCH)
    # Zusaetzliches Paar-Check: identische erste Samples (V1/V2)
    first_samples = sched[0].tolist()
    print('PAIR_INIT', json.dumps(pair_check), 'SCHEDULE_SHA256', sched_hash, 'first', first_samples, flush=True)
    # --- Optimizer / Scaler (FP32-Master) ---
    opt = torch.optim.Adam(model.parameters(), lr=LR, eps=EPS)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    eval0 = eval_groups(model, a.variant, Xd, Td, dev_names)
    print('EVAL step 0', json.dumps({k: eval0[k] for k in ('mean_group_mae', 'mean_group_zero_baseline', 'mean_group_rmse', 'rel_improvement_vs_zero_mean_groups', 'worst_frame_mae')}), flush=True)
    evals = [dict(step=0, **eval0)]
    best = {'mae': eval0['mean_group_mae'], 'step': 0, 'ckpt': None, 'sha256': None, 'metrics': eval0}
    def save_ckpt(step, metrics):
        p = outdir / ('A64Residual%s_s%d_best_dev.pt' % (a.variant, a.seed))
        tmp = p.with_suffix('.tmp')
        torch.save({'variant': a.variant, 'seed': a.seed, 'step': step, 'state_dict': {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                    'dev_mean_group_mae': metrics['mean_group_mae'], 'protocol': 'A64.22'}, tmp)
        os.replace(tmp, p)
        return p, sha256_file(p)
    bp, bsha = save_ckpt(0, eval0); best.update({'ckpt': str(bp), 'sha256': bsha})
    losses = []; step_ms = []; nonfinite = 0; stopped_reason = None
    model.train()
    for step in range(1, a.max_steps + 1):
        rows = sched[step - 1]
        xb = torch.stack([Xtr[int(c) * 12 + int(f), :, int(y):int(y) + PATCH, int(x):int(x) + PATCH] for c, f, y, x in rows]).contiguous()
        tb = torch.stack([Ttr[int(c) * 12 + int(f), :, int(y):int(y) + PATCH, int(x):int(x) + PATCH] for c, f, y, x in rows]).contiguous()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.cuda.amp.autocast(enabled=True):
            o = model(xb)
        eff = effective_from_output(o, a.variant)
        loss = F.l1_loss(eff, tb.float())
        if not bool(torch.isfinite(loss)):
            nonfinite += 1; print('NONFINITE step', step, flush=True); stopped_reason = 'nonfinite'; break
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP))
        scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); step_ms.append((time.time() - t0) * 1000.0)
        losses.append(float(loss.item()))
        if step % 100 == 0 or step == 1:
            print('step %d loss %.6f gn %.4f ms %.1f scale %.1f' % (step, float(loss.item()), gn, step_ms[-1], scaler.get_scale()), flush=True)
        if step % a.eval_every == 0 or step == a.max_steps:
            ev = eval_groups(model, a.variant, Xd, Td, dev_names)
            evals.append(dict(step=step, **ev))
            print('DEV_EVAL', json.dumps({'step': step, 'mean_group_mae': ev['mean_group_mae'], 'zero': ev['mean_group_zero_baseline'], 'rel': ev['rel_improvement_vs_zero_mean_groups'], 'worst': ev['worst_frame_mae'], 'group_mae': {g['group']: g['mae_effective'] for g in ev['groups']}}), flush=True)
            if ev['mean_group_mae'] < best['mae']:
                best = {'mae': ev['mean_group_mae'], 'step': step, 'ckpt': None, 'sha256': None, 'metrics': ev}
                bp, bsha = save_ckpt(step, ev); best.update({'ckpt': str(bp), 'sha256': bsha})
                print('NEW_BEST step', step, 'mae', ev['mean_group_mae'], flush=True)
            if step - best['step'] >= a.patience:
                stopped_reason = 'early_stopping_patience_%d' % a.patience; print('EARLY_STOP', step, 'best_step', best['step'], flush=True); break
            model.train()
    if stopped_reason is None: stopped_reason = 'max_steps'
    # final eval & summary
    sm = sorted(step_ms) or [0.0]
    cfg = {'protocol': 'A64.22', 'run': '%s_s%d' % (a.variant, a.seed), 'variant': a.variant, 'seed': a.seed,
           'architecture': {'V1': 'A64ResidualV1: 5 output channels = 4 residual (tanh*0.12) + sigmoid mask; effective=mask*res', 'V2': 'A64ResidualV2: 4 output channels direct residual (tanh*0.12); no mask'}[a.variant],
           'C': 24, 'patch': PATCH, 'batch': BATCH, 'optimizer': 'Adam', 'lr': LR, 'eps': EPS, 'grad_clip': CLIP,
           'loss': 'L1(effective, target); no mask regularizer', 'mixed_precision': 'FP32 master weights + Adam states, FP16 autocast forward, FP32 loss, GradScaler',
           'max_steps': a.max_steps, 'eval_every': a.eval_every, 'patience': a.patience, 'stopped_reason': stopped_reason,
           'train_groups': [g for g, _ in TRAIN_GROUPS], 'dev_groups': [g for g, _ in DEV_GROUPS], 'train_frames': 72, 'dev_frames': 48,
           'sampling': 'clip-balanced: per cycle of 6 samples a random permutation of 6 clips, frame 0..11 uniform, y 0..412, x 0..832; deterministic schedule independent of model',
           'schedule_sha256': sched_hash, 'schedule_first_samples': first_samples,
           'init': init_meta, 'init_pair_check': pair_check, 'model_init_state_sha256': init_hash,
           'checkpoint_best': best, 'evals': evals, 'step_ms_p50': round(sm[len(sm) // 2], 2), 'step_ms_p95': round(sm[int(0.95 * (len(sm) - 1))], 2),
           'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None, 'nonfinite_steps': nonfinite,
           'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
           'script_sha256': sha256_file(__file__), 'duration_s': round(time.time() - t_all, 1)}
    (outdir / ('run_%s_s%d.json' % (a.variant, a.seed))).write_text(json.dumps({'config': cfg, 'losses': losses}, indent=1), encoding='utf-8')
    print('A64_22_RUN_DONE', json.dumps({'run': cfg['run'], 'stopped_reason': stopped_reason, 'best_step': best['step'], 'best_dev_mean_group_mae': best['mae'],
                                           'best_ckpt': best['ckpt'], 'best_ckpt_sha256': best['sha256'], 'init_mae': eval0['mean_group_mae'], 'duration_s': cfg['duration_s']}), flush=True)


if __name__ == '__main__':
    main()
