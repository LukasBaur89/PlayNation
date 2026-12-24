"""A64.23: V2-only Training auf erweitertem Datensatz (6 Gruppen x 60 Frames = 360 Trainingsframes;
4 Dev-Gruppen x 60 = 240 Dev-Frames; Blind unveraendert 4x12=48). Protokoll A64.23 (ChatGPT GO):
V2 ohne Maske, C=24, 128x128, Batch 8, Adam lr 1e-3 eps 1e-4, Grad-Clip 1.0, FP32-Master/FP16-Autocast/
FP32-Loss/GradScaler, L1 effektive Korrektur, kein Masken-Regularizer, Seeds 20261221/22/23, frische Init,
clip-balanciert (6 Gruppen gleich), Dev-Eval alle 250 Steps Vollbild 540x960 FP32, max 24000 Steps,
Patience 2000. Kein CoreML/Shipping."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a64_model_v2 import A64ResidualV2, RES_SCALE
IN_H, IN_W = 540, 960; PATCH = 128; BATCH = 8
MAX_STEPS = 24000; EVAL_EVERY = 250; PATIENCE = 2000; LR = 1e-3; EPS = 1e-4; CLIP = 1.0
SEEDS = (20261221, 20261222, 20261223)
DG = '/mnt/d/a64data/materialized23/'; CG = '/mnt/c/a64tmp/materialized23/'
TRAIN_GROUPS = [
    ('netflix_sparks', DG + 'a6423_netflix_sparks_60'), ('netflix_meridian', DG + 'a6423_netflix_meridian_60'), ('netflix_chimera', DG + 'a6423_netflix_chimera_60'),
    ('live_hdr_Bonfire', DG + 'a6423_live_hdr_Bonfire_60'), ('live_hdr_Furniture', DG + 'a6423_live_hdr_Furniture_60'), ('live_hdr_Daylight1', DG + 'a6423_live_hdr_Daylight1_60'),
]
DEV_GROUPS = [
    ('netflix_nocturne', CG + 'a6423_netflix_nocturne_60'), ('live_hdr_CourtYard', CG + 'a6423_live_hdr_CourtYard_60'),
    ('live_hdr_Flowers', CG + 'a6423_live_hdr_Flowers_60'), ('live_hdr_Chasing4', CG + 'a6423_live_hdr_Chasing4_60'),
]
BLIND_GROUPS = [
    ('netflix_sollevante', '/mnt/e/pxplay/work/a64_materialized_new/netflix_sollevante_2160'),
    ('live_hdr_firework', '/mnt/d/a64data/materialized_new/live_hdr_firework_390'),
    ('live_hdr_football1', '/mnt/d/a64data/materialized_new/live_hdr_football1_455'),
    ('live_hdr_Porsche', '/mnt/d/a64data/materialized_new/live_hdr_Porsche_126'),
]
N_FRAMES = 60


def sha256_bytes(b: bytes) -> str: return hashlib.sha256(b).hexdigest()
def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def init_seed(seed): return int(seed)
def sample_seed(seed): return int(seed) + 2000003


def make_init_v2(seed: int):
    torch.manual_seed(init_seed(seed))
    m = A64ResidualV2().float()
    return m, model_state_hash(m)


def model_state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def build_schedule(seed: int, steps: int = MAX_STEPS, batch: int = BATCH, patch: int = PATCH):
    rng = np.random.default_rng(sample_seed(seed))
    total = steps * batch; arr = np.empty((total, 4), dtype=np.int32); t = 0
    while t < total:
        perm = rng.permutation(len(TRAIN_GROUPS))
        for c in perm:
            if t >= total: break
            arr[t, 0] = int(c); arr[t, 1] = int(rng.integers(0, N_FRAMES))
            arr[t, 2] = int(rng.integers(0, IN_H - patch + 1)); arr[t, 3] = int(rng.integers(0, IN_W - patch + 1)); t += 1
    sched = arr.reshape(steps, batch, 4)
    return sched, sha256_bytes(sched.tobytes())


def load_groups(groups, device, n_frames=N_FRAMES):
    Xs, Ts, info = [], [], []
    for name, p in groups:
        p = Path(p); xs, ts = [], []
        for i in range(n_frames):
            a = np.load(p / ('input_%03d.npy' % i)); b = np.load(p / ('target_%03d.npy' % i))
            assert a.shape == (5, 540, 960) and a.dtype == np.float16, (name, i, a.shape, a.dtype)
            assert b.shape == (4, 540, 960) and b.dtype == np.float16, (name, i, b.shape, b.dtype)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            xs.append(torch.from_numpy(a)); ts.append(torch.from_numpy(b))
        Xs.append(torch.stack(xs).to(device).contiguous()); Ts.append(torch.stack(ts).to(device).contiguous()); info.append({'group': name, 'frames': n_frames})
    return Xs, Ts, info


@torch.no_grad()
def eval_groups(model, Xs_cpu, Ts_cpu, names, chunk=2, n_frames_per_group=None):
    """Full-Frame 540x960 FP32; pro Gruppe ueber alle Frames mitteln, dann Gruppen gleich gewichten."""
    dev = torch.device('cuda'); was_training = model.training; model.eval(); per_group = []
    for gname, X, T in zip(names, Xs_cpu, Ts_cpu):
        nf = X.shape[0] if n_frames_per_group is None else min(X.shape[0], n_frames_per_group)
        fm = []; zero_m = []; sq = []; mn = 1e9; mx = -1e9
        for s in range(0, nf, chunk):
            xb = X[s:s + chunk].float().to(dev); tb = T[s:s + chunk].float().to(dev)
            o = model(xb); eff = o[:, 0:4].float()
            assert eff.shape == tb.shape
            d = eff - tb
            fm.extend(d.abs().mean(dim=(1, 2, 3)).cpu().tolist()); zero_m.extend(tb.abs().mean(dim=(1, 2, 3)).cpu().tolist())
            sq.extend((d * d).mean(dim=(1, 2, 3)).cpu().tolist()); mn = min(mn, float(eff.min())); mx = max(mx, float(eff.max()))
            del xb, tb, o, eff, d
        g_mae = float(np.mean(fm)); g_zero = float(np.mean(zero_m)); g_rmse = float(np.sqrt(np.mean(sq)))
        per_group.append({'group': gname, 'frames': nf, 'mae_effective': g_mae, 'mae_zero_baseline': g_zero, 'rmse_effective': g_rmse,
                          'rel_improvement_vs_zero': 1.0 - g_mae / max(1e-12, g_zero), 'worst_frame_mae': float(np.max(fm)), 'per_frame_mae': fm,
                          'effective_min': mn, 'effective_max': mx})
    mg = float(np.mean([g['mae_effective'] for g in per_group])); mz = float(np.mean([g['mae_zero_baseline'] for g in per_group]))
    mr = float(np.mean([g['rmse_effective'] for g in per_group])); allf = [v for g in per_group for v in g['per_frame_mae']]
    if was_training: model.train()
    torch.cuda.empty_cache()
    return {'mean_group_mae': mg, 'mean_group_zero_baseline': mz, 'mean_group_rmse': mr,
            'rel_improvement_vs_zero_mean_groups': 1.0 - mg / max(1e-12, mz), 'mean_all_frames_mae': float(np.mean(allf)), 'worst_frame_mae': float(np.max(allf)),
            'groups': per_group, 'weighting': 'equal per dev group (each group mean over its frames), FP32 full 540x960'}


@torch.no_grad()
def eval_groups_paths(model, dev_groups, chunk=2, n_frames=60):
    """Dev-Eval direkt von Disk (np.load pro Chunk) -> minimaler RAM; FP32 full 540x960."""
    dev = torch.device('cuda'); was_training = model.training; model.eval(); per_group = []
    for gname, gp in dev_groups:
        p = Path(gp); fm = []; zero_m = []; sq = []; mn = 1e9; mx = -1e9
        for s in range(0, n_frames, chunk):
            xs = [np.load(p / ('input_%03d.npy' % i)) for i in range(s, min(s + chunk, n_frames))]
            ts = [np.load(p / ('target_%03d.npy' % i)) for i in range(s, min(s + chunk, n_frames))]
            xb = torch.from_numpy(np.stack(xs)).float().to(dev); tb = torch.from_numpy(np.stack(ts)).float().to(dev)
            o = model(xb); eff = o[:, 0:4].float(); d = eff - tb
            fm.extend(d.abs().mean(dim=(1, 2, 3)).cpu().tolist()); zero_m.extend(tb.abs().mean(dim=(1, 2, 3)).cpu().tolist())
            sq.extend((d * d).mean(dim=(1, 2, 3)).cpu().tolist()); mn = min(mn, float(eff.min())); mx = max(mx, float(eff.max()))
            del xb, tb, o, eff, d
        g_mae = float(np.mean(fm)); g_zero = float(np.mean(zero_m)); g_rmse = float(np.sqrt(np.mean(sq)))
        per_group.append({'group': gname, 'frames': n_frames, 'mae_effective': g_mae, 'mae_zero_baseline': g_zero, 'rmse_effective': g_rmse,
                          'rel_improvement_vs_zero': 1.0 - g_mae / max(1e-12, g_zero), 'worst_frame_mae': float(np.max(fm)), 'per_frame_mae': fm,
                          'effective_min': mn, 'effective_max': mx})
    mg = float(np.mean([g['mae_effective'] for g in per_group])); mz = float(np.mean([g['mae_zero_baseline'] for g in per_group])); mr = float(np.mean([g['rmse_effective'] for g in per_group]))
    allf = [v for g in per_group for v in g['per_frame_mae']]
    if was_training: model.train()
    torch.cuda.empty_cache()
    return {'mean_group_mae': mg, 'mean_group_zero_baseline': mz, 'mean_group_rmse': mr,
            'rel_improvement_vs_zero_mean_groups': 1.0 - mg / max(1e-12, mz), 'mean_all_frames_mae': float(np.mean(allf)), 'worst_frame_mae': float(np.max(allf)),
            'groups': per_group, 'weighting': 'equal per dev group (each group mean over its frames), FP32 full 540x960'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='V2', choices=['V2'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--max-steps', type=int, default=MAX_STEPS); ap.add_argument('--patience', type=int, default=PATIENCE)
    ap.add_argument('--eval-every', type=int, default=EVAL_EVERY); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.smoke: a.max_steps = min(a.max_steps, 10); a.eval_every = 5
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(); dev = torch.device('cuda'); t_all = time.time()
    model, init_hash = make_init_v2(a.seed); model = model.to(dev)
    # Train direkt in vorallokierten GPU-Tensor (fp16, kein Duplikat-Peak); Dev auf CPU-RAM (fp16)
    Xtr = torch.empty((len(TRAIN_GROUPS) * N_FRAMES, 5, IN_H, IN_W), dtype=torch.float16, device=dev)
    Ttr = torch.empty((len(TRAIN_GROUPS) * N_FRAMES, 4, IN_H, IN_W), dtype=torch.float16, device=dev)
    for gi, (gname, gp) in enumerate(TRAIN_GROUPS):
        for i in range(N_FRAMES):
            im = np.load(Path(gp) / ('input_%03d.npy' % i)); tm = np.load(Path(gp) / ('target_%03d.npy' % i))
            assert im.shape == (5, IN_H, IN_W) and tm.shape == (4, IN_H, IN_W) and im.dtype == np.float16 and tm.dtype == np.float16 and np.isfinite(im).all() and np.isfinite(tm).all()
            Xtr[gi * N_FRAMES + i].copy_(torch.from_numpy(im)); Ttr[gi * N_FRAMES + i].copy_(torch.from_numpy(tm))
    torch.cuda.empty_cache()
    Xd, Td, dev_info = load_groups(DEV_GROUPS, 'cpu', N_FRAMES); dev_names = [d['group'] for d in dev_info]
    print('data train', tuple(Xtr.shape), 'dev', [tuple(x.shape) for x in Xd], 'tradev_cpu', 'cuda', torch.cuda.get_device_name(0), flush=True)
    sched, sched_hash = build_schedule(a.seed, a.max_steps, BATCH, PATCH)
    print('INIT', json.dumps({'variant': 'V2', 'seed': a.seed, 'init_seed': init_seed(a.seed), 'sample_seed': sample_seed(a.seed), 'init_state_sha256': init_hash,
                              'schedule_sha256': sched_hash, 'first_samples': sched[0].tolist()}), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR, eps=EPS)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    eval0 = eval_groups(model, Xd, Td, dev_names, chunk=2)
    print('EVAL step 0', json.dumps({k: eval0[k] for k in ('mean_group_mae', 'mean_group_zero_baseline', 'mean_group_rmse', 'rel_improvement_vs_zero_mean_groups', 'worst_frame_mae')}), flush=True)
    evals = [dict(step=0, **eval0)]
    best = {'mae': eval0['mean_group_mae'], 'step': 0, 'ckpt': None, 'sha256': None, 'metrics': eval0}
    def save_ckpt(step, metrics):
        p = outdir / ('A64ResidualV2_s%d_best_dev.pt' % a.seed); tmp = p.with_suffix('.tmp')
        torch.save({'variant': 'V2', 'seed': a.seed, 'step': step, 'state_dict': {k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                    'dev_mean_group_mae': metrics['mean_group_mae'], 'protocol': 'A64.23'}, tmp)
        os.replace(tmp, p); return p, sha256_file(p)
    bp, bsha = save_ckpt(0, eval0); best.update({'ckpt': str(bp), 'sha256': bsha})
    losses = []; step_ms = []; nonfinite = 0; stopped_reason = None; model.train()
    for step in range(1, a.max_steps + 1):
        rows = sched[step - 1]
        xb = torch.stack([Xtr[int(c) * N_FRAMES + int(f), :, int(y):int(y) + PATCH, int(x):int(x) + PATCH] for c, f, y, x in rows]).to(dev).contiguous()
        tb = torch.stack([Ttr[int(c) * N_FRAMES + int(f), :, int(y):int(y) + PATCH, int(x):int(x) + PATCH] for c, f, y, x in rows]).to(dev).contiguous()
        opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); t0 = time.time()
        with torch.amp.autocast('cuda', enabled=True):
            o = model(xb)
        eff = o[:, 0:4].float(); loss = F.l1_loss(eff, tb.float())
        if not bool(torch.isfinite(loss)):
            nonfinite += 1; print('NONFINITE step', step, flush=True); stopped_reason = 'nonfinite'; break
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP))
        scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); step_ms.append((time.time() - t0) * 1000.0); losses.append(float(loss.item()))
        if step % 500 == 0 or step == 1:
            print('step %d loss %.6f gn %.4f ms %.1f scale %.1f' % (step, float(loss.item()), gn, step_ms[-1], scaler.get_scale()), flush=True)
        if step % a.eval_every == 0 or step == a.max_steps:
            ev = eval_groups(model, Xd, Td, dev_names, chunk=2)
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
    sm = sorted(step_ms) or [0.0]
    cfg = {'protocol': 'A64.23', 'run': 'V2_s%d' % a.seed, 'variant': 'V2', 'seed': a.seed,
           'architecture': 'A64ResidualV2: 4 output channels direct residual (tanh*0.12); no mask',
           'C': 24, 'patch': PATCH, 'batch': BATCH, 'optimizer': 'Adam', 'lr': LR, 'eps': EPS, 'grad_clip': CLIP,
           'loss': 'L1(effective, target); no mask regularizer', 'mixed_precision': 'FP32 master weights + Adam states, FP16 autocast forward, FP32 loss, GradScaler',
           'max_steps': a.max_steps, 'eval_every': a.eval_every, 'patience': a.patience, 'stopped_reason': stopped_reason,
           'train_groups': [g for g, _ in TRAIN_GROUPS], 'dev_groups': [g for g, _ in DEV_GROUPS], 'train_frames': 360, 'dev_frames': 240,
           'sampling': 'clip-balanced: per cycle of 6 samples random permutation of 6 clips, frame 0..59 uniform, y 0..412, x 0..832; deterministic schedule independent of model',
           'schedule_sha256': sched_hash, 'schedule_first_samples': sched[0].tolist(), 'init_state_sha256': init_hash, 'init_seed': init_seed(a.seed), 'sample_seed': sample_seed(a.seed),
           'checkpoint_best': best, 'evals': evals, 'step_ms_p50': round(sm[len(sm) // 2], 2), 'step_ms_p95': round(sm[int(0.95 * (len(sm) - 1))], 2),
           'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None, 'nonfinite_steps': nonfinite,
           'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': sys.version.split()[0],
           'script_sha256': sha256_file(__file__), 'duration_s': round(time.time() - t_all, 1)}
    (outdir / ('run_V2_s%d.json' % a.seed)).write_text(json.dumps({'config': cfg, 'losses': losses}, indent=1), encoding='utf-8')
    print('A64_23_RUN_DONE', json.dumps({'run': cfg['run'], 'stopped_reason': stopped_reason, 'best_step': best['step'], 'best_dev_mean_group_mae': best['mae'], 'init_mae': eval0['mean_group_mae'], 'best_ckpt_sha256': best['sha256'], 'duration_s': cfg['duration_s']}), flush=True)


if __name__ == '__main__':
    main()
