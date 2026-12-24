import json, re, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, '/mnt/e/pxplay/work')
import iq003_train_sr as T

ROOT = Path('/mnt/f/a64data/iq003')
work = ROOT / 'sr'
log = (work / 'train.log').read_text()
history = []
for m in re.finditer(r'^EVAL (\{.*\})$', log, flags=re.M):
    try: history.append(json.loads(m.group(1)))
    except Exception: pass
steps = [int(m.group(1)) for m in re.finditer(r'^step (\d+) ', log, flags=re.M)]
steps_run = max(steps) if steps else (history[-1]['step'] if history else 0)
best_val = max(history, key=lambda h: h['psnr_gain']) if history else None
print('parsed history evals', len(history), 'steps_run(last logged step)', steps_run, 'best', best_val, flush=True)

model = T.RFDNLite(c=24, blocks=6).to(T.DEV)
sd = torch.load(work / 'rfdn_lite_best.pt', map_location=T.DEV)
model.load_state_dict(sd); model.eval()
params = sum(p.numel() for p in model.parameters())

mstop = re.search(r'^EARLY STOP.*$', log, flags=re.M)
early = mstop.group(0) if mstop else None
out = {'params': params, 'steps_run': steps_run, 'best_step': best_val['step'] if best_val else None,
       'best_val_psnr_gain': best_val['psnr_gain'] if best_val else None,
       'early_stop_line': early,
       'training_stopped_reason': (early if early else 'manual stop after eval at step 1500 (< 12000 max): validation PSNR gain negative at all evals (-0.046 dB @500, -0.061 @1000, -0.066 @1500) while HF error ratio only slowly fell (1.0004 -> 0.9896 -> 0.9779, i.e. 2.2% reduction vs 10% gate and +0.20 dB PSNR gate far away); GPU GTX1060 thermal-throttled to ~493-658 MHz at 91 C (~0.55-0.65 s/step, 12000 steps projected >2 h). Sampling aligned to full-frame reconstruction grid (fixed vs first archived run).'),
       'history': history, 'val_full': {}, 'test': {}, 'hud_test': {}, 'train_eval_subset': {}}

t0 = time.time()
ev, _ = T.eval_clip(model, T.VAL[0], list(range(T.FRAMES)), save_crops=6)
out['val_full'][T.VAL[0]] = ev
print('VAL_FULL', json.dumps(ev), flush=True)
for name in T.TEST:
    ev, _ = T.eval_clip(model, name, list(range(T.FRAMES)), save_crops=6)
    out['test'][name] = ev
    print('TEST', name, json.dumps(ev), flush=True)
for name in T.TEST:
    h = T.hud_test(model, name, frame=6)
    out['hud_test'][name] = h
    print('HUD', name, json.dumps(h), flush=True)
for name in T.TRAIN:
    ev, _ = T.eval_clip(model, name, [0, 3, 6, 9], save_crops=None)
    out['train_eval_subset'][name] = ev
    print('TRAIN_SUB', name, 'psnr_gain', round(ev['psnr_out'] - ev['psnr_base'], 4), 'hf_ratio', round(ev['hf_err_ratio'], 4), 'grad', round(ev['grad_out'], 3), 'conf', round(ev['conf_mean'], 3), flush=True)
(work / 'sr_results.json').write_text(json.dumps(out, indent=1))
print('EVAL_BEST_DONE elapsed', round(time.time() - t0, 1), flush=True)
