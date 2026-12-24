import os, sys, time, json, subprocess, plistlib, shutil
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'; OUT.mkdir(parents=True, exist_ok=True)
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_23_preview'); RAW.mkdir(parents=True, exist_ok=True)
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
IPA_6582 = WORK / 'out' / 'PlayNation-6582-signed.ipa'
IPA_6572 = WORK / 'out' / 'PlayNation-6572-signed.ipa'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
RES = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'mode': '6582 patched-fallback from 6580+model', 'samples': {}}

def run(c, t=120, inp=None):
    try:
        return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env, input=inp)
    except Exception as ex:
        class R: pass
        r = R(); r.returncode = -99; r.stdout = ''; r.stderr = str(ex); return r

def pull(remote, local, t=60):
    local = Path(local)
    if local.exists(): local.unlink()
    run(['apps', 'pull', BID, remote, str(local), '--mobdev2-host', HOST], t)
    return local.exists()

def perf_raw(tag='now'):
    p = RAW / ('perf_%s.json' % tag)
    if not pull('Documents/perf.json', p): return None
    for _ in range(8):
        try: return json.loads(p.read_text(encoding='utf-8', errors='replace'))
        except Exception: time.sleep(0.3)
    return None

def prefs_raw(tag='now'):
    p = RAW / ('prefs_%s.plist' % tag)
    if not pull('Library/Preferences/%s.plist' % BID, p): return None
    try: return plistlib.loads(p.read_bytes())
    except Exception: return None

def state_json():
    r = subprocess.run([sys.executable, str(WORK / 'pn_state_mob.py')], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60, env=env)
    for line in reversed(((r.stdout or '') + (r.stderr or '')).splitlines()):
        line = line.strip()
        if line.startswith('{'):
            try: return json.loads(line)
            except Exception: pass
    return {}

def ins():
    st = state_json(); a = (st.get('apps') or {}).get(BID) or {}
    return str(a.get('version', '?'))

def pid():
    r = run(['developer', 'dvt', 'process-id-for-bundle-id', BID, '--udid', UDID, '--remotepairing'], 60)
    s = (r.stdout or r.stderr).strip(); return s.splitlines()[-1].strip() if s else '?'

def tap_vis(px, py):
    rx = int(round(py / 2048.0 * 65535.0)); ry = int(round((2732.0 - px) / 2732.0 * 65535.0))
    return run(['developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], 60, inp='tap %d %d\nsleep 1\n' % (rx, ry)).returncode == 0

def push_params(pairs, tag, wait=0.0):
    pf = RAW / ('params_%s.txt' % tag); pf.write_text('\n'.join(pairs) + '\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(pf), 'Documents/params.txt', '--mobdev2-host', HOST], 60)
    if wait: time.sleep(wait)
    return r.returncode

def install(ipa, tag):
    for a in range(4):
        r = run(['apps', 'install', str(ipa), '--mobdev2-host', HOST], 240)
        print('[install %s try %d] rc=%s' % (tag, a + 1, r.returncode), flush=True)
        if r.returncode == 0: return True
        time.sleep(3)
    return False

def launch():
    r = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    out = ((r.stdout or '') + (r.stderr or '')).strip()
    print('[launch]', out.splitlines()[-1] if out else '', flush=True); time.sleep(7)

def stream_ok(d):
    return bool(d and time.time() - (d.get('t') or 0) < 12 and (d.get('rP50') or 0) > 0 and (d.get('decFps') or 0) > 1)

def ensure_stream(timeout_s=150):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        d = perf_raw('chk')
        if stream_ok(d): return d
        tap_vis(150, 700); time.sleep(4)
        d = perf_raw('chk2')
        if stream_ok(d): return d
        time.sleep(3)
    return None

def screenshot(name):
    out = OUT / ('shot_%s.png' % name)
    if out.exists(): out.unlink()
    r = run(['developer', 'dvt', 'screenshot', str(out), '--udid', UDID, '--remotepairing'], 60)
    ok = out.exists() and out.stat().st_size > 100000
    print('[screenshot %s] rc=%s ok=%s size=%s' % (name, r.returncode, ok, out.stat().st_size if out.exists() else 0), flush=True)
    return str(out) if ok else None

def sample(tag, seconds, screenshot_names=None):
    recs = []; t0 = time.time(); last_print = 0; shots = []
    shot_at = set()
    if screenshot_names:
        n = len(screenshot_names)
        shot_at = {int((i + 0.5) * seconds / n): nm for i, nm in enumerate(screenshot_names)}
    while time.time() - t0 < seconds:
        el = time.time() - t0
        for at in list(shot_at.keys()):
            if el >= at:
                s = screenshot(shot_at.pop(at))
                if s: shots.append(s)
        d = perf_raw('s')
        if d and time.time() - d.get('t', 0) < 8:
            a = d.get('a64') or {}
            rec = {'el': round(el, 1), 't': d.get('t'), 'rP50': d.get('rP50'), 'rP95': d.get('rP95'), 'rP99': d.get('rP99'), 'rMax': d.get('rMax'),
                   'uniqProc': d.get('uniqProc'), 'uniqOff': d.get('uniqOffer'), 'decFps': d.get('decFps'), 'strictFps': d.get('strictFps'), 'lateFps': d.get('lateFps'),
                   'fsDrop': d.get('fsDrop'), 'slotSkip': d.get('slotSkip'), 'avDrop': d.get('avDrop'), 'noFrame': d.get('noFrame'),
                   'thermal': d.get('thermal'), 'memMB': d.get('memMB'), 'edrCur': d.get('edrCur'), 'renderScalePct': d.get('renderScalePct'),
                   'scalerMode': d.get('scalerMode'), 'hdrLin': d.get('hdrLin'), 'linActive': d.get('linActive'), 'bright': d.get('bright'),
                   'a64': a}
            recs.append(rec)
            if time.time() - last_print >= 12:
                last_print = time.time()
                print('[%s %5.0fs/%ds] rP50=%.2f rP95=%.2f rP99=%.2f max=%.2f uniq=%.2f dec=%.1f thermal=%s mem=%.0f a64(state=%s applied=%s bypassBusy=%s bypassErr=%s nf=%s totalP50=%s totalP95=%s totalP99=%s inferP95=%s)' % (
                    tag, el, seconds, rec['rP50'] or 0, rec['rP95'] or 0, rec['rP99'] or 0, rec['rMax'] or 0, rec['uniqProc'] or 0, rec['decFps'] or 0,
                    rec['thermal'], rec['memMB'] or 0, a.get('state'), a.get('applied'), a.get('bypassBusy'), a.get('bypassErr'), a.get('nonFiniteFrames'),
                    round(a.get('totalP50', -1), 2) if isinstance(a.get('totalP50'), (int, float)) else a.get('totalP50'),
                    round(a.get('totalP95', -1), 2) if isinstance(a.get('totalP95'), (int, float)) else a.get('totalP95'),
                    round(a.get('totalP99', -1), 2) if isinstance(a.get('totalP99'), (int, float)) else a.get('totalP99'),
                    round(a.get('inferP95', -1), 2) if isinstance(a.get('inferP95'), (int, float)) else a.get('inferP95')), flush=True)
        time.sleep(2)
    endd = perf_raw('end')
    (OUT / ('sample_%s.json' % tag)).write_text(json.dumps({'samples': recs, 'end': endd, 'shots': shots}, ensure_ascii=False, default=str), encoding='utf-8')
    if endd: (OUT / ('perf_%s_end.json' % tag)).write_text(json.dumps(endd, ensure_ascii=False, default=str), encoding='utf-8')
    return {'n': len(recs), 'shots': shots}

TEST_PARAMS = [
    'px.a64Mode=1', 'px.scalerMode=1', 'px.floatMid=0', 'px.hdrLinear=0', 'px.a61Minimal=0', 'px.tempScaler=0',
    'px.magicDenoiseOut=0', 'px.refine=0', 'px.detailAmt=0', 'px.texSpatialEnabled=0', 'px.texTemporalEnabled=0',
    'px.piperOnA46=0', 'px.renderScaleAutoA42=0', 'px.renderScalePctA41=100', 'px.freeze=0',
]
RESTORE_PARAMS = [
    'px.a64Mode=0', 'px.hdrLinear=1', 'px.floatMid=0', 'px.a61Minimal=1', 'px.tempScaler=1', 'px.magicDenoiseOut=0.75',
    'px.refine=0.3', 'px.detailAmt=0.3', 'px.texSpatialEnabled=0', 'px.texTemporalEnabled=0', 'px.texSpatialEnabledA17=0',
    'px.piperOnA46=0', 'px.scalerMode=1', 'px.renderScaleAutoA42=0', 'px.renderScalePctA41=100', 'px.freeze=0',
]

def prefs_apply(pairs, tag, want, tries=6, wait=3.0):
    for attempt in range(tries):
        rc = push_params(pairs, '%s_%d' % (tag, attempt), wait)
        pl = prefs_raw('%s_%d' % (tag, attempt))
        if pl and want(pl):
            print('[prefs %s applied] attempt=%d' % (tag, attempt + 1), flush=True)
            return True, pl
        print('[prefs %s] attempt=%d not yet (a64Mode=%s hdrLinear=%s freeze=%s)' % (tag, attempt + 1, pl.get('px.a64Mode') if pl else None, pl.get('px.hdrLinear') if pl else None, pl.get('px.freeze') if pl else None), flush=True)
        tap_vis(150, 700)
    return False, pl if 'pl' in locals() else None

def want_test(pl):
    return (pl.get('px.a64Mode') in (True, 1) and pl.get('px.hdrLinear') in (False, 0) and pl.get('px.floatMid') in (False, 0) and
            pl.get('px.a61Minimal') in (False, 0) and pl.get('px.tempScaler') in (False, 0) and pl.get('px.magicDenoiseOut', 9) == 0 and
            pl.get('px.refine', 9) == 0 and pl.get('px.freeze') in (False, 0))

def want_restore(pl):
    return (pl.get('px.a64Mode') in (False, 0) and pl.get('px.hdrLinear') in (True, 1) and pl.get('px.a61Minimal') in (True, 1) and
            pl.get('px.tempScaler') in (True, 1) and abs((pl.get('px.magicDenoiseOut') or 0) - 0.75) < 1e-6 and abs((pl.get('px.refine') or 0) - 0.3) < 1e-6 and pl.get('px.freeze') in (False, 0))

try:
    RES['pre_version'] = ins(); print('[start] installed version', RES['pre_version'], flush=True)
    if RES['pre_version'] != '6572':
        print('[warn] expected 6572 active before test, got', RES['pre_version'], flush=True)
    d0 = ensure_stream(60)
    RES['pre_stream'] = bool(d0)
    print('[6572 baseline] sampling 45s', flush=True)
    RES['samples']['6572_baseline'] = sample('6572_baseline', 45, ['6572_a', '6572_b'])
    pl_orig = prefs_raw('orig'); 
    if pl_orig: (OUT / 'prefs_before_test.plist').write_bytes((RAW / 'prefs_orig.plist').read_bytes())

    # --- install 6582 ---
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    if not install(IPA_6582, '6582'): raise RuntimeError('install 6582 failed')
    time.sleep(2)
    v = ins(); RES['installed_6582'] = v; print('[installed] version', v, flush=True)
    if v != '6582': raise RuntimeError('version after install %s' % v)
    launch()
    d = ensure_stream(150)
    RES['stream_6582_off'] = bool(d)
    if not d: raise RuntimeError('stream 6582 not active after launch')
    print('[6582 spatial flag-off baseline] sampling 45s', flush=True)
    RES['samples']['6582_off'] = sample('6582_off', 45, ['6582_off_a', '6582_off_b'])

    # --- enable A64 test params ---
    ok, pl = prefs_apply(TEST_PARAMS, 'test', want_test, tries=6, wait=3.0)
    RES['test_prefs_applied'] = ok
    if not ok: raise RuntimeError('test prefs not applied')
    t0 = time.time(); last = None; ready = False
    while time.time() - t0 < 90:
        d = perf_raw('wait'); last = d or last
        a = (d or {}).get('a64') or {}
        if int(a.get('state', -1)) == 2 and int(a.get('applied', 0)) > 0:
            ready = True; break
        time.sleep(2)
    RES['a64_ready'] = ready; RES['a64_first'] = (last or {}).get('a64')
    print('[a64 ready]', ready, json.dumps(RES['a64_first'], ensure_ascii=False), flush=True)
    if not ready: raise RuntimeError('a64 not ready: %s' % json.dumps(RES['a64_first'], ensure_ascii=False))
    time.sleep(3)
    print('[6582 A64 ON] sampling 120s', flush=True)
    RES['samples']['6582_a64'] = sample('6582_a64', 120, ['a64_live_a', 'a64_live_b', 'a64_live_c', 'a64_live_d'])

    # --- frozen same-frame visual A/B (source frozen, spatial vs A64 residual) ---
    okf, _ = prefs_apply(TEST_PARAMS + ['px.freeze=1'], 'freeze_on', lambda pl: want_test(pl) and pl.get('px.freeze') in (True, 1), tries=4, wait=3.0)
    RES['freeze_on'] = okf
    if okf:
        time.sleep(8)
        RES['freeze_a64_shot'] = screenshot('freeze_a64_on')
        # turn A64 off while frozen -> same frozen source through Spatial path
        okoff, _ = prefs_apply(TEST_PARAMS + ['px.a64Mode=0', 'px.freeze=1'], 'freeze_off', lambda pl: pl.get('px.a64Mode') in (False, 0) and pl.get('px.freeze') in (True, 1), tries=4, wait=3.0)
        RES['freeze_off'] = okoff
        if okoff:
            time.sleep(5)
            RES['freeze_spatial_shot'] = screenshot('freeze_spatial_off')
            # back on while still frozen
            okon, _ = prefs_apply(TEST_PARAMS + ['px.a64Mode=1', 'px.freeze=1'], 'freeze_on2', lambda pl: pl.get('px.a64Mode') in (True, 1) and pl.get('px.freeze') in (True, 1), tries=4, wait=3.0)
            RES['freeze_on2'] = okon
            if okon:
                time.sleep(10)
                RES['freeze_a64_on2_shot'] = screenshot('freeze_a64_on2')
    RES['finished_main'] = time.strftime('%Y-%m-%d %H:%M:%S')
except Exception as e:
    import traceback; traceback.print_exc(); RES['error'] = str(e)
finally:
    print('[finally] restoring prefs + 6572', flush=True)
    try:
        if ins() == '6582':
            okr, _ = prefs_apply(RESTORE_PARAMS, 'restore', want_restore, tries=5, wait=2.5)
            RES['prefs_restored'] = okr
            print('[restore prefs]', okr, flush=True)
    except Exception as ex:
        print('[restore prefs err]', ex, flush=True)
    try:
        run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
        if ins() != '6572':
            ok2 = install(IPA_6572, '6572')
            time.sleep(2)
        else:
            ok2 = True
        print('[restore 6572] installed=%s version=%s' % (ok2, ins()), flush=True)
        launch()
        RES['restored_version'] = ins()
        d = ensure_stream(120)
        RES['after_6572_stream'] = bool(d)
        if d:
            RES['after_6572_state'] = {k: d.get(k) for k in ('rP50', 'rP95', 'rP99', 'uniqProc', 'decFps', 'thermal', 'edrCur', 'memMB', 'scalerMode', 'renderScalePct', 'hdrLin')}
        print('[after 6572]', json.dumps(RES.get('after_6572_state'), ensure_ascii=False), 'stream', RES['after_6572_stream'], flush=True)
        pl = prefs_raw('final'); RES['final_prefs_check'] = {k: pl.get(k) for k in ('px.a64Mode', 'px.hdrLinear', 'px.a61Minimal', 'px.tempScaler', 'px.magicDenoiseOut', 'px.refine', 'px.freeze')} if pl else None
    except Exception as ex:
        print('[restore 6572 err]', ex, flush=True)
    RES['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'a64_23_preview_test.json').write_text(json.dumps(RES, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('A64_23_PREVIEW_TEST_DONE', flush=True)
