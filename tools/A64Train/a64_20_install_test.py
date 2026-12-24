import os, sys, time, json, subprocess, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'; OUT.mkdir(parents=True, exist_ok=True)
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_20'); RAW.mkdir(parents=True, exist_ok=True)
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
NEWNUM = '6580'; OLDDIR = Path(r'E:\pxplay\playnation')
IPA_NEW_RAW = OLDDIR / ('PlayNation-%s.ipa' % NEWNUM)
IPA_SIGNED = WORK / 'out' / ('PlayNation-%s-signed.ipa' % NEWNUM)
IPA_6572 = WORK / 'out' / 'PlayNation-6572-signed.ipa'
MEASURE_S = 300
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')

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
    if not pull('Library/Preferences/com.playnation.app.H73JD7H62N.plist', p): return None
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

def push_params(text, tag):
    pf = RAW / ('params_%s.txt' % tag); pf.write_text(text.rstrip('\n') + '\n', encoding='utf-8')
    r = run(['apps', 'push', BID, str(pf), 'Documents/params.txt', '--mobdev2-host', HOST], 60)
    return r.returncode

def sign(src, dst):
    r = subprocess.run([r'E:\playnation\zsign\zsign.exe', '-k', r'E:\playnation\signing.p12', '-p', 'playnation', '-m',
                        r'E:\playnation\profiles\playnation.mobileprovision', '-b', BID, '-o', str(dst), str(src)],
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:]

def install_ipa(ipa, tag):
    for a in range(4):
        r = run(['apps', 'install', str(ipa), '--mobdev2-host', HOST], 240)
        print('[install %s try %d] rc=%s' % (tag, a + 1, r.returncode), flush=True)
        if r.returncode == 0: return True
        time.sleep(3)
    return False

def launch():
    r = run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], 60)
    out = ((r.stdout or '') + (r.stderr or '')).strip()
    print('[launch]', out.splitlines()[-1] if out else '', flush=True); time.sleep(6)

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

TEST_PARAMS = [
    'px.a64Mode=1',
    'px.scalerMode=1',
    'px.floatMid=0',
    'px.hdrLinear=0',
    'px.a61Minimal=0',
    'px.tempScaler=0',
    'px.magicDenoiseOut=0',
    'px.refine=0',
    'px.detailAmt=0',
    'px.texSpatialEnabled=0',
    'px.texTemporalEnabled=0',
    'px.piperOnA46=0',
    'px.renderScaleAutoA42=0',
    'px.renderScalePctA41=100',
]
RESTORE_PARAMS = [
    'px.a64Mode=0',
    'px.hdrLinear=1',
    'px.floatMid=0',
    'px.a61Minimal=1',
    'px.tempScaler=1',
    'px.magicDenoiseOut=0.75',
    'px.refine=0.3',
    'px.detailAmt=0.3',
    'px.texSpatialEnabled=0',
    'px.texTemporalEnabled=0',
    'px.piperOnA46=0',
    'px.scalerMode=1',
    'px.renderScaleAutoA42=0',
    'px.renderScalePctA41=100',
]

res = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'new': NEWNUM, 'measure_s': MEASURE_S}
try:
    res['pre_version'] = ins(); print('[pre] version=%s' % res['pre_version'], flush=True)
    pl0 = prefs_raw('before'); (OUT / 'a64_20_prefs_before.plist').write_bytes((RAW / 'prefs_before.plist').read_bytes()) if pl0 else None
    rc, msg = sign(IPA_NEW_RAW, IPA_SIGNED); print('[sign %s] rc=%s %s' % (NEWNUM, rc, msg), flush=True)
    if rc != 0 or not IPA_SIGNED.exists(): raise RuntimeError('sign failed')
    run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
    if not install_ipa(IPA_SIGNED, NEWNUM): raise RuntimeError('install %s failed' % NEWNUM)
    time.sleep(2)
    ver = ins(); res['installed_version'] = ver; print('[installed] version=%s' % ver, flush=True)
    if ver != NEWNUM: raise RuntimeError('wrong version after install: %s' % ver)
    launch(); res['pid'] = pid(); print('[pid]', res['pid'], flush=True)
    d = ensure_stream(150)
    print('[stream after launch]', 'OK' if d else 'MISSING', flush=True)
    if not d: raise RuntimeError('stream not active')
    # Testkonfiguration setzen
    ok = False
    for attempt in range(6):
        push_params('\n'.join(TEST_PARAMS), 'test')
        time.sleep(3)
        pl = prefs_raw('t%d' % attempt)
        if pl and pl.get('px.a64Mode') in (True, 1) and pl.get('px.hdrLinear') in (False, 0) and pl.get('px.floatMid') in (False, 0) and pl.get('px.a61Minimal') in (False, 0) and pl.get('px.tempScaler') in (False, 0) and pl.get('px.magicDenoiseOut', 9) == 0 and pl.get('px.refine', 9) == 0:
            ok = True; break
        tap_vis(150, 700); time.sleep(2)
    print('[test prefs applied]', ok, flush=True); res['prefs_applied'] = ok
    if not ok: raise RuntimeError('test prefs not applied')
    # Warten auf a64 ready + erste angewendete Frames
    t0 = time.time(); last = None; ready = False
    while time.time() - t0 < 90:
        d = perf_raw('wait'); last = d or last
        a = (d or {}).get('a64') or {}
        if int(a.get('state', -1)) == 2 and int(a.get('applied', 0)) > 0:
            ready = True; break
        time.sleep(2)
    print('[a64 ready]', ready, json.dumps((last or {}).get('a64'), ensure_ascii=False), flush=True)
    res['a64_ready'] = ready; res['a64_first'] = (last or {}).get('a64')
    if not ready: raise RuntimeError('a64 not ready (state/applied)')
    time.sleep(6)
    # 5-Minuten-Messung: perf.json fortlaufend sampeln
    samples = []; t0 = time.time(); last_save = 0
    while time.time() - t0 < MEASURE_S:
        d = perf_raw('s')
        if d:
            a = d.get('a64') or {}
            rec = {'elapsed': round(time.time() - t0, 2), 't': d.get('t'),
                   'a64': a, 'rP50': d.get('rP50'), 'rP95': d.get('rP95'), 'rP99': d.get('rP99'), 'rMax': d.get('rMax'),
                   'uniqProc': d.get('uniqProc'), 'decFps': d.get('decFps'), 'thermal': d.get('thermal'), 'edrCur': d.get('edrCur'),
                   'memMB': d.get('memMB'), 'renderScalePct': d.get('renderScalePct'), 'scalerMode': d.get('scalerMode'),
                   'hdrLin': d.get('hdrLin'), 'linActive': d.get('linActive'), 'bright': d.get('bright')}
            samples.append(rec)
            if time.time() - last_save >= 15:
                last_save = time.time()
                print('[sample %5.0fs] state=%s applied=%s byBusy=%s byErr=%s nf=%s over33=%s totalP95=%s inferP95=%s bn=%s mem=%s rP50=%s uniq=%s thermal=%s' % (
                    rec['elapsed'], a.get('state'), a.get('applied'), a.get('bypassBusy'), a.get('bypassErr'), a.get('nonFiniteFrames'), a.get('over33_33'),
                    round(a.get('totalP95', -1), 2) if isinstance(a.get('totalP95'), (int, float)) else a.get('totalP95'),
                    round(a.get('inferP95', -1), 2) if isinstance(a.get('inferP95'), (int, float)) else a.get('inferP95'),
                    round(a.get('bypassBusy', 0) / max(1, a.get('applied', 0) + a.get('bypassBusy', 0) + a.get('bypassErr', 0)) * 100, 2),
                    round(rec['memMB'] or 0, 1), round(rec['rP50'] or 0, 2), round(rec['uniqProc'] or 0, 2), rec['thermal']), flush=True)
        time.sleep(2)
    (OUT / 'a64_20_perf_5min.jsonl').write_text('\n'.join(json.dumps(x) for x in samples), encoding='utf-8')
    lastd = perf_raw('end'); res['perf_end_a64'] = (lastd or {}).get('a64')
    res['perf_end_keys'] = {k: (lastd or {}).get(k) for k in ('rP50', 'rP95', 'uniqProc', 'decFps', 'thermal', 'edrCur', 'memMB', 'renderScalePct', 'scalerMode')}
    res['last_sample'] = samples[-1] if samples else None
    res['n_samples'] = len(samples)
    print('A64_20_RUN_DONE samples=%d last_a64=%s' % (len(samples), json.dumps(res['perf_end_a64'], ensure_ascii=False)), flush=True)
except Exception as e:
    import traceback; traceback.print_exc(); res['error'] = str(e)
finally:
    # Prefs zuruecksetzen solange 6580 installiert ist (kennt hdrLinear/floatMid/a64Mode)
    try:
        if ins() == NEWNUM:
            for _ in range(4):
                push_params('\n'.join(RESTORE_PARAMS), 'restore'); time.sleep(2.5)
                pl = prefs_raw('restored')
                if pl and pl.get('px.a64Mode') in (False, 0) and pl.get('px.hdrLinear') in (True, 1) and pl.get('px.a61Minimal') in (True, 1) and pl.get('px.tempScaler') in (True, 1) and abs((pl.get('px.magicDenoiseOut') or 0) - 0.75) < 1e-6 and abs((pl.get('px.refine') or 0) - 0.3) < 1e-6:
                    res['prefs_restored'] = True; break
            print('[restore prefs]', res.get('prefs_restored'), flush=True)
    except Exception as ex:
        print('[restore prefs err]', ex, flush=True)
    # 6572 wiederherstellen
    try:
        run(['developer', 'dvt', 'pkill', 'PlayNation', '--udid', UDID, '--remotepairing'], 60); time.sleep(2)
        if ins() != '6572':
            ok2 = install_ipa(IPA_6572, '6572')
            time.sleep(2)
        else:
            ok2 = True
        print('[restore 6572] installed=%s version=%s' % (ok2, ins()), flush=True)
        launch(); res['restored_version'] = ins()
        for w in range(10):
            d = perf_raw('after'); res['after_state'] = {k: (d or {}).get(k) for k in ('rP50', 'rP95', 'uniqProc', 'decFps', 'thermal', 'edrCur', 'scalerMode', 'renderScalePct')}
            if stream_ok(d): break
            tap_vis(150, 700); time.sleep(3)
        print('[after 6572]', json.dumps(res.get('after_state'), ensure_ascii=False), flush=True)
    except Exception as ex:
        print('[restore 6572 err]', ex, flush=True)
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'a64_20_run.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    print('A64_20_INSTALL_TEST_DONE', flush=True)
