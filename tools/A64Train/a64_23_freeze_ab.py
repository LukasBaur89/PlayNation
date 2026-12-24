import os, sys, time, json, subprocess, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_23_freeze'); RAW.mkdir(parents=True, exist_ok=True)
UDID = '00008103-000871D2020B001E'; BID = 'com.playnation.app.H73JD7H62N'; HOST = '192.168.178.68'
IPA_6582 = WORK / 'out' / 'PlayNation-6582-signed.ipa'; IPA_6572 = WORK / 'out' / 'PlayNation-6572-signed.ipa'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8')
RES = {'started': time.strftime('%Y-%m-%d %H:%M:%S')}
def run(c, t=120):
    try: return subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + c, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=t, env=env)
    except Exception as e:
        class R: pass
        r=R(); r.returncode=-99; r.stdout=''; r.stderr=str(e); return r
def pull(remote, local, t=60):
    local = Path(local)
    if local.exists(): local.unlink()
    run(['apps','pull',BID,remote,str(local),'--mobdev2-host',HOST],t); return local.exists()
def perf_raw(tag='now'):
    p = RAW/('perf_%s.json'%tag)
    if not pull('Documents/perf.json',p): return None
    for _ in range(6):
        try: return json.loads(p.read_text(encoding='utf-8',errors='replace'))
        except Exception: time.sleep(0.3)
    return None
def prefs_raw(tag='now'):
    p = RAW/('prefs_%s.plist'%tag)
    if not pull('Library/Preferences/%s.plist'%BID,p): return None
    try: return plistlib.loads(p.read_bytes())
    except Exception: return None
def ins():
    r = subprocess.run([sys.executable, str(WORK/'pn_state_mob.py')], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60, env=env)
    for line in reversed(((r.stdout or '')+(r.stderr or '')).splitlines()):
        line=line.strip()
        if line.startswith('{'):
            try: return str((json.loads(line).get('apps') or {}).get(BID,{}).get('version','?'))
            except Exception: pass
    return '?'
def push(pairs, tag, wait=2.5):
    pf=RAW/('params_%s.txt'%tag); pf.write_text('\n'.join(pairs)+'\n',encoding='utf-8')
    rc = run(['apps','push',BID,str(pf),'Documents/params.txt','--mobdev2-host',HOST],60).returncode
    time.sleep(wait); return rc
def install(ipa, tag):
    for a in range(4):
        r=run(['apps','install',str(ipa),'--mobdev2-host',HOST],240); print('[install %s %d] rc=%s'%(tag,a+1,r.returncode),flush=True)
        if r.returncode==0: return True
        time.sleep(3)
    return False
def launch():
    r=run(['developer','dvt','launch',BID,'--udid',UDID,'--remotepairing'],60); print('[launch]',((r.stdout or '')+(r.stderr or '')).strip().splitlines()[-1:] ,flush=True); time.sleep(7)
def tap_vis(px,py):
    rx=int(round(py/2048.0*65535.0)); ry=int(round((2732.0-px)/2732.0*65535.0))
    return run(['developer','core-device','universal-hid-service','session','--udid',UDID,'--remotepairing'],60).returncode==0
def ensure_stream(timeout_s=120):
    t0=time.time()
    while time.time()-t0<timeout_s:
        d=perf_raw('chk')
        if d and time.time()-(d.get('t') or 0)<12 and (d.get('rP50') or 0)>0 and (d.get('decFps') or 0)>1: return d
        # tap via hid with input
        try: subprocess.run([sys.executable,'-m','pymobiledevice3','developer','core-device','universal-hid-service','session','--udid',UDID,'--remotepairing'], input='tap %d %d\nsleep 1\n'%(int(round(700/2048.0*65535)),int(round((2732.0-150)/2732.0*65535))), capture_output=True, text=True, timeout=60, env=env)
        except Exception: pass
        time.sleep(4)
    return None
def shot(name):
    out=OUT/('shot_%s.png'%name)
    if out.exists(): out.unlink()
    r=run(['developer','dvt','screenshot',str(out),'--udid',UDID,'--remotepairing'],60)
    ok=out.exists() and out.stat().st_size>100000
    print('[shot %s] ok=%s size=%s'%(name,ok,out.stat().st_size if out.exists() else 0),flush=True)
    return str(out) if ok else None
TEST = ['px.a64Mode=1','px.scalerMode=1','px.floatMid=0','px.hdrLinear=0','px.a61Minimal=0','px.tempScaler=0','px.magicDenoiseOut=0','px.refine=0','px.detailAmt=0','px.texSpatialEnabled=0','px.texTemporalEnabled=0','px.piperOnA46=0','px.renderScaleAutoA42=0','px.renderScalePctA41=100']
RESTORE = ['px.a64Mode=0','px.hdrLinear=1','px.floatMid=0','px.a61Minimal=1','px.tempScaler=1','px.magicDenoiseOut=0.75','px.refine=0.3','px.detailAmt=0.3','px.texSpatialEnabled=0','px.texTemporalEnabled=0','px.piperOnA46=0','px.scalerMode=1','px.renderScaleAutoA42=0','px.renderScalePctA41=100','px.freeze=0']
def want_base(pl):
    return pl and pl.get('px.hdrLinear') in (False,0) and pl.get('px.floatMid') in (False,0) and pl.get('px.a61Minimal') in (False,0) and pl.get('px.tempScaler') in (False,0) and pl.get('px.magicDenoiseOut',9)==0 and pl.get('px.refine',9)==0
def wait_a64(min_applied=1, timeout=45):
    t0=time.time(); last=None
    while time.time()-t0<timeout:
        d=perf_raw('w'); last=d or last; a=(d or {}).get('a64') or {}
        if int(a.get('state',-1))==2 and int(a.get('applied',0))>=min_applied: return a
        time.sleep(2)
    return (last or {}).get('a64')
def apply_and_verify(pairs, tag, check, wait=3.0, tries=5):
    for i in range(tries):
        push(pairs, '%s_%d'%(tag,i), wait)
        pl=prefs_raw('%s_%d'%(tag,i))
        if pl and check(pl):
            print('[prefs %s ok attempt %d]'%(tag,i+1),flush=True); return True
        print('[prefs %s not yet %d]'%(tag,i+1), pl.get('px.a64Mode') if pl else None, pl.get('px.freeze') if pl else None,flush=True)
    return False
try:
    print('[start] version', ins(), flush=True)
    run(['developer','dvt','pkill','PlayNation','--udid',UDID,'--remotepairing'],60); time.sleep(2)
    if not install(IPA_6582,'6582'): raise RuntimeError('install 6582 failed')
    time.sleep(2); v=ins(); print('[installed]',v,flush=True); RES['installed']=v
    launch(); d=ensure_stream(150)
    if not d: raise RuntimeError('no stream after launch')
    print('[stream] ok rP50=%.2f uniq=%.2f'%(d.get('rP50',0),d.get('uniqProc',0)),flush=True)
    # enable A64 test prefs first (no freeze), wait ready
    if not apply_and_verify(TEST, 'test', lambda pl: want_base(pl) and pl.get('px.a64Mode') in (True,1) and pl.get('px.freeze') in (False,0)): raise RuntimeError('test prefs not applied')
    a=wait_a64(1,60); print('[a64 ready]', json.dumps(a),flush=True); RES['a64_ready']=a
    if not a or int(a.get('state',-1))!=2: raise RuntimeError('a64 not ready')
    # freeze source frame with A64 on
    if not apply_and_verify(TEST+['px.freeze=1'], 'freezeA_on', lambda pl: want_base(pl) and pl.get('px.a64Mode') in (True,1) and pl.get('px.freeze') in (True,1)): raise RuntimeError('freeze on failed')
    time.sleep(6)
    # check a64 still applied
    d=perf_raw('on'); RES['a64_on']= (d or {}).get('a64'); print('[freeze A64 on]', json.dumps(RES['a64_on']),flush=True)
    RES['shot_a64_on']=shot('freeze_a64_on')
    # turn A64 off while frozen (same frame through spatial path)
    if not apply_and_verify(TEST+['px.a64Mode=0','px.freeze=1'], 'freezeA_off', lambda pl: want_base(pl) and pl.get('px.a64Mode') in (False,0) and pl.get('px.freeze') in (True,1)): raise RuntimeError('freeze off failed')
    time.sleep(5)
    RES['shot_spatial']=shot('freeze_spatial')
    d=perf_raw('off'); RES['a64_off']= (d or {}).get('a64')
    # back on while frozen
    if not apply_and_verify(TEST+['px.a64Mode=1','px.freeze=1'], 'freezeA_on2', lambda pl: want_base(pl) and pl.get('px.a64Mode') in (True,1) and pl.get('px.freeze') in (True,1)): raise RuntimeError('freeze on2 failed')
    a2=wait_a64(1,60); print('[a64 ready2]', json.dumps(a2),flush=True); RES['a64_ready2']=a2
    time.sleep(6)
    RES['shot_a64_on2']=shot('freeze_a64_on2')
    d=perf_raw('on2'); RES['a64_on2']= (d or {}).get('a64')
    RES['done_main']=time.strftime('%Y-%m-%d %H:%M:%S')
except Exception as e:
    import traceback; traceback.print_exc(); RES['error']=str(e)
finally:
    try:
        apply_and_verify(RESTORE, 'restore', lambda pl: pl.get('px.a64Mode') in (False,0) and pl.get('px.hdrLinear') in (True,1) and pl.get('px.freeze') in (False,0), wait=2.5, tries=5)
    except Exception as ex: print('[restore prefs err]', ex, flush=True)
    try:
        run(['developer','dvt','pkill','PlayNation','--udid',UDID,'--remotepairing'],60); time.sleep(2)
        if ins()!='6572': install(IPA_6572,'6572'); time.sleep(2)
        launch(); d=ensure_stream(120)
        RES['restored_version']=ins(); RES['after_6572_stream']=bool(d); RES['after_6572_state']={k:d.get(k) for k in ('rP50','rP95','uniqProc','decFps','thermal','memMB','scalerMode','hdrLin')} if d else None
        print('[after 6572]', RES['restored_version'], RES['after_6572_stream'], json.dumps(RES['after_6572_state'],ensure_ascii=False),flush=True)
    except Exception as ex: print('[restore 6572 err]', ex, flush=True)
    RES['finished']=time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT/'a64_23_freeze_ab.json').write_text(json.dumps(RES,indent=1,ensure_ascii=False,default=str),encoding='utf-8')
    print('A64_23_FREEZE_AB_DONE',flush=True)

