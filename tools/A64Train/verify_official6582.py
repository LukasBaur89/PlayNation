import os, sys, time, json, subprocess, plistlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
WORK=Path(r'E:\pxplay\work'); OUT=WORK/'out'/'a64'
RAW=Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_23_official'); RAW.mkdir(parents=True, exist_ok=True)
UDID='00008103-000871D2020B001E'; BID='com.playnation.app.H73JD7H62N'; HOST='192.168.178.68'
IPA_6582=WORK/'out'/'PlayNation-6582-official-signed.ipa'; IPA_6572=WORK/'out'/'PlayNation-6572-signed.ipa'
env=dict(os.environ,PYTHONWARNINGS='ignore',PYTHONIOENCODING='utf-8')
RES={'started':time.strftime('%Y-%m-%d %H:%M:%S'),'ipa':str(IPA_6582)}
def run(c,t=120,inp=None):
    try: return subprocess.run([sys.executable,'-m','pymobiledevice3']+c,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=t,env=env,input=inp)
    except Exception as e:
        class R: pass
        r=R(); r.returncode=-99; r.stdout=''; r.stderr=str(e); return r
def pull(remote,local,t=60):
    local=Path(local)
    if local.exists(): local.unlink()
    run(['apps','pull',BID,remote,str(local),'--mobdev2-host',HOST],t); return local.exists()
def perf(tag='now'):
    p=RAW/('perf_%s.json'%tag)
    if not pull('Documents/perf.json',p): return None
    for _ in range(6):
        try: return json.loads(p.read_text(encoding='utf-8',errors='replace'))
        except Exception: time.sleep(0.3)
    return None
def prefs(tag='now'):
    p=RAW/('prefs_%s.plist'%tag)
    if not pull('Library/Preferences/%s.plist'%BID,p): return None
    try: return plistlib.loads(p.read_bytes())
    except Exception: return None
def ins():
    r=subprocess.run([sys.executable,str(WORK/'pn_state_mob.py')],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60,env=env)
    for line in reversed(((r.stdout or '')+(r.stderr or '')).splitlines()):
        line=line.strip()
        if line.startswith('{'):
            try: return str((json.loads(line).get('apps') or {}).get(BID,{}).get('version','?'))
            except Exception: pass
    return '?'
def push(pairs,tag,wait=2.5):
    pf=RAW/('params_%s.txt'%tag); pf.write_text('\n'.join(pairs)+'\n',encoding='utf-8')
    rc=run(['apps','push',BID,str(pf),'Documents/params.txt','--mobdev2-host',HOST],60).returncode; time.sleep(wait); return rc
def install(ipa,tag):
    for a in range(4):
        r=run(['apps','install',str(ipa),'--mobdev2-host',HOST],240); print('[install %s %d] rc=%s'%(tag,a+1,r.returncode),flush=True)
        if r.returncode==0: return True
        time.sleep(3)
    return False
def launch():
    r=run(['developer','dvt','launch',BID,'--udid',UDID,'--remotepairing'],60); print('[launch]',((r.stdout or '')+(r.stderr or '')).strip().splitlines()[-1:],flush=True); time.sleep(7)
def ensure_stream(timeout_s=120):
    t0=time.time()
    while time.time()-t0<timeout_s:
        d=perf('chk')
        if d and time.time()-(d.get('t') or 0)<12 and (d.get('rP50') or 0)>0 and (d.get('decFps') or 0)>1: return d
        run(['developer','core-device','universal-hid-service','session','--udid',UDID,'--remotepairing'],60,inp='tap %d %d\nsleep 1\n'%(int(round(700/2048.0*65535)),int(round((2732.0-150)/2732.0*65535))))
        time.sleep(4)
    return None
TEST=['px.a64Mode=1','px.scalerMode=1','px.floatMid=0','px.hdrLinear=0','px.a61Minimal=0','px.tempScaler=0','px.magicDenoiseOut=0','px.refine=0','px.detailAmt=0','px.texSpatialEnabled=0','px.texTemporalEnabled=0','px.piperOnA46=0','px.renderScaleAutoA42=0','px.renderScalePctA41=100','px.freeze=0']
RESTORE=['px.a64Mode=0','px.hdrLinear=1','px.floatMid=0','px.a61Minimal=1','px.tempScaler=1','px.magicDenoiseOut=0.75','px.refine=0.3','px.detailAmt=0.3','px.texSpatialEnabled=0','px.texTemporalEnabled=0','px.piperOnA46=0','px.scalerMode=1','px.renderScaleAutoA42=0','px.renderScalePctA41=100','px.freeze=0']
def want_test(pl): return pl and pl.get('px.a64Mode') in (True,1) and pl.get('px.hdrLinear') in (False,0) and pl.get('px.floatMid') in (False,0) and pl.get('px.a61Minimal') in (False,0) and pl.get('px.tempScaler') in (False,0) and pl.get('px.magicDenoiseOut',9)==0 and pl.get('px.refine',9)==0
def want_restore(pl): return pl and pl.get('px.a64Mode') in (False,0) and pl.get('px.hdrLinear') in (True,1) and pl.get('px.a61Minimal') in (True,1) and pl.get('px.tempScaler') in (True,1) and abs((pl.get('px.magicDenoiseOut') or 0)-0.75)<1e-6 and abs((pl.get('px.refine') or 0)-0.3)<1e-6 and pl.get('px.freeze') in (False,0)
try:
    RES['start_version']=ins(); print('[start] version',RES['start_version'],flush=True)
    run(['developer','dvt','pkill','PlayNation','--udid',UDID,'--remotepairing'],60); time.sleep(2)
    if not install(IPA_6582,'official6582'): raise RuntimeError('install failed')
    time.sleep(2); v=ins(); RES['installed']=v; print('[installed]',v,flush=True)
    if v!='6582': raise RuntimeError('version mismatch '+v)
    launch(); d=ensure_stream(120)
    if not d: raise RuntimeError('no stream')
    ok=False
    for i in range(4):
        push(TEST,'test_%d'%i,3.0); pl=prefs('t%d'%i)
        if want_test(pl): ok=True; break
    RES['test_prefs']=ok; print('[test prefs]',ok,flush=True)
    if not ok: raise RuntimeError('test prefs not applied')
    t0=time.time(); last=None; ready=False
    while time.time()-t0<30:
        d=perf('wait'); last=d or last; a=(d or {}).get('a64') or {}
        if int(a.get('state',-1))==2 and int(a.get('applied',0))>0:
            ready=True; time.sleep(5); d=perf('ready'); last=d or last; break
        time.sleep(1.5)
    a=(last or {}).get('a64') or {}
    RES['a64_ready']=ready; RES['a64']=a
    print('[a64]',ready,json.dumps(a,ensure_ascii=False),flush=True)
    if not ready: raise RuntimeError('a64 not ready')
    # tail file check (A64.20a diagnostic instrumentation should exist only in official CI build)
    tail=RAW/'a64_tail.bin'
    ok_tail=pull('Documents/a64_tail.bin',tail,120)
    RES['tail_pulled']=ok_tail; RES['tail_bytes']=tail.stat().st_size if tail.exists() else 0
    print('[tail]',ok_tail,RES['tail_bytes'],flush=True)
    # short perf sample 20s
    samples=[]; t0=time.time()
    while time.time()-t0<20:
        d=perf('s')
        if d and time.time()-(d.get('t') or 0)<8:
            samples.append({k:d.get(k) for k in ('rP50','rP95','rP99','uniqProc','decFps','thermal','memMB','scalerMode','hdrLin')} | {'a64':d.get('a64')})
        time.sleep(2)
    end=perf('end'); a2=(end or {}).get('a64') or {}
    RES['sample_n']=len(samples); RES['end_perf']={k:(end or {}).get(k) for k in ('rP50','rP95','rP99','uniqProc','decFps','thermal','memMB','scalerMode','hdrLin')}; RES['end_a64']=a2
    print('[end perf]',json.dumps(RES['end_perf'],ensure_ascii=False),flush=True)
    print('[end a64]',json.dumps(a2,ensure_ascii=False),flush=True)
    shot=OUT/'shot_official6582_a64.png'
    if shot.exists(): shot.unlink()
    r=run(['developer','dvt','screenshot',str(shot),'--udid',UDID,'--remotepairing'],60)
    RES['shot']=str(shot) if shot.exists() else None
    print('[shot]',r.returncode,shot.stat().st_size if shot.exists() else 0,flush=True)
except Exception as e:
    import traceback; traceback.print_exc(); RES['error']=str(e)
finally:
    try:
        ok=False
        for i in range(5):
            push(RESTORE,'restore_%d'%i,2.5); pl=prefs('r%d'%i)
            if want_restore(pl): ok=True; break
        RES['prefs_restored']=ok; print('[restore prefs]',ok,flush=True)
    except Exception as ex: print('[restore prefs err]',ex,flush=True)
    try:
        run(['developer','dvt','pkill','PlayNation','--udid',UDID,'--remotepairing'],60); time.sleep(2)
        if ins()!='6572':
            ok2=install(IPA_6572,'6572'); time.sleep(2)
        else: ok2=True
        launch(); d=ensure_stream(120); RES['restored_version']=ins(); RES['after_stream']=bool(d)
        RES['after_state']={k:d.get(k) for k in ('rP50','rP95','uniqProc','decFps','thermal','memMB','scalerMode','hdrLin')} if d else None
        print('[after 6572]',RES['restored_version'],RES['after_stream'],json.dumps(RES['after_state'],ensure_ascii=False),flush=True)
    except Exception as ex: print('[restore 6572 err]',ex,flush=True)
    RES['finished']=time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT/'a64_23_official6582_verify.json').write_text(json.dumps(RES,indent=1,ensure_ascii=False,default=str),encoding='utf-8')
    print('OFFICIAL6582_VERIFY_DONE',flush=True)
