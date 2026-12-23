import os, sys, time, json, subprocess
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
WORK=Path(r'E:\pxplay\work'); OUT=WORK/'out'/'a64'/'observe_live'; OUT.mkdir(parents=True, exist_ok=True)
RAW=Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_23_observe'); RAW.mkdir(parents=True, exist_ok=True)
UDID='00008103-000871D2020B001E'; BID='com.playnation.app.H73JD7H62N'; HOST='192.168.178.68'
env=dict(os.environ,PYTHONWARNINGS='ignore',PYTHONIOENCODING='utf-8')
def run(c,t=60):
    try: return subprocess.run([sys.executable,'-m','pymobiledevice3']+c,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=t,env=env)
    except Exception as e:
        class R: pass
        r=R(); r.returncode=-99; r.stdout=''; r.stderr=str(e); return r
def pull(remote,local):
    p=Path(local)
    if p.exists(): p.unlink()
    run(['apps','pull',BID,remote,str(p),'--mobdev2-host',HOST],60)
    return p.exists()
res={'started':time.strftime('%Y-%m-%d %H:%M:%S'),'samples':[]}
N=8; interval=5.0
for i in range(N):
    t=time.time()
    pf=RAW/f'perf_{i}.json'; pull('Documents/perf.json',pf)
    d=None
    if pf.exists():
        for _ in range(5):
            try: d=json.loads(pf.read_text(encoding='utf-8',errors='replace')); break
            except Exception: time.sleep(0.2)
    shot=OUT/f'live_{i:02d}.png'
    if shot.exists(): shot.unlink()
    r=run(['developer','dvt','screenshot',str(shot),'--udid',UDID,'--remotepairing'],60)
    rec={'i':i,'t_local':time.strftime('%H:%M:%S'),'shot_ok':shot.exists(),'shot_bytes':shot.stat().st_size if shot.exists() else 0}
    if d:
        a=d.get('a64') or {}
        rec.update({'perf_age':round(time.time()-(d.get('t') or 0),2),'rP50':d.get('rP50'),'rP95':d.get('rP95'),'rP99':d.get('rP99'),'rMax':d.get('rMax'),
                    'uniqProc':d.get('uniqProc'),'decFps':d.get('decFps'),'thermal':d.get('thermal'),'memMB':d.get('memMB'),
                    'scalerMode':d.get('scalerMode'),'hdrLin':d.get('hdrLin'),'a64_state':a.get('state'),'a64_applied':a.get('applied'),
                    'a64_bypassBusy':a.get('bypassBusy'),'a64_bypassErr':a.get('bypassErr'),'a64_nfFrames':a.get('nonFiniteFrames'),
                    'a64_totalP50':a.get('totalP50'),'a64_totalP95':a.get('totalP95'),'a64_totalP99':a.get('totalP99'),'a64_over33':a.get('over33_33'),'a64_n':a.get('n'),
                    'a64_inferP50':a.get('inferP50'),'a64_inferP95':a.get('inferP95')})
    res['samples'].append(rec)
    print(json.dumps(rec,ensure_ascii=False),flush=True)
    el=time.time()-t
    if el<interval: time.sleep(interval-el)
res['finished']=time.strftime('%Y-%m-%d %H:%M:%S')
(OUT/'observe_live.json').write_text(json.dumps(res,indent=1,ensure_ascii=False,default=str),encoding='utf-8')
print('OBSERVE_DONE',flush=True)
