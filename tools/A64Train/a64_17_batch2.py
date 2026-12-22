"""A64.17 robuster 5-Clip-Lauf (E..I, von ChatGPT freigegeben): SpatialExport einmal
installieren, je Clip Hash-Precheck (12 eindeutige Frames) VOR Export, dann Export /
A64.8-Pipeline / Materialisierung / F-Rohdaten loeschen; danach PlayNation 6572
einmal wiederherstellen. Kein Training, keine Gewichts-/Shipping-Aenderung."""
import os, sys, time, json, subprocess, shutil, hashlib
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
RAW = Path(r'C:\Users\Tt89\AppData\Local\Temp\opencode\a64_17'); RAW.mkdir(parents=True, exist_ok=True)
PAIRS = Path(r'F:\a64data\pairs'); DATA = Path(r'F:\a64data'); TS = DATA / 'raw' / 'dvb' / 'DVB_2160p50_HDR_with_2094-10_DM.ts'
UDID='00008103-000871D2020B001E'; BID='com.playnation.app.H73JD7H62N'; HOST='192.168.178.68'
FF=r'C:\Users\Tt89\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe'
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
CLIPS=[('E',1600),('F',1650),('G',1750),('H',1900),('I',2100)]
W,H=1920,1080; YB=W*H*2; FB=YB+2*(W//2)*(H//2)*2
def y_unique(p):
    data=Path(p).read_bytes(); n=len(data)//FB
    hs=[hashlib.sha256(data[k*FB:k*FB+YB]).hexdigest() for k in range(n)]
    return n, len(set(hs)), [h[:12] for h in hs]
def p3(c,t=90): return subprocess.run([sys.executable,'-m','pymobiledevice3']+c,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=t,env=env)
def pull(remote, local, t=180):
    local=Path(local)
    if local.exists(): local.unlink()
    try: p3(['apps','pull',BID,remote,str(local),'--mobdev2-host',HOST],t)
    except Exception: pass
    return local.exists() and local.stat().st_size>0
def push(local, remote, t=180):
    try: return p3(['apps','push',BID,str(local),remote,'--mobdev2-host',HOST],t).returncode
    except Exception: return -1
def restore_playnation():
    for nm in ('SpatialExport','PlayNation'):
        try: p3(['developer','dvt','pkill',nm,'--udid',UDID,'--remotepairing'],60)
        except Exception: pass
    time.sleep(2); ok=False
    for a in range(4):
        try:
            r=p3(['apps','install',str(WORK/'out'/'PlayNation-6572-signed.ipa'),'--mobdev2-host',HOST],220)
            print('[restore 6572]',a+1,r.returncode,flush=True)
            if r.returncode==0: ok=True; break
        except Exception as e: print('[restore timeout]',a+1,type(e).__name__,flush=True)
        time.sleep(3)
    if ok:
        time.sleep(2)
        try:
            r=p3(['developer','dvt','launch',BID,'--udid',UDID,'--remotepairing'],60)
            print('[relaunch 6572]',((r.stdout or '')+(r.stderr or '')).strip().splitlines()[-1:],flush=True)
        except Exception as e: print('[relaunch err]',e,flush=True)
    return ok
res={'started':time.strftime('%Y-%m-%d %H:%M:%S'),'clips':[]}
try:
    for nm in ('dvb_holdoutD','dvb_holdoutE','dvb_holdoutF','dvb_holdoutG','dvb_holdoutH','dvb_holdoutI'):
        d=PAIRS/nm
        if d.exists():
            for p in d.iterdir():
                if p.is_file() and p.name!='export_meta.json':
                    try: p.unlink()
                    except Exception: pass
    signed=WORK/'out'/'SpatialExport-signed.ipa'; unsigned=WORK/'out'/'SpatialExport-unsigned.ipa'
    r=subprocess.run([r'E:\playnation\zsign\zsign.exe','-k',r'E:\playnation\signing.p12','-p','playnation','-m',r'E:\playnation\profiles\playnation.mobileprovision','-b',BID,'-o',str(signed),str(unsigned)],capture_output=True,text=True)
    print('[zsign]',r.returncode,flush=True)
    try: p3(['developer','dvt','pkill','PlayNation','--udid',UDID,'--remotepairing'],60)
    except Exception: pass
    time.sleep(2); installed=False
    for a in range(4):
        try:
            ri=p3(['apps','install',str(signed),'--mobdev2-host',HOST],200); print('[install SpatialExport]',a+1,ri.returncode,flush=True)
            if ri.returncode==0: installed=True; break
        except Exception as e: print('[install export timeout]',a+1,type(e).__name__,flush=True)
        time.sleep(3)
    if not installed: raise RuntimeError('SpatialExport install failed')
    for name,start in CLIPS:
        end=start+11; d=PAIRS/('dvb_holdout'+name); d.mkdir(parents=True,exist_ok=True)
        print('=== CLIP',name,start,end,flush=True)
        src=d/'holdout12.hevc'; yuv=d/'stream60_comp.yuv'; ref=d/'ref2732_60.rgb'
        def clear_raw():
            for fn in ('src12.yuv','holdout12.hevc','stream60_comp.yuv','stream12_comp.yuv','ref2732_60.rgb','spatial_base_rgb10_60.bin'):
                q=d/fn
                if q.exists(): q.unlink()
        vfsel=f"select='between(n\\,{start}\\,{end})'"
        c_src=[FF,'-y','-v','error','-i',str(TS),'-vf',vfsel+',scale=1920:1080:flags=lanczos,format=yuv420p10le','-vsync','0','-frames:v','12','-f','rawvideo','-pix_fmt','yuv420p10le',str(d/'src12.yuv')]
        c_enc=[FF,'-y','-v','error','-f','rawvideo','-pix_fmt','yuv420p10le','-s','1920x1080','-r','50','-color_primaries','bt2020','-color_trc','smpte2084','-colorspace','bt2020nc','-color_range','tv','-i',str(d/'src12.yuv'),'-frames:v','12','-c:v','libx265','-preset','medium','-b:v','8960k','-x265-params','keyint=1850:min-keyint=1850:bframes=4:b-adapt=2:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:log-level=error','-pix_fmt','yuv420p10le',str(src)]
        c_dec=[FF,'-y','-v','error','-i',str(src),'-frames:v','12','-f','rawvideo','-pix_fmt','yuv420p10le',str(yuv)]
        c_ref=[FF,'-y','-v','error','-i',str(TS),'-vf',vfsel+',scale=out_color_matrix=bt2020:out_range=full:flags=lanczos,format=rgb48le,scale=2732:1537:flags=lanczos','-vsync','0','-frames:v','12','-f','rawvideo','-pix_fmt','rgb48le',str(ref)]
        try:
            pr=subprocess.run(c_src,capture_output=True,timeout=300); assert pr.returncode==0, pr.stderr[-300:]
            n,nu,hs=y_unique(d/'src12.yuv'); pre_src={'n':n,'unique':nu}
            print('[precheck]',name,'src',json.dumps(pre_src),flush=True)
            if n!=12 or nu!=12:
                res['clips'].append({'name':name,'start':start,'precheck_failed':True,'precheck_src':pre_src}); clear_raw(); continue
            pr=subprocess.run(c_enc,capture_output=True,timeout=300); assert pr.returncode==0, pr.stderr[-300:]
            pr=subprocess.run(c_dec,capture_output=True,timeout=300); assert pr.returncode==0, pr.stderr[-300:]
            n2,nu2,hs2=y_unique(yuv); pre_dec={'n':n2,'unique':nu2}
            print('[precheck]',name,'decoded',json.dumps(pre_dec),flush=True)
            if n2!=12 or nu2!=12:
                res['clips'].append({'name':name,'start':start,'precheck_failed':True,'precheck_src':pre_src,'precheck_dec':pre_dec}); clear_raw(); continue
            pr=subprocess.run(c_ref,capture_output=True,timeout=300); assert pr.returncode==0, pr.stderr[-300:]
            shutil.copyfile(yuv, d/'stream12_comp.yuv')
        except Exception as e:
            print('[prep err]',name,repr(e),flush=True); clear_raw(); raise
        # Export: App bleibt installiert; pkill -> push -> alte Outputs entfernen -> launch -> warten
        try: p3(['developer','dvt','pkill','SpatialExport','--udid',UDID,'--remotepairing'],60)
        except Exception: pass
        time.sleep(1)
        rc=push(yuv,'Documents/A64Stream60.yuv',120); print('[push]',name,rc,flush=True); assert rc==0
        for rem in ('Documents/a64_export_done.json','Documents/a64_export_progress.json','Documents/spatial_base_rgb10_60.bin'):
            try: p3(['apps','rm',BID,rem,'--mobdev2-host',HOST],60)
            except Exception: pass
        launch_t=time.time(); rl=p3(['developer','dvt','launch',BID,'--udid',UDID,'--remotepairing'],60)
        print('[launch export]',name,((rl.stdout or '')+(rl.stderr or '')).strip().splitlines()[-1:],flush=True)
        done=None
        for w in range(60):
            time.sleep(2); p=RAW/f'done_{name}.json'
            if pull('Documents/a64_export_done.json',p,45):
                try:
                    dd=json.loads(p.read_text(encoding='utf-8',errors='replace'))
                    if dd.get('done') and dd.get('t',0)>launch_t-1: done=dd; break
                except Exception: pass
        print('[done]',name,json.dumps({k:done.get(k) for k in ('ok','frame_count','bytes')} if done else None), 'selftest=' + str(bool(done and done.get('channel_selftest',{}).get('passed'))),flush=True)
        assert done and done.get('ok') and done.get('frame_count')==12 and done.get('bytes')==201556032 and done.get('channel_selftest',{}).get('passed'), 'export failed'
        outbin=d/'spatial_base_rgb10_60.bin'
        assert pull('Documents/spatial_base_rgb10_60.bin',outbin,240) and outbin.stat().st_size==201556032, 'pull failed'
        (d/'export_meta.json').write_text(json.dumps(done,indent=1),encoding='utf-8')
        # Pipeline + Materialisierung
        logp=OUT/f'a648_holdout{name}.log'
        pcmd=['wsl','-d','Ubuntu-A64','-u','root','-e','bash','-lc',f"cd /mnt/e/pxplay/work/pylux-repo && /root/venvs/a64/bin/python tools/A64Train/a648_pipeline.py --data-root /mnt/f/a64data/pairs/dvb_holdout{name} --repo-root /mnt/e/pxplay/work/pylux-repo --out-root /mnt/f/a64data/pipeline_runs --frames 12 --materialize-dir /mnt/e/pxplay/work/a64_materialized/dvb_holdout{name}"]
        pr=subprocess.run(pcmd,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
        logp.write_text((pr.stdout or '')+(pr.stderr or ''),encoding='utf-8')
        okp='PASS True frames 12' in (pr.stdout or '')
        print('[pipeline]',name,'ok='+str(okp),flush=True)
        res['clips'].append({'name':name,'start':start,'export':done,'pipeline_pass':okp})
        assert okp, 'pipeline validation failed'
        clear_raw()
        print('[cleanup]',name,'FfreeGB',round(shutil.disk_usage(DATA).free/1e9,2),flush=True)
finally:
    res['playnation_restored']=restore_playnation()
    res['finished']=time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT/'a64_17_batch2.json').write_text(json.dumps(res,indent=1,default=str),encoding='utf-8')
    print('A64_17_BATCH2_DONE',res.get('playnation_restored'),len(res.get('clips',[])),flush=True)
