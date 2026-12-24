import os,sys,json,subprocess,time
from pathlib import Path
env=dict(os.environ,PYTHONWARNINGS='ignore')
def run(c,t=60): return subprocess.run([sys.executable,'-m','pymobiledevice3']+c,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=t,env=env)
out=Path(r'E:\pxplay\work\out\a64\perf_live_diag.json')
if out.exists(): out.unlink()
run(['apps','pull','com.playnation.app.H73JD7H62N','Documents/perf.json',str(out),'--mobdev2-host','192.168.178.68'],90)
if not out.exists(): print('no perf'); sys.exit()
d=json.loads(out.read_text(encoding='utf-8'))
for k in sorted(d):
    if any(x in k.lower() for x in ('meta','sps','codec','fmt','hdr','fps','uniq','rP','tLog','scaler','thermal','edr')) and not isinstance(d[k],(list,dict)):
        print(k,'=',str(d[k])[:900])
print('KEYS', sorted(d.keys())[:80])
