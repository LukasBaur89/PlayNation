import subprocess, sys, time, os
env = dict(os.environ, PYTHONWARNINGS='ignore', PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
UDID = '00008103-000871D2020B001E'; HOST = '192.168.178.68'; BID = 'com.playnation.app.H73JD7H62N'
def run(args, inp=None, t=120):
    try:
        r = subprocess.run([sys.executable, '-m', 'pymobiledevice3'] + args, input=inp, capture_output=True, text=True, timeout=t, env=env)
        return r.returncode, ((r.stdout or '') + (r.stderr or '')).strip()[-300:]
    except Exception as e:
        return 'TIMEOUT' if type(e).__name__ == 'TimeoutExpired' else 'ERR', type(e).__name__
for nm in ('SpatialExport', 'PlayNation'):
    print('pkill', nm, run(['developer', 'dvt', 'pkill', nm, '--udid', UDID, '--remotepairing'], t=60))
time.sleep(1)
print('wake', run(['developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], inp='tap 32768 32768\nsleep 1\ndrag 32768 64000 32768 20000 10 0.3\nsleep 1\n', t=60))
time.sleep(1)
ok = False
for a in range(4):
    rc, out = run(['apps', 'install', r'E:\pxplay\work\out\PlayNation-6572-signed.ipa', '--mobdev2-host', HOST], t=120)
    print('install 6572 try', a + 1, rc, out[-160:].replace('\n', ' '))
    if rc == 0: ok = True; break
    print('wake retry', run(['developer', 'core-device', 'universal-hid-service', 'session', '--udid', UDID, '--remotepairing'], inp='tap 32768 32768\nsleep 1\ndrag 32768 64000 32768 20000 10 0.3\nsleep 1\n', t=60))
if ok:
    time.sleep(2)
    print('launch', run(['developer', 'dvt', 'launch', BID, '--udid', UDID, '--remotepairing'], t=60))
print('RESTORE_OK', ok)
