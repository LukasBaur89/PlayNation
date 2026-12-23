import subprocess, json, sys, time, os, shutil
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
plan = json.loads((WORK / 'a64_23_plan.json').read_text(encoding='utf-8'))
plane = {g['group']: g for g in plan}
def run(cmd, t=1800):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout or '')[-1200:], (r.stderr or '')[-600:]
for gname in sys.argv[1:]:
    g = plane[gname]
    name = gname.split('_')[-1]
    role = g['split_role']; clip = g['clip']
    resj = OUT / ('a64_23_%s_run.json' % clip)
    if resj.exists():
        try:
            if json.loads(resj.read_text(encoding='utf-8')).get('pipeline_pass') is True:
                print('already PASS', clip, flush=True); continue
        except Exception: pass
    print('=== LIVE23 GROUP', gname, role, clip, flush=True)
    rc, so, se = run(['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc', '/root/venvs/a64/bin/python /mnt/e/pxplay/work/live_extract_60combo.py %s' % name], 900)
    if rc != 0: print('EXTRACT_FAIL', gname, rc, so[-500:], se[-300:], flush=True); continue
    src = Path(g['src_rgb'])
    if role == 'dev':
        dst = Path(r'C:\a64tmp\a6423') / ('%s_combo.rgb' % name); dst.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            if dst.exists(): dst.unlink()
            shutil.move(str(src), str(dst))
        src = dst
    print('src', src, src.stat().st_size if src.exists() else -1, 'C free', round(shutil.disk_usage('C:/').free / 1e9, 2), 'D free', round(shutil.disk_usage('D:/').free / 1e9, 2), flush=True)
    cmd = [sys.executable, '-u', str(WORK / 'a64_23_materialize.py'), '--group', gname, '--clip', clip, '--src', str(src), '--inw', str(g['inw']), '--inh', str(g['inh']), '--fps', g['fps'], '--start', str(g['start']), '--tmp-root', r'D:\a64data\tmp_regen', '--mat-root', g['matroot'], '--source-json', g['source_json'], '--delete-src']
    if g['crop']: cmd += ['--crop', g['crop']]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
        (OUT / ('a64_23_%s.stdout.log' % clip)).write_text((r.stdout or '') + (r.stderr or ''), encoding='utf-8')
        print('mat rc', r.returncode, 'dur %.0fs' % (time.time() - t0), ((r.stdout or '') + (r.stderr or ''))[-700:].replace('\n', ' | '), flush=True)
    except Exception as e:
        print('MAT_EXC', gname, type(e).__name__, flush=True)
    # device check
    rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60)
    if '"6572"' not in so:
        print('device not 6572 -> restore_now', flush=True)
        run([sys.executable, str(WORK / 'restore_now.py')], 400)
        rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60)
        print('after restore:', so[-200:], flush=True)
    try: print('RESULT', clip, json.loads(resj.read_text(encoding='utf-8')).get('pipeline_pass'), flush=True)
    except Exception as e: print('NO_RESULT', e, flush=True)
print('LIVE23_DRIVER_DONE', flush=True)
