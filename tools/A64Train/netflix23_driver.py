import subprocess, json, sys, time, shutil, os
from pathlib import Path
WORK = Path(r'E:\pxplay\work'); OUT = WORK / 'out' / 'a64'
plan = {g['group']: g for g in json.loads((WORK / 'a64_23_plan.json').read_text(encoding='utf-8'))}
def run(cmd, t=2400):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t)
    return r.returncode, (r.stdout or '')[-1500:], (r.stderr or '')[-800:]
for gname in sys.argv[1:]:
    g = plan[gname]; clip = g['clip']; resj = OUT / ('a64_23_%s_run.json' % clip)
    if resj.exists():
        try:
            if json.loads(resj.read_text(encoding='utf-8')).get('pipeline_pass') is True:
                print('already PASS', gname, flush=True); continue
        except Exception: pass
    print('=== NETFLIX23 GROUP', gname, g['split_role'], clip, flush=True)
    # 1) raw download (except existing window already on F)
    rc, so, se = run([sys.executable, '-u', str(WORK / 'dl_netflix23.py'), gname], 1800)
    print('dl rc', rc, so[-200:].replace('\n', ' '), flush=True)
    if rc != 0: print('DL_FAILED', gname, se[-300:], flush=True); continue
    # 2) build combo
    rc, so, se = run(['wsl', '-d', 'Ubuntu-A64', '-u', 'root', '-e', 'bash', '-lc', '/root/venvs/a64/bin/python -u /mnt/e/pxplay/work/build_netflix_combo23.py %s' % gname], 1800)
    print('build rc', rc, so[-400:].replace('\n', ' | '), flush=True)
    if rc != 0: print('BUILD_FAILED', gname, se[-300:], flush=True); continue
    # 3) delete raw dir to free space
    shutil.rmtree(Path(r'D:\a64tmp\raw23') / gname, ignore_errors=True)
    src = Path(g['src_rgb']); print('src', src, src.stat().st_size if src.exists() else -1, 'D free', round(shutil.disk_usage('D:/').free / 1e9, 2), flush=True)
    # 4) materialize
    cmd = [sys.executable, '-u', str(WORK / 'a64_23_materialize.py'), '--group', gname, '--clip', clip, '--src', str(src), '--inw', str(g['inw']), '--inh', str(g['inh']), '--fps', g['fps'], '--start', str(g['start']), '--tmp-root', r'D:\a64data\tmp_regen', '--mat-root', g['matroot'], '--source-json', g['source_json'], '--delete-src']
    if g['crop']: cmd += ['--crop', g['crop']]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=2400)
        (OUT / ('a64_23_%s.stdout.log' % clip)).write_text((r.stdout or '') + (r.stderr or ''), encoding='utf-8')
        print('mat rc', r.returncode, 'dur %.0fs' % (time.time() - t0), ((r.stdout or '') + (r.stderr or ''))[-700:].replace('\n', ' | '), flush=True)
    except Exception as e: print('MAT_EXC', gname, type(e).__name__, flush=True)
    rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60)
    if '"6572"' not in so:
        print('device not 6572 -> restore_now', flush=True); run([sys.executable, str(WORK / 'restore_now.py')], 400)
        rc, so, se = run([sys.executable, str(WORK / 'pn_state_mob.py')], 60); print('after restore', so[-200:], flush=True)
    try: print('RESULT', clip, json.loads(resj.read_text(encoding='utf-8')).get('pipeline_pass'), flush=True)
    except Exception as e: print('NO_RESULT', e, flush=True)
print('NETFLIX23_DRIVER_DONE', flush=True)
