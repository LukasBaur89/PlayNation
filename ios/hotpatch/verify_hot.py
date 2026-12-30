#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_hot.py -- Verifiziert einen Hot-Patch-Build auf dem iPad:
- pusht das O3D-Preset (o3d_ctl), tippt ggf. 'Verbinden', wartet auf Stream
- zieht Documents/pxhot.txt (Laufzeit-Trace der injizierten Klasse)
- macht Screenshots (normal + optional Strong-Preset-Test)
"""
import os, sys, time

sys.path.insert(0, r'E:\pxplay\sr001')
sys.path.insert(0, r'E:\pxplay\o3d')
import pn_remote as pr
import o3d_ctl as oc

TAP = 'tap 32767 40790\nsleep 1\n'
OUT = r'E:\pxplay\o3d\live'
os.makedirs(OUT, exist_ok=True)

def tap():
    return pr.run(['developer', 'core-device', 'universal-hid-service', 'session'], 30, inp=TAP).returncode

def pull_pxhot():
    loc = os.path.join(OUT, 'pxhot_verify.txt')
    if os.path.exists(loc): os.remove(loc)
    pr.run(['apps', 'pull', pr.BID, 'Documents/pxhot.txt', loc], 25)
    if os.path.exists(loc):
        t = open(loc, encoding='utf-8', errors='replace').read()
        i = t.rfind('constructor')
        return t[max(0, i - 20):] if i >= 0 else t[-500:]
    return ''

def main():
    strong = '--strong' in sys.argv
    print('preset push:', oc.push(), flush=True)
    live = False
    for i in range(6):
        time.sleep(4)
        d = oc.perf('verify') or {}
        dp = d.get('dpar') or {}
        print('check', i, 'age', round(time.time() - (d.get('t') or 0), 1), 'fps', round(d.get('decFps') or 0, 1), 'sub', dp.get('sub'), flush=True)
        if (time.time() - (d.get('t') or 0)) < 10 and (dp.get('sub') or 0) > 0 and (d.get('decFps') or 0) > 5:
            live = True; break
        if i in (1, 3, 5):
            tap()
    print('LIVE:', live, flush=True)
    oc.shot('hot_verify')
    print('pxhot (letzte Session):', pull_pxhot().replace('\n', ' | ')[-500:], flush=True)
    if strong:
        st = {'o3d.pop': '0.12', 'o3d.contactAmt': '0.8', 'o3d.castAmt': '0.8', 'o3d.bgDesat': '1.0', 'o3d.vignette': '0.6', 'o3d.bloom': '1.5'}
        print('strong push:', oc.push(extra=st), flush=True)
        time.sleep(4); oc.shot('hot_verify_strong')
        print('normal push:', oc.push(), flush=True)
        time.sleep(3); oc.shot('hot_verify_normal')

if __name__ == '__main__':
    main()
