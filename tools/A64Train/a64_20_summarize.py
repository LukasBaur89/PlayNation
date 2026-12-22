import json, statistics as st
from pathlib import Path
S = [json.loads(l) for l in Path(r'E:\pxplay\work\out\a64\a64_20_perf_5min.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
def col(fn):
    out = []
    for s in S:
        try:
            v = fn(s)
            if v is not None: out.append(float(v))
        except Exception:
            pass
    return out
def summ(name, a):
    if not a: print(name, 'n/a'); return
    print('%-18s n=%d min=%.3f mean=%.3f med=%.3f max=%.3f' % (name, len(a), min(a), sum(a)/len(a), st.median(a), max(a)))
print('samples', len(S), 'elapsed', S[0]['elapsed'], '->', S[-1]['elapsed'])
summ('totalP50', col(lambda s: s['a64'].get('totalP50')))
summ('totalP95', col(lambda s: s['a64'].get('totalP95')))
summ('totalP99', col(lambda s: s['a64'].get('totalP99')))
summ('totalMax', col(lambda s: s['a64'].get('totalMax')))
summ('inferP50', col(lambda s: s['a64'].get('inferP50')))
summ('inferP95', col(lambda s: s['a64'].get('inferP95')))
summ('inferP99', col(lambda s: s['a64'].get('inferP99')))
summ('inferMax', col(lambda s: s['a64'].get('inferMax')))
summ('rP50', col(lambda s: s.get('rP50')))
summ('rP95', col(lambda s: s.get('rP95')))
summ('rP99', col(lambda s: s.get('rP99')))
summ('rMax', col(lambda s: s.get('rMax')))
summ('uniqProc', col(lambda s: s.get('uniqProc')))
summ('decFps', col(lambda s: s.get('decFps')))
summ('memMB', col(lambda s: s.get('memMB')))
summ('thermal', col(lambda s: s.get('thermal')))
summ('applied', col(lambda s: s['a64'].get('applied')))
summ('over33_33', col(lambda s: s['a64'].get('over33_33')))
summ('bypassBusy', col(lambda s: s['a64'].get('bypassBusy')))
summ('bypassErr', col(lambda s: s['a64'].get('bypassErr')))
summ('nonFinitePx', col(lambda s: s['a64'].get('nonFinitePx')))
print('renderScalePct set:', sorted(set(s.get('renderScalePct') for s in S)))
print('scalerMode set:', sorted(set(s.get('scalerMode') for s in S)))
print('hdrLin/linActive set:', sorted(set((s.get('hdrLin'), s.get('linActive')) for s in S), key=str))
print('edrCur set:', sorted(set(round(s.get('edrCur') or 0, 3) for s in S)))
# late frames bei eindritteln: first sample where over33 etc.
for s in S[:6] + S[-3:]:
    a = s['a64']
    print('t=%.0f applied=%s over33=%s totalP50=%.2f P95=%.2f P99=%.2f max=%.2f inferP95=%.2f rP50=%.2f rP95=%.2f uniq=%.2f mem=%.1f' % (
        s['elapsed'], a.get('applied'), a.get('over33_33'), a.get('totalP50', 0), a.get('totalP95', 0), a.get('totalP99', 0), a.get('totalMax', 0),
        a.get('inferP95', 0), s.get('rP50') or 0, s.get('rP95') or 0, s.get('uniqProc') or 0, s.get('memMB') or 0))
