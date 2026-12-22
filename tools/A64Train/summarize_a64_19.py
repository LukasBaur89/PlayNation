"""A64.19/A64.19b: CoreMLProbe probe.json auswerten – V2-Init maskenlose E2E-Pipeline vs V1 A/B, Gates, Kaltstart/Steady-State."""
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/mnt/e/pxplay/work/out/a64/probe.json')
d = json.loads(p.read_text(encoding='utf-8'))
PIPE_KEYS = ('name', 'model', 'predMode', 'modelMaskless', 'outputChannels', 'framesRequested', 'framesCompleted',
             'wallSeconds', 'effectiveFps', 'paced', 'latencyTotalMs', 'inferMs', 'inferFirstMs', 'totalFirstMs',
             'modelLoadMs', 'preChainMs', 'postChainMs', 'wakeDelayMs', 'spatialPreGpuMs', 'postGpuMs',
             'deadlineMisses', 'forcedMisses', 'lateCallbacks', 'slotBusyFallbacks', 'fallbackDrops', 'bypassFrames',
             'staleResiduals', 'validationErrors', 'modelErrors', 'nanInfPixels', 'maxInFlight', 'maxPredictionsInFlight',
             'memoryMB', 'preCBTimingMs', 'postCBTimingMs', 'gatesA6419', 'pathGateP95_30_P99_33_3_noStale',
             'inferTargetP95_15', 'latencyMeasuredFrom', 'frame0', 'steadyState',
             'warmupPerformed', 'warmupPasses')
def phase(v):
    return {k: v.get(k) for k in PIPE_KEYS if k in v} if isinstance(v, dict) else v
def bench(dd):
    return {k: {kk: r.get(kk) for kk in ('loadMs', 'firstPredMs', 'n', 'p50ms', 'p95ms', 'minMs', 'maxMs', 'meanMs',
                                        'memAfterLoadMB', 'outShape', 'outDataTypeRaw', 'computePlan') if kk in r}
            for k, r in (dd or {}).items()}
pipe = d.get('pipeline') or {}
out = {'source': str(p), 'ios': d.get('ios'), 'thermalStart': d.get('thermalStart'), 'thermalEnd': d.get('thermalEnd'),
       'memStartMB': d.get('memStartMB'), 'memAfterPipelineMB': d.get('memAfterPipelineMB'), 'memEndMB': d.get('memEndMB'),
       'parityV2': d.get('parityV2'), 'configsV2': bench(d.get('configsV2')), 'configsV1': bench(d.get('configsV1')),
       'configsV0': bench(d.get('configs')), 'pipeline_note': pipe.get('note'),
       'phases': {k: phase(v) for k, v in pipe.items() if isinstance(v, dict)}}
def dif(a, b):
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))): return None
    return round(b - a, 4)
def ab(p1, p2):
    if not (isinstance(p1, dict) and isinstance(p2, dict)): return None
    r = {}
    for block in ('latencyTotalMs', 'inferMs', 'preChainMs', 'postChainMs', 'spatialPreGpuMs', 'postGpuMs'):
        a = (p1.get(block) or {}); b = (p2.get(block) or {})
        r[block + '_deltaV2minusV1'] = {k: dif(a.get(k), b.get(k)) for k in ('p50', 'p95', 'p99', 'mean', 'max') if k in a or k in b}
    s1 = p1.get('steadyState') or {}; s2 = p2.get('steadyState') or {}
    for block in ('latencyTotalMs', 'inferMs', 'preChainMs', 'postChainMs', 'postGpuMs'):
        a = (s1.get(block) or {}); b = (s2.get(block) or {})
        r['steady_' + block + '_deltaV2minusV1'] = {k: dif(a.get(k), b.get(k)) for k in ('p50', 'p95', 'p99', 'mean', 'max') if k in a or k in b}
    for k in ('deadlineMisses', 'lateCallbacks', 'staleResiduals', 'validationErrors', 'modelErrors', 'nanInfPixels'):
        r[k + '_deltaV2minusV1'] = dif(p1.get(k), p2.get(k))
    r['steady_deadlineMisses_deltaV2minusV1'] = dif(s1.get('deadlineMisses'), s2.get('deadlineMisses'))
    return r
ph = out['phases']
out['ab'] = {name: ab(ph.get('v1' + name), ph.get('v2' + name)) for name in ('Cold1800', 'Warm1800', 'Sync600')}
out['ab'] = {k: v for k, v in out['ab'].items() if v is not None}
out['v2_gates'] = {name: ((ph.get('v2' + name) or {}).get('gatesA6419'), ((ph.get('v2' + name) or {}).get('steadyState') or {}).get('gatesA6419')) for name in ('Cold1800', 'Warm1800', 'Sync600') if ph.get('v2' + name) is not None}
out['v1_gates'] = {name: ((ph.get('v1' + name) or {}).get('gatesA6419'), ((ph.get('v1' + name) or {}).get('steadyState') or {}).get('gatesA6419')) for name in ('Cold1800', 'Warm1800', 'Sync600') if ph.get('v1' + name) is not None}
outp = Path('/mnt/e/pxplay/work/out/a64/a64_19_probe_summary.json')
outp.write_text(json.dumps(out, indent=1), encoding='utf-8')
print('A64_19_SUMMARY', json.dumps(out, indent=1), flush=True)
