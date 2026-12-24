"""A64.18: CoreMLProbe probe.json fuer V2-Init auswerten (Paritaet + isoliertes M1-Profil + Vergleich V1/V0)."""
import json, sys
from pathlib import Path
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/mnt/e/pxplay/work/out/a64/probe.json')
d = json.loads(p.read_text(encoding='utf-8'))

def bench(dd):
    o = {}
    for k, r in (dd or {}).items():
        o[k] = {kk: r.get(kk) for kk in ('loadMs', 'firstPredMs', 'n', 'p50ms', 'p95ms', 'minMs', 'maxMs', 'meanMs',
                                         'memAfterLoadMB', 'outShape', 'outDataTypeRaw', 'loadErr', 'predErr', 'computePlan') if kk in r}
    return o
PIPE_KEYS = ('predMode', 'framesRequested', 'framesCompleted', 'wallSeconds', 'effectiveFps', 'targetFps', 'paced',
             'latencyTotalMs', 'inferMs', 'preChainMs', 'postChainMs', 'wakeDelayMs', 'spatialPreGpuMs', 'postGpuMs',
             'deadlineMisses', 'forcedMisses', 'lateCallbacks', 'fallbackDrops', 'staleResiduals', 'validationErrors',
             'modelErrors', 'maxInFlight', 'maxPredictionsInFlight', 'memoryMB', 'pathGateP95_30_P99_33_3_noStale',
             'inferTargetP95_15', 'latencyMeasuredFrom')
out = {'source': str(p), 'ios': d.get('ios'), 'thermalStart': d.get('thermalStart'), 'thermalEnd': d.get('thermalEnd'),
       'memStartMB': d.get('memStartMB'), 'memAfterPipelineMB': d.get('memAfterPipelineMB'), 'memEndMB': d.get('memEndMB'),
       'v2ModelURL': d.get('v2ModelURL'), 'v1ModelURL': d.get('v1ModelURL'),
       'configsV2': bench(d.get('configsV2')), 'configsV1': bench(d.get('configsV1')), 'configsV0': bench(d.get('configs')),
       'parityV2': d.get('parityV2')}
pipe = d.get('pipeline') or {}
out['pipeline_note'] = pipe.get('note')
for k, v in pipe.items():
    if isinstance(v, dict):
        out['pipeline_' + k] = {kk: v.get(kk) for kk in PIPE_KEYS if kk in v}
outp = Path('/mnt/e/pxplay/work/out/a64/a64_18_probe_summary.json')
outp.write_text(json.dumps(out, indent=1), encoding='utf-8')
print('A64_18_SUMMARY', json.dumps(out, indent=1), flush=True)
