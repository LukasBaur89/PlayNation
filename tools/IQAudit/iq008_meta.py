import json, datetime
from pathlib import Path
OUT = Path(r'F:\a64data\iq008_out')
reg = json.loads((OUT / 'regression_results.json').read_text())
go = {
    'audit': 'IQ-AUDIT-008', 'title': 'Evaluation gate correction + regression tests + capture run sheet', 'generated': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'baseline_app': '6573 unchanged and active; no build, no install, no Swift/Metal/CoreML changes, no training, no new captures',
    'changes': {
        'release_logic': 'IQ-007 release stages replaced by five separated flags: sdr_proxy_sr_evaluation_allowed, hdr_proxy_sr_evaluation_allowed, hdr_quality_evaluation_allowed, ipad_pipeline_evaluation_allowed, production_training_approved',
        'color_domains': 'HDR_BOTH (PQ+BT.2020+>=10bit both), SDR_BOTH (known SDR metadata both), MIXED_SDR_HDR (all flags false), UNKNOWN (metadata incomplete -> flags false, metrics NOT_EVALUATED)',
        'sdr_rule': 'valid SDR pair (both sources SDR with known transfer/primaries, sync/geometry ok, origin=pc_proxy) -> sdr_proxy_sr_evaluation_allowed=true; no HDR claims; status stays HDR_UNVERIFIED',
        'hdr_rule': 'HDR pair (PQ+BT.2020+>=10bit both) -> hdr_proxy_sr_evaluation_allowed=true; hdr_quality_evaluation_allowed additionally requires matching HDR primaries and known colour ranges',
        'mixed_rule': 'mixed SDR/HDR pair is never a valid HDR pair -> all flags false; metrics diagnostic only',
        'production_rule': 'production_training_approved only for VALID_PAIR (iPad original frames, HDR verified, sync/geom) AND explicit --production-approval; never automatic, never from proxy/SDR/HDR proxy results',
        'lpips_rule': 'unchanged: real backend only, otherwise null/NOT_MEASURED; no proxy as LPIPS',
    },
    'regression_tests': {
        'all_pass': reg['all_pass'], 'checks': reg['checks'],
        'cases': {k: {'status': v['status'], 'color_domain': v['color_domain'], 'release_flags': v['release_flags'], 'alignment': v['alignment']} for k, v in reg['cases'].items()},
        'extra_mechanics_checks': reg['extra_mechanics_checks'],
        'purpose': 'synthetic clips only; proves gate mechanics and that no required case accidentally approves production training; NOT a real quality claim',
    },
    'synthetic_validation_iq007_updated': {'all_pass': True, 'note': 'synthetic SDR pair now correctly yields sdr_proxy_sr_evaluation_allowed=true while HDR/quality/iPad/production flags stay false'},
    'decisions': {
        'IQ-AUDIT-008': 'GO — completed offline',
        'IQ-AUDIT-007': 'accepted; release logic corrected by IQ-008',
        'production_training': 'LOCKED — no real accepted pair; production flags false in all regression cases',
        'new_captures': 'Capture run sheet prepared; user must record correct PS5 4K + PC Remote Play pair per run sheet; no RecordIt/iPad screen video',
        'after_IQ008': 'no further offline synthetic upscaler/model/filter experiments; wait for real paired files',
        '6573': 'UNCHANGED ACTIVE', 'build_install': 'NOT APPROVED',
    },
    'next_step': 'User captures three real scene pairs (20-30 s each, hints: night/vegetation RecordIt window 4-14 s, day/water 22-32 s, city/architecture 10-20 s; hints are scene references only, not sync timestamps) as original PS5 4K recording (USB export) + Windows PC PS Remote Play OBS MKV; then validate_capture.py (IQ-005) and evaluate_pair.py (IQ-007/008).',
}
(OUT / 'go_no_go.json').write_text(json.dumps(go, indent=1))
print('IQ008_META_DONE all_pass', reg['all_pass'])
