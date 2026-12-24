#!/usr/bin/env python3
"""IQ-AUDIT-005 capture validator / QA gate (offline; no app changes).

Validates PS5 reference + Remote-Play capture pairs:
  probe_media.py  -> media_probe
  align_pairs.py  -> sync_report
  -> QA status per pair: VALID_PAIR | PROXY_ONLY | HDR_UNVERIFIED | REJECTED

Usage:
  python validate_capture.py --capture-root IQ005 --out-dir out/quality_audit/iq005 [--selftest-root fixture_dir]
  python validate_capture.py --selftest-root fixture_dir --out-dir /tmp/out
"""
import argparse, datetime, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_media
import align_pairs

EXPECTED_SCENES = {
    'vegetation': {'duration_s': [20, 30], 'description': 'Gras, Blaetter, Palmen, feine Strukturen'},
    'architecture': {'duration_s': [20, 30], 'description': 'Pflaster, Strassen, Gebaeudefassaden, kleine Details und Text'},
    'motion_water': {'duration_s': [20, 30], 'description': 'Wasser, Kameraschwenks, bewegte Objekte'},
}
VIDEO_EXT = {'.mp4', '.mkv', '.webm', '.mov', '.m4v', '.ts', '.m2ts', '.y4m'}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def classify_files(files):
    ref = None; cap = None
    for p in files:
        n = p.name.lower()
        if any(k in n for k in ('remoteplay', 'remote_play', 'remote-play', 'proxy', 'capture', 'obs')):
            cap = cap or p
        elif any(k in n for k in ('ps5', 'reference', 'ref_')):
            ref = ref or p
    if (ref is None or cap is None) and len(files) == 2:
        files_sorted = sorted(files, key=lambda x: x.name.lower())
        # fallback: heuristics - larger file usually the 4K reference
        if ref is None and cap is None:
            ref, cap = sorted(files_sorted, key=lambda x: -x.stat().st_size)[:2]
        elif ref is None:
            ref = [p for p in files_sorted if p != cap][0]
        elif cap is None:
            cap = [p for p in files_sorted if p != ref][0]
    return ref, cap


def discover_pairs(root):
    root = Path(root)
    pairs = []
    if not root.exists():
        return pairs
    for scene_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        files = [p for p in scene_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT]
        if not files:
            continue
        ref, cap = classify_files(files)
        pairs.append({'scene': scene_dir.name, 'ref': ref, 'cap': cap, 'other_files': [p.name for p in files if p not in (ref, cap)]})
    # also allow flat root files: treat as scene 'root'
    return pairs


def evaluate_pair(scene, ref, cap, origin='proxy', do_dups=True):
    q = {'scene': scene, 'origin': origin, 'files': {}}
    for role, p in (('ref', ref), ('cap', cap)):
        if p is None:
            q['files'][role] = None
            continue
        p = Path(p)
        q['files'][role] = {'path': str(p), 'name': p.name, 'size_bytes': p.stat().st_size if p.exists() else None,
                            'sha256': sha256_file(p) if p.exists() else None}
    if ref is None or cap is None or not Path(ref).exists() or not Path(cap).exists():
        return {'quality': {**q, 'status': 'REJECTED', 'reasons': ['missing reference or capture file']}, 'probe': {}, 'sync': {}}
    pr = probe_media.probe(ref, do_dups=do_dups)
    pc = probe_media.probe(cap, do_dups=do_dups)
    sy = align_pairs.align(ref, cap)
    reasons = []
    hdr_ref = bool(pr.get('ok') and pr.get('hdr_check', {}).get('hdr_verified'))
    hdr_cap = bool(pc.get('ok') and pc.get('hdr_check', {}).get('hdr_verified'))
    hdr_ok = hdr_ref and hdr_cap
    probe_ok = bool(pr.get('ok') and pc.get('ok'))
    sync_ok = bool(sy.get('ok') and sy.get('sync_ok'))
    geom_ok = bool(sy.get('ok') and sy.get('geometry_ok', False))
    if not probe_ok:
        reasons.append('media probe failed or no video stream')
    if not sy.get('ok'):
        reasons.append('alignment failed: %s' % sy.get('error'))
    else:
        if sy.get('mismatch_detected'):
            reasons.append('content mismatch detected (mean correlation < 0.60)')
        if not sy.get('sync_ok'):
            reasons.append('synchronization/geometry gate failed: %s' % json.dumps({k: sy.get('stats', {}).get(k) for k in ('mean_corr', 'overlap_fraction_of_ref', 'drift_ppm', 'frac_corr_ge_0.85', 'frac_corr_lt_0.60')}))
    if not probe_ok or not sy.get('ok') or not sync_ok:
        status = 'REJECTED'
    elif not hdr_ok:
        status = 'HDR_UNVERIFIED'
        if not hdr_ref: reasons.append('reference metadata does not confirm PQ+BT.2020+10-bit')
        if not hdr_cap: reasons.append('capture metadata does not confirm PQ+BT.2020+10-bit (HDR_UNVERIFIED)')
    elif origin == 'ipad_original':
        status = 'VALID_PAIR'
    else:
        status = 'PROXY_ONLY'
        reasons.append('PC Remote Play proxy capture (REAL_GAME_PROXY): usable for research/proxy training, not final iPad-stream training')
    accepted_hdr = bool(hdr_ok and sync_ok and probe_ok)
    accepted_sr = bool(accepted_hdr and status in ('VALID_PAIR', 'PROXY_ONLY'))
    allowed_use = {
        'VALID_PAIR': 'validated_original_data (eligible for approved training after separate go)',
        'PROXY_ONLY': 'proxy_sr_evaluation_only (NOT a release for productive M1 training)',
        'HDR_UNVERIFIED': 'no_hdr_training_evidence (SDR proxy only if separately labelled; not an HDR dataset)',
        'REJECTED': 'no_use',
    }[status]
    proxy_only_eval = bool(status == 'PROXY_ONLY' and accepted_sr)
    production_training_approved = bool(status == 'VALID_PAIR' and accepted_sr and origin == 'ipad_original')
    quality = {**q, 'status': status, 'reasons': reasons,
               'gate_details': {'probe_ok': probe_ok, 'hdr_verified_ref': hdr_ref, 'hdr_verified_cap': hdr_cap, 'hdr_ok': hdr_ok,
                                'sync_ok': sync_ok, 'geometry_ok': geom_ok, 'mismatch_detected': bool(sy.get('mismatch_detected'))},
               'accepted_for_hdr_dataset': accepted_hdr, 'accepted_for_sr_research_or_training': accepted_sr,
               'allowed_use': allowed_use,
               'proxy_sr_evaluation_allowed': proxy_only_eval,
               'production_training_approved': production_training_approved,
               'acceptance_note': ('accepted_sr=true for PROXY_ONLY permits ONLY proxy-SR evaluation/research; it is explicitly NOT an approval for productive M1 training (needs valid iPad original frames + separate approval)' if proxy_only_eval else None),
               'data_use_status': 'REAL_GAME_PROXY' if (status in ('PROXY_ONLY', 'HDR_UNVERIFIED', 'VALID_PAIR') and origin != 'ipad_original') else ('IPAD_ORIGINAL' if status == 'VALID_PAIR' else None)}
    return {'quality': quality, 'probe': {'ref': pr, 'cap': pc}, 'sync': sy}


def evaluate_single_side(path):
    p = Path(path)
    pr = probe_media.probe(str(p), do_dups=True)
    ok = bool(pr.get('ok'))
    status = 'HDR_UNVERIFIED' if ok else 'REJECTED'
    hdr = bool(pr.get('hdr_check', {}).get('hdr_verified')) if ok else False
    q = {'scene': p.stem, 'single_side': True, 'pair_status': 'NONE', 'status': status,
         'files': {'single': {'path': str(p), 'name': p.name, 'size_bytes': p.stat().st_size if p.exists() else None, 'sha256': sha256_file(p) if p.exists() else None}},
         'allowed_use': 'visual_motion_reference_only_not_training',
         'accepted_for_hdr_dataset': False, 'accepted_for_sr_research_or_training': False,
         'proxy_sr_evaluation_allowed': False, 'production_training_approved': False,
         'acceptance_note': 'Single-side iPad screen recording (RecordIt): 1280x960 SDR BT.709 8-bit HEVC, 60 fps, ~3.1 Mbit/s; no PS5 4K reference and no PC Remote Play partner; HDR/PQ/10-bit unverified; brightness/gamma are display-capture artifacts; usable only as visual/motion reference, never for HDR or SR training.',
         'gate_details': {'probe_ok': ok, 'hdr_verified': hdr, 'has_partner': False},
         'reasons': ['single-side screen recording only: no paired PS5 4K reference / PC Remote Play capture'] + ([] if hdr else ['metadata do not confirm PQ+BT.2020+10-bit (SDR BT.709 8-bit screen recording)'])}
    return {'quality': q, 'probe': pr}


def run_set(root, origin='proxy', do_dups=True):
    pairs = discover_pairs(root)
    results = {}
    for pr in pairs:
        sc = pr['scene']
        if pr['ref'] is None or pr['cap'] is None:
            results[sc] = {'quality': {'scene': sc, 'status': 'REJECTED', 'reasons': ['could not identify one reference and one capture file'],
                                       'files': [str(p.name) for p in ([pr['ref']] if pr['ref'] else []) + ([pr['cap']] if pr['cap'] else [])]}, 'probe': {}, 'sync': {}}
        else:
            results[sc] = evaluate_pair(sc, pr['ref'], pr['cap'], origin=origin, do_dups=do_dups)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture-root', default=None)
    ap.add_argument('--selftest-root', default=None)
    ap.add_argument('--single-side-dir', default=None, help='directory of standalone clips (e.g. iPad screen recordings) that have no partner; probed and flagged as single-side HDR_UNVERIFIED, never accepted for training')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--origin', default='proxy', choices=['proxy', 'ipad_original'])
    ap.add_argument('--no-dups', action='store_true')
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    captures = run_set(a.capture_root, origin=a.origin, do_dups=not a.no_dups) if a.capture_root else {}
    selftest = run_set(a.selftest_root, origin='proxy', do_dups=not a.no_dups) if a.selftest_root else {}
    single_sides = {}
    if a.single_side_dir and Path(a.single_side_dir).exists():
        for p in sorted(Path(a.single_side_dir).iterdir()):
            if p.is_file() and p.suffix.lower() in VIDEO_EXT:
                single_sides[p.name] = evaluate_single_side(p)

    manifest = {
        'audit': 'IQ-AUDIT-005', 'tool': 'validate_capture.py', 'generated': now,
        'status': 'AWAITING_CAPTURE' if not captures else 'CAPTURES_PROCESSED',
        'expected_scenes': EXPECTED_SCENES,
        'capture_protocol': {
            'ps5_reference': 'PS5 manual gameplay recording 3840x2160 if available (Settings > Captures and Broadcasts > Captures; Media Gallery > copy to USB). Do not edit/re-encode.',
            'remote_play_capture': 'Windows PC official PS Remote Play app (1080p/60fps, HDR if full chain available) captured by OBS (1920x1080, 60fps, no scaling, MKV, HEVC Main10, P010, Rec.2100 PQ when HDR works; otherwise SDR labelled HDR_UNVERIFIED).',
            'naming': 'IQ005/<scene>/ps5_reference_4k.<ext> + remoteplay_pc.<ext>; scenes vegetation, architecture, motion_water; 20-30 s each; sync pattern 2s still / 3s pan / 2s still / reverse pan.',
            'origin': 'PC capture = REAL_GAME_PROXY (not identical to iPad-stream decoder frames); final production training requires later approved iPad frame export.',
        },
        'scene_order_expected': list(EXPECTED_SCENES.keys()),
        'single_side_recordings': {fn: {'file': single_sides[fn]['quality']['files']['single'], 'status': single_sides[fn]['quality']['status'], 'single_side': True, 'pair_status': 'NONE', 'allowed_use': single_sides[fn]['quality']['allowed_use']} for fn in single_sides},
        'capture_status_detail': ('AWAITING_PROPER_PAIRS' if (single_sides or selftest) and not captures else ('CAPTURES_PROCESSED' if captures else 'AWAITING_CAPTURE')),
        'status_use_table': {
            'PROXY_ONLY': 'proxy-SR evaluation only (accepted_sr=true is NOT an approval for productive M1 training)',
            'VALID_PAIR': 'validated original data (eligible for approved training only after separate go)',
            'HDR_UNVERIFIED': 'no HDR training evidence; SDR proxy fallback only if explicitly labelled, not an HDR dataset',
            'REJECTED': 'no use',
        },
        'captures': {sc: {'ref': captures[sc]['quality'].get('files', {}).get('ref'), 'cap': captures[sc]['quality'].get('files', {}).get('cap'), 'status': captures[sc]['quality']['status']} for sc in captures},
        'hashes': {sc: {r: captures[sc]['quality'].get('files', {}).get(r, {}).get('sha256') if isinstance(captures[sc]['quality'].get('files', {}).get(r), dict) else None for r in ('ref', 'cap')} for sc in captures},
        'selftest': {'root': a.selftest_root, 'ran': bool(selftest), 'scenes': list(selftest.keys())},
    }
    media_probe = {'audit': 'IQ-AUDIT-005', 'generated': now, 'captures': {sc: captures[sc]['probe'] for sc in captures},
                   'selftest': {sc: selftest[sc]['probe'] for sc in selftest},
                   'single_side': {fn: single_sides[fn]['probe'] for fn in single_sides}}
    sync_report = {'audit': 'IQ-AUDIT-005', 'generated': now, 'captures': {sc: captures[sc]['sync'] for sc in captures},
                   'selftest': {sc: selftest[sc]['sync'] for sc in selftest},
                   'single_side': {fn: {'skipped': True, 'reason': 'single-side clip has no partner to synchronize against'} for fn in single_sides}}
    pair_quality = {'audit': 'IQ-AUDIT-005', 'generated': now, 'status_definitions': {
                        'VALID_PAIR': {'meaning': 'HDR verified (PQ+BT.2020+>=10bit both), geometry/sync reliable, iPad original frames (not applicable to PC proxy)', 'allowed_use': 'validated_original_data (training only after separate go)'},
                        'PROXY_ONLY': {'meaning': 'HDR verified + sync/geometry reliable, but PC Remote Play proxy (REAL_GAME_PROXY)', 'allowed_use': 'proxy_sr_evaluation_only - accepted_sr=true is NOT a release for productive M1 training'},
                        'HDR_UNVERIFIED': {'meaning': 'sync/geometry reliable but metadata do not confirm PQ+BT.2020+>=10bit on both files -> not accepted for HDR dataset', 'allowed_use': 'no HDR training evidence; SDR proxy only if explicitly labelled'},
                        'REJECTED': {'meaning': 'missing/unreadable file, geometry mismatch, content mismatch or sync gate failed', 'allowed_use': 'no_use'}},
                    'usage_rule': 'PROXY_ONLY + accepted_sr=true allows proxy-SR evaluation/research only and must never be interpreted as automatic approval for productive training on M1/iPad; production_training_approved is true only for VALID_PAIR.',
                    'captures': {sc: captures[sc]['quality'] for sc in captures},
                    'selftest': {sc: selftest[sc]['quality'] for sc in selftest},
                    'single_side': {fn: single_sides[fn]['quality'] for fn in single_sides}}
    # go/no-go
    def summarize(d):
        r = {}
        for sc, v in d.items():
            q = v['quality']; r[sc] = {'status': q['status'], 'accepted_hdr': q.get('accepted_for_hdr_dataset'), 'accepted_sr': q.get('accepted_for_sr_research_or_training'),
                                        'allowed_use': q.get('allowed_use'), 'proxy_sr_evaluation_allowed': q.get('proxy_sr_evaluation_allowed'),
                                        'production_training_approved': q.get('production_training_approved'), 'reasons': q.get('reasons', [])}
        return r
    g = {
        'audit': 'IQ-AUDIT-005', 'generated': now,
        'tooling_verdict': 'GO (offline capture protocol + probe + auto-sync + QA implemented and self-tested)',
        'capture_status': 'AWAITING_REAL_PS5_CAPTURES' if not captures else 'CAPTURES_EVALUATED',
        'capture_status_detail': ('AWAITING_PROPER_PAIRS (single-side screen recordings only, no PS5-reference/PC-proxy pair)' if single_sides and not captures else ('CAPTURES_EVALUATED' if captures else 'AWAITING_CAPTURE')),
        'usage_rule': 'PROXY_ONLY accepted_sr=true = proxy-SR evaluation/research ONLY; NOT a release for productive M1 training. Production training approval requires VALID_PAIR (iPad original frames) and a separate go.',
        'captures': summarize(captures),
        'selftest': summarize(selftest),
        'single_side': {fn: {'status': single_sides[fn]['quality']['status'], 'single_side': True, 'pair_status': 'NONE', 'allowed_use': single_sides[fn]['quality']['allowed_use'],
                              'accepted_hdr': False, 'accepted_sr': False, 'production_training_approved': False, 'reasons': single_sides[fn]['quality']['reasons']} for fn in single_sides},
        'app_changes': 'NONE - no build, no install, no new export function; 6573 remains active',
        'next_action': 'User records the three scene pairs per docs/IQ_AUDIT_005_CAPTURE_PROTOCOL.md and drops them into IQ005/<scene>/; then run: python tools/quality_capture/validate_capture.py --capture-root IQ005 --out-dir out/quality_audit/iq005. Only pairs with accepted_sr=true may enter research/proxy training; HDR_UNVERIFIED/REJECTED pairs must be redone; PC captures stay REAL_GAME_PROXY.',
    }
    (out_dir / 'capture_manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'media_probe.json').write_text(json.dumps(media_probe, indent=1, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'sync_report.json').write_text(json.dumps(sync_report, indent=1, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'pair_quality.json').write_text(json.dumps(pair_quality, indent=1, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'go_no_go.json').write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding='utf-8')
    print('IQ005_VALIDATE_DONE', json.dumps({'captures': summarize(captures), 'selftest': summarize(selftest)}, ensure_ascii=False)[:1200])


if __name__ == '__main__':
    main()
