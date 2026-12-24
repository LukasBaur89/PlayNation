import csv, hashlib, json, time
from pathlib import Path

WORK = Path('/mnt/e/pxplay/work')
OUT = WORK / 'out' / 'a64'
A64 = Path('/mnt/f/a64data')
RAW = A64 / 'raw' / 'ugc_hdr'
OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

# clip-level split; no frame-level random split
clips = [
    ('02c3ffe518d2a7511077ca2c1221b236', 'train', 1920, 1080, 30.0, 120),
    ('09fbab74b767d864bfcee81b03fcc2c5', 'train', 1920, 1080, 30.0, 180),
    ('0b9d7294500a05f0a5bd79bce9e7ff89', 'val',   1920, 1080, 30.0, 300),
    ('05e02d3fc5f0ebd75a1afeb7714798ed', 'test',  1920, 1080, 30.0, 210),
    ('1668ba9cc79d833566b62caa7d9adc0d', 'test',  1920, 1080, 30.0, 210),
    ('1766ab561a0a41a431fd0b0a37cd1ea4', 'test',  1920, 1080, 30.0, 300),
    ('1b64f50ca507dd5353775d41e2186482', 'test',  1920, 1080, 30.0, 120),
    ('02e2755059dc617666f7bc494c822171', 'excluded_portrait', 1080, 1920, 30.0, 180),
]
entries = []
for cid, split, w, h, fps, nframes in clips:
    p = RAW / (cid + '.mp4')
    ent = {
        'source_sequence': cid,
        'source_dataset': 'Beyond8Bits (Crowd / UGC-HDR partition; S3 mirror of UGC-HDR crowd content)',
        'source_url': f'https://ugchdrmturk.s3.us-east-2.amazonaws.com/videos/{cid}.mp4',
        'license': 'CC BY 4.0 (Beyond8Bits repository LICENSE; attribution UT Austin LIVE / Saini et al. 2026)',
        'color_space': 'BT.2020 non-constant luminance (bt2020nc)',
        'transfer_function': 'SMPTE ST 2084 (PQ10)',
        'bit_depth': 10,
        'pixel_format': 'yuv420p10le',
        'width': w, 'height': h, 'fps': fps, 'source_frames': nframes,
        'frame_mapping': 'exact source frame index n (every 10th frame extracted for smoke run: 0,10,...)',
        'split': split,
        'usage': 'smoke/test-only' if split in ('val', 'test') else ('excluded (portrait; pipeline profile mismatch)' if split == 'excluded_portrait' else 'smoke-train'),
        'bytes': p.stat().st_size if p.exists() else None,
        'sha256': sha(p) if p.exists() else None,
        'downloaded': p.exists(),
    }
    entries.append(ent)

gated = [
    {'source_dataset': 'LIVE UGC-HDR (UT Austin)', 'license': 'UT Austin permission for any purpose with attribution/citation (page copyright notice)',
     'color_space': 'Rec.2100', 'transfer_function': 'HLG', 'bit_depth': 10, 'resolution': '1080p and 4K', 'fps': '30/60',
     'source_sequences': 2153, 'split': 'unassigned', 'frame_mapping': 'identical source frames (to verify after access)',
     'access': 'Google Form required (https://docs.google.com/forms/d/e/1FAIpQLSeFtmBmF7WM5v_6bRzMeRX-gV7WpcxBqN5KXGz1URBHQxKu9A/viewform)',
     'status': 'gated_request_pending', 'usage': 'approved source per A64.6; not downloaded because credentials/form email not available'},
    {'source_dataset': 'LIVE HDR (UT Austin)', 'license': 'UT Austin permission for any purpose with attribution/citation (page copyright notice)',
     'color_space': 'BT.2020', 'transfer_function': 'PQ (HDR10)', 'bit_depth': 10, 'resolution': 'HDR10 (310 clips, 31 contents)',
     'fps': '50/60', 'source_sequences': 310, 'split': 'unassigned', 'frame_mapping': 'identical source frames (to verify after access)',
     'access': 'email/form gate: password+link sent after form', 'status': 'gated_request_pending',
     'usage': 'approved source per A64.6; not downloaded'},
    {'source_dataset': 'DVB HDR test content (PQ10 + dynamic mapping metadata; EBU material, 2160p50, e.g. DVB_2160p50_HDR_with_2094-10_DM.ts 94.3 MB)',
     'license': 'CC BY 4.0 (EBU licensor, published by DVB; attribution Frans de Jong/EBU, Andrew Cotton/BBC, DVB)',
     'color_space': 'BT.2020', 'transfer_function': 'PQ10 (converted from HLG original via BBC LUT)', 'bit_depth': 10,
     'resolution': '3840x2160 50p', 'source_sequences': 18, 'split': 'not_train (regression only)',
     'frame_mapping': 'identical source frames from TS (to verify after access), no random frame split',
     'access': 'https://dvb.org/specifications/verification-validation/hdr-test-content/ -> fetch.dvb.org POST form (name/email) required',
     'status': 'gated_request_form', 'usage': 'approved regression source per A64.6; not downloaded'},
]

excluded = [
    {'source_dataset': 'Sintel', 'license': 'non-commercial scientific use only; commercial network training prohibited', 'status': 'excluded_production'},
    {'source_dataset': 'dataset3', 'license': 'local screenshots (GTA-6 origin not excluded); SDR 8-bit H.264 pairs', 'status': 'HOLDOUT_locked_no_training'},
    {'source_dataset': 'CHUG (UT Austin)', 'license': 'CC BY-NC 4.0 (README badge/link)', 'status': 'excluded_noncommercial'},
    {'source_dataset': 'Singularity', 'license': 'unidentified/uncleared', 'status': 'excluded_uncleared'},
]

manifest = {
    'created': time.strftime('%Y-%m-%d %H:%M:%S'),
    'note': 'A64.6 Datenmanifest/Lizenzpruefung; Splits ausschliesslich nach ganzen Clips/Sequenzen (kein Frame-random-Split).',
    'downloaded_clips': entries,
    'gated_approved_sources': gated,
    'excluded_sources': excluded,
}
(OUT / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')
with open(OUT / 'dataset_manifest.csv', 'w', newline='', encoding='utf-8') as f:
    fields = ['source_sequence', 'source_dataset', 'split', 'usage', 'license', 'color_space', 'transfer_function', 'bit_depth', 'width', 'height', 'fps', 'source_frames', 'frame_mapping', 'bytes', 'sha256', 'source_url', 'downloaded']
    w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    w.writeheader()
    for e in entries: w.writerow(e)
print('manifest written', len(entries), 'clips; downloaded', sum(1 for e in entries if e['downloaded']))
for e in entries:
    print(e['source_sequence'], e['split'], e['usage'], e['bytes'], e['sha256'][:16] if e['sha256'] else None)
