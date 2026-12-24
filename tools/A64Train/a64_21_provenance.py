import json
from pathlib import Path
src = {
    'recording_id': 'dvb_2160p50_hdr_with_2094-10_dm',
    'source_file': 'F:/a64data/raw/dvb/DVB_2160p50_HDR_with_2094-10_DM.ts',
    'source_sha256': '0F2DE0C10D837B237F9E7E20335FBAA3A5F7F04A7105258169F817E4B1A49225',
    'size_bytes': 98890632, 'width': 3840, 'height': 2160, 'fps': 50.0, 'frames': 3000, 'duration_s': 60.0,
    'container_index_mapping': 'original_frame_index n = source frame n, 0..2999, PTS n/50 s (50 fps, CFR)',
    'capture_session': 'DVB VTM test content, downloaded 2026-12-21 via fetch.dvb.org (single file, single session)',
    'license': 'CC BY 4.0 (EBU; attribution Frans de Jong/EBU, Andrew Cotton/BBC, DVB)',
    'groups': 1,
    'note': 'Alle Materialisierungen (Training, Dev, Blind) sind Zeitfenster derselben Originalaufnahme/Datei; keine unabhaengigen Aufnahmen/Sessions.',
}
clips = [
    ('dvb60', 'train_fixture', 1500, 1559),
    ('dvb_trainB', 'train_expansion', 1560, 1571),
    ('dvb_holdoutE', 'dev', 1600, 1611),
    ('dvb_holdoutF', 'dev', 1650, 1661),
    ('dvb_holdoutA', 'dev', 1700, 1711),
    ('dvb_holdoutG', 'dev', 1750, 1761),
    ('dvb_trainC', 'train_expansion', 1780, 1791),
    ('dvb_holdoutH', 'dev', 1900, 1911),
    ('dvb_trainD', 'train_expansion', 1950, 1961),
    ('dvb_holdoutB', 'dev', 2000, 2011),
    ('dvb_holdoutI', 'dev', 2100, 2111),
    ('dvb_blind1', 'blind', 2150, 2161),
    ('dvb_trainE', 'train_expansion', 2220, 2231),
    ('dvb_holdout12', 'dev', 2500, 2511),
    ('dvb_trainF', 'train_expansion', 2560, 2571),
    ('dvb_blind2', 'blind', 2700, 2711),
    ('dvb_holdoutC', 'dev', 2900, 2911),
    ('dvb_blind3', 'blind', 2940, 2951),
]
out = []
prev_end = None
for name, split, a, b in sorted(clips, key=lambda x: x[2]):
    rec = {'clip_id': name, 'split': split, 'recording_id': src['recording_id'], 'group_id': src['recording_id'],
           'source_frame_start': a, 'source_frame_end': b, 'frames': b - a + 1,
           'time_start_s': a / 50.0, 'time_end_s': b / 50.0,
           'gap_frames_from_prev_clip_end': (a - prev_end - 1) if prev_end is not None else None}
    prev_end = max(prev_end or 0, b)
    out.append(rec)
doc = {'source': src, 'clips': out,
       'grouping': {'groups': 1, 'group_members': [c['clip_id'] for c in out]},
       'split_independence': {'independent_recordings_between_splits': False,
                              'explanation': 'Alle Splits (Train, Dev, Blind) stammen aus derselben Datei/Aufnahme; Fenster sind nur zeitlich getrennt, teils unmittelbar benachbart (dvb60 1500..1559 -> dvb_trainB 1560..1571) bzw. 19-49 Frames von Dev-Fenstern entfernt.'}}
Path(r'E:\pxplay\work\out\a64\a64_21_source_provenance.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
print(json.dumps(doc['split_independence'], indent=1))
print('clips', len(out))
