import csv, json, time
from pathlib import Path
E = Path(r'E:\pxplay\work\out\a64')
REPO = Path(r'E:\pxplay\work\pylux-repo\tools\A64Train')

LIC = ("Non-commercial research only: Beyond8Bits Crowd VIDEO FILES are separately distributed for "
       "non-commercial research; commercial use/training excluded. Dataset CSV/metadata/website are "
       "CC BY 4.0, but that does NOT relicense Crowd videos.")
for folder in (E, REPO):
    p = folder / 'dataset_manifest.json'
    d = json.loads(p.read_text(encoding='utf-8'))
    for e in d.get('downloaded_clips', []):
        e['license'] = LIC
        e['license_scope'] = 'Crowd video files (not CSV/metadata)'
        e['commercial_training_allowed'] = False
        e['usage'] = 'quarantined non-commercial smoke only; NOT for production weights' if e['split'] != 'excluded_portrait' else 'excluded (portrait; pipeline profile mismatch)'
    d['license_correction'] = {
        'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'reason': 'Beyond8Bits official license distinguishes CSV/metadata (CC BY 4.0) from Crowd video files (non-commercial research only).',
        'action': '7 downloaded Crowd clips kept; license corrected; smoke checkpoint quarantined as non-commercial only; no commercial model weights from these files.'
    }
    p.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding='utf-8')
    fields = ['source_sequence', 'source_dataset', 'split', 'usage', 'license', 'license_scope',
              'commercial_training_allowed', 'color_space', 'transfer_function', 'bit_depth',
              'width', 'height', 'fps', 'source_frames', 'frame_mapping', 'bytes', 'sha256',
              'source_url', 'downloaded']
    with open(folder / 'dataset_manifest.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for e in d['downloaded_clips']:
            w.writerow(e)
print('manifest corrected', E, REPO)

# smoke report notice in out and repo copy
for folder in (E, REPO):
    p = folder / 'train_smoke.json'
    if p.exists():
        r = json.loads(p.read_text(encoding='utf-8'))
        r['run'] = 'A64.6_smoke_QUARANTINED_NONCOMMERCIAL_ONLY'
        r['license_notice'] = LIC
        r['production_use_allowed'] = False
        r['weights'] = r'/mnt/f/a64data/quarantine/NONCOMMERCIAL_ONLY/A64ResidualV1_smoke.pt'
        p.write_text(json.dumps(r, indent=1), encoding='utf-8')
print('smoke report updated')
