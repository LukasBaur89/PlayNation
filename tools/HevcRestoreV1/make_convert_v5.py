from pathlib import Path
here = Path(__file__).resolve().parent
s = (here / 'convert_v2.py').read_text(encoding='utf-8')
s = s.replace('hevc_restore_v2', 'hevc_restore_v5')
s = s.replace("'model_ver': 'v2'", "'model_ver': 'v5'")
(here / 'convert_v5.py').write_text(s, encoding='utf-8')
r = (here / 'run_convert_v2.sh').read_text(encoding='utf-8')
r = r.replace('convert_v2.py', 'convert_v5.py').replace('hevc_restore_v2', 'hevc_restore_v5').replace('convert_v2.log', 'convert_v5.log')
(here / 'run_convert_v5.sh').write_text(r, encoding='utf-8')
print('written')
