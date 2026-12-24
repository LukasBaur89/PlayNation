import subprocess, numpy as np
D = '/mnt/f/a64data/raw/new_sources/netflix_nocturne_exr_s4/'
fn = 'nocturne_120fps_s01e04_vdm_hdr_p3d65_pq_20180307_02_3840x2160_dovi_4000nit_%07d.exr'
ys = []
for k in range(12):
    f = D + fn % (4000 + 4 * k)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', f, '-frames:v', '1', '-vf', 'scale=384:216', '-f', 'rawvideo', '-pix_fmt', 'gbrpf32le', 'pipe:1'], capture_output=True, timeout=120)
    a = np.frombuffer(r.stdout, dtype='<f4').reshape(3, 216, 384)
    ys.append(0.2627 * a[2] + 0.6780 * a[0] + 0.0593 * a[1])
d = [round(float(np.abs(ys[i] - ys[i - 1]).mean()), 5) for i in range(1, 12)]
print('NOCTURNE stride4 luma diffs', d)
print('min', min(d), 'median', round(float(np.median(d)), 5), 'means', [round(float(y.mean()), 4) for y in ys][:4])
print('distinct frames all unique input sha check separately')
