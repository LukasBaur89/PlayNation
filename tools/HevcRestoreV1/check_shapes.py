import sys, torch, numpy as np
sys.path.insert(0, '/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1')
from hevc_restore_v1 import HevcRestoreV1
X = torch.from_numpy(np.load('/mnt/e/pxplay/work/hevc_restore_data/groups/netflix_sparks/input_000.npy')[None, None])
print('X', tuple(X.shape), X.dtype)
xb = torch.stack([X[0, 0:1, 10:202, 20:212] for _ in range(8)])
print('xb', tuple(xb.shape))
m = HevcRestoreV1()
try:
    y = m(xb.float()); print('ok', tuple(y.shape))
except Exception as e:
    print('ERR', e)
print('--- file lines ---')
for i, l in enumerate(open('/mnt/e/pxplay/work/pylux-repo/tools/HevcRestoreV1/train_v1.py').read().splitlines()[77:87], 78):
    print(i, l[:150])
