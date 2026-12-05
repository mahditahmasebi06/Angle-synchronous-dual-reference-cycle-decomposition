"""Data behind the dataset figure: one raw record (SIF record 13, all seven channels, every second sample) and the
number of records per class and subtype. Writes results/dataset_example.json."""
import os, json
import numpy as np
import paths

d = np.load(paths.DATA_NPZ, allow_pickle=True)
X, y, ys = d['X'], d['y'], d['ys']
i = 12                                                   # record 13, the SIF example used in Figs. 6 and 16
x = np.asarray(X[i], float)
sub = {int(s): int((ys == s).sum()) for s in np.unique(ys)}
cls_of = {int(s): int(y[ys == s][0]) for s in np.unique(ys)}
out = dict(idx=i, fs=4096, n=int(x.shape[0]), I=np.round(x[::2, :4], 2).tolist(), V=np.round(x[::2, 4:], 1).tolist(),
           classes=['SIF', 'MIF', 'PF', 'TD'], n_class=np.bincount(y, minlength=4).tolist(),
           subtypes=[dict(s=s, cls=cls_of[s], n=sub[s]) for s in sorted(sub)])
json.dump(out, open(os.path.join(paths.RESULTS, 'dataset_example.json'), 'w'))
print('dataset_example.json written', out['n_class'], [(s['s'], s['n']) for s in out['subtypes']])
