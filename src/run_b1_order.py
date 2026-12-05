"""Two checks for the revised manuscript (results/b1_order.json).

A. Spectral statistics on the angle-resampled record. The nine B1 statistics per channel (std, max, kurtosis,
   harmonics 1, 2, 3, 5, 7 and the content above order 8) are computed on the resampled, self-calibrated record C
   instead of the raw record x:
     'order, pu'        currents in pu of I_base, voltages in pu of the calibrated positive sequence (Section 4);
     'order, 1st cycle' each channel scaled by the RMS of its first resampled cycle, as B1 does on x.
   Harmonics fall on exact bins (order h -> bin h*K of the K*M-point spectrum), so no window is needed.
   Clean scores (10 repeats / shuffles) and the frequency and noise scenarios of Section 3.3 (5 shuffles).

B. Records whose onset comes from the fallback of the onset rule: share of correct predictions under
   event-grouped CV (10 shuffles) for the full fusion, the whole-record profile + B1, the event descriptors + B1
   and B1 alone, split by onset type."""
import os, json
import numpy as np
import paths
import evaluate as E, features, baselines as B, carm
from invariant import sort_phases
from scenarios import add_noise, shift_freq
from sklearn.model_selection import StratifiedGroupKFold

X, y = E.X, E.y
OUT = os.path.join(paths.RESULTS, 'b1_order.json')
res = {}


def save():
    json.dump(res, open(OUT, 'w'), indent=1, default=float)


def stats9(v):
    """B1 statistics of one channel of the resampled record (v: K*M samples, K whole cycles)."""
    K = len(v) // carm.M
    sp = np.abs(np.fft.rfft(v)) / len(v) * 2
    h = [sp[o * K] for o in (1, 2, 3, 5, 7)]
    return [v.std(), np.abs(v).max(), ((v - v.mean()) ** 4).mean() / (v.var() + 1e-9) ** 2,
            *np.log1p(h), np.log1p(sp[8 * K:].sum())]


def order_stats(d, scaling):
    C = d['C']                                       # (7, K, M), voltages already self-calibrated (pu)
    K = C.shape[1]
    out = []
    for ch in range(7):
        v = C[ch].ravel()
        if scaling == 'pu':
            v = v / d['Ibase'] if ch < 4 else v      # currents in pu of I_base; voltages in pu of |V1|
        else:
            v = v / (np.sqrt((C[ch, 0] ** 2).mean()) + 1e-6)
        out += stats9(v)
    return np.array(out)


def represent(Xs):
    A, Opu, O1 = [], [], []
    for x in Xs:
        F, d = features.carm_features(np.asarray(x, float))
        A.append(list(F.values())); Opu.append(order_stats(d, 'pu')); O1.append(order_stats(d, 'first'))
    return np.array(A, float), sort_phases(np.array(Opu), 9), sort_phases(np.array(O1), 9)


def log(key, r):
    res[key] = dict(f1=r['f1'], acc=r['acc'], f1_per_rep=r['f1_per_rep'])
    print(f'{key:60s} mF1 {r["f1"][0]:.3f} ± {r["f1"][1]:.3f}', flush=True); save()


A0, Opu0, O10 = represent(X)
B10 = sort_phases(B.b1_stats(X), 9)                 # B1 phase-sorted, as in run_final.py
reps = {'B1 order, pu': Opu0, 'B1 order, 1st cycle': O10,
        'AS-DRCD + B1 order, pu': np.hstack([A0, Opu0]), 'AS-DRCD + B1 order, 1st cycle': np.hstack([A0, O10])}
for proto in ('strat', 'group'):
    for k, F in reps.items():
        log(f'main|{proto}|{k}', E.run(E.precomputed(F), proto, 'et'))

cor = {'SNR 30 dB': add_noise(X, 30), 'SNR 20 dB': add_noise(X, 20),
       'f = 49.5 Hz': shift_freq(X, 49.5), 'f = 50.5 Hz': shift_freq(X, 50.5)}
for cn, Xc in cor.items():
    Ac, Opuc, O1c = represent(Xc)
    tst = {'B1 order, pu': Opuc, 'B1 order, 1st cycle': O1c,
           'AS-DRCD + B1 order, pu': np.hstack([Ac, Opuc]), 'AS-DRCD + B1 order, 1st cycle': np.hstack([Ac, O1c])}
    for k in reps:
        Fa, Fb = reps[k], tst[k]
        log(f'robust|{cn}|{k}', E.run(lambda a, b, tr, te: (Fa[tr], Fb[te]), 'group', 'et', reps=5))

# ---------------- B. fallback records
names = features.feature_matrix(X[:1])[1]
WR = ['novq50', 'novq75', 'novq90', 'nov_max_over_med', 'nov_gt0.05', 'sup_gt0.05', 'nov_gt0.15', 'sup_gt0.15',
      'nov_gt0.5', 'sup_gt0.5', 'In_novq50', 'In_nov_gt0.05', 'Vnov_q50', 'Vnov_gt0.02', 'Vnov_gt0.05',
      'Vnov_gt0.15'] + [f'novspec{t}_{b}' for t in 'IV' for b in ('h1', 'h2_6', 'h7_15', 'h16')] + \
     [f'tmpl{t}_{q}' for t in 'IV' for q in ('thd', 'h3', 'h5')]
assert len(WR) == 30 and all(w in names for w in WR)
iw = [names.index(w) for w in WR]; ie = [i for i in range(len(names)) if i not in iw]
def uses_fallback(x):
    x = np.asarray(x, float)
    _, en, thr = carm.detect_onset(carm.angle_resample(x, carm.estimate_frequency(x[:, 4:7]))[0])
    return not (en > thr).any()


fallback = np.array([uses_fallback(x) for x in X])
var = {'fusion (91 + 63)': np.hstack([A0, B10]), 'whole-record profile (30) + B1': np.hstack([A0[:, iw], B10]),
       'event descriptors (61) + B1': np.hstack([A0[:, ie], B10]), 'B1 phase-sorted (63)': B10}
correct = {k: np.zeros(len(y)) for k in var}
for r in range(10):
    for j, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=r).split(X, y, E.groups)):
        for k, F in var.items():
            p = E.model('et', seed=5 * r + j).fit(F[tr], y[tr]).predict(F[te])
            correct[k][te] += (p == y[te])
res['fallback'] = dict(n_fallback=int(fallback.sum()), n_threshold=int((~fallback).sum()),
                       acc={k: dict(fallback=float(v[fallback].mean() / 10), threshold=float(v[~fallback].mean() / 10),
                                    all=float(v.mean() / 10)) for k, v in correct.items()})
print(json.dumps(res['fallback'], indent=1)); save()
print('DONE', flush=True)
