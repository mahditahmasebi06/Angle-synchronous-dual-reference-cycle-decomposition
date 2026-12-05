"""Processing time per record (Table 12): every step of Algorithm 1 timed on all 236 records, plus the
closed-form calibration and batch inference. Writes results/timing.json with the CPU and library versions."""
import os, json, time, platform, warnings
import numpy as np
import paths
warnings.filterwarnings('ignore')
import scipy, sklearn
import evaluate as E, features, baselines as B, carm
from invariant import sort_phases

X, y = E.X, E.y


def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def closed_form(Vref):
    """|V2(LL)| = 0 as a 2x2 real linear system in g_b/g_a, g_c/g_a (ACB channels swapped first)."""
    V = Vref.copy()
    _, v1, v2 = carm.seq(V[:, None])
    if abs(v2[0]) > abs(v1[0]):
        V = V[[0, 2, 1]]
    a2, a = carm.A ** 2, carm.A
    Amat = np.array([[(a2 * V[1]).real, (a * V[2]).real], [(a2 * V[1]).imag, (a * V[2]).imag]])
    return np.linalg.solve(Amat, -np.array([V[0].real, V[0].imag]))


def ms(t0, t1):
    return (t1 - t0) * 1000.0


for x in X[:3]:                                   # warm-up (imports, caches)
    features.carm_features(np.asarray(x, float)); B.b1_stats_fs([x], 4096.0)

steps = {k: [] for k in ('frequency', 'resample', 'onset', 'calibration', 'calibration_closed_form',
                         'descriptors', 'spectral', 'features_total')}
C0, B10 = [], []
for x in X:
    x = np.asarray(x, float)
    t0 = time.perf_counter(); f = carm.estimate_frequency(x[:, 4:7]); t1 = time.perf_counter()
    Cc, _ = carm.angle_resample(x, f); t2 = time.perf_counter()
    k0 = carm.detect_onset(Cc)[0]; t3 = time.perf_counter()
    Vref = carm.cycle_phasor(Cc)[4:7, :max(min(k0, Cc.shape[1] - 2), 1)].mean(1)   # reference phasor (k < k0)
    t3b = time.perf_counter(); carm.ll_calibrate(Vref); t4 = time.perf_counter()
    closed_form(Vref); t4b = time.perf_counter()
    F, _ = features.carm_features(x); t5 = time.perf_counter()          # all 91 descriptors (repeats the steps above)
    b = sort_phases(B.b1_stats_fs([x], 4096.0), 9); t6 = time.perf_counter()
    for k, a, c in (('frequency', t0, t1), ('resample', t1, t2), ('onset', t2, t3), ('calibration', t3b, t4),
                    ('calibration_closed_form', t4, t4b), ('descriptors', t4b, t5), ('spectral', t5, t6),
                    ('features_total', t4b, t6)):
        steps[k].append(ms(a, c))
    C0.append(np.array(list(F.values()), float)); B10.append(b[0])
F0 = np.hstack([np.array(C0), np.array(B10)])

m = E.model('et', seed=0).fit(F0, y)
single = []
for i in range(len(y)):                                       # one record per call
    t0 = time.perf_counter(); m.predict_proba(F0[i][None]); single.append(ms(t0, time.perf_counter()))
batch = []
for r in range(20):                                           # one call for a test fold of 47 records
    t0 = time.perf_counter(); m.predict_proba(F0[:47]); batch.append(ms(t0, time.perf_counter()) / 47)
total = np.array(steps['features_total']) + np.array(single)  # end to end, one record per call

res = dict(n_records=len(y),
           median_ms={k: float(np.median(v)) for k, v in steps.items()},
           p95_ms={k: float(np.percentile(v, 95)) for k, v in steps.items()},
           classifier_single_ms=dict(median=float(np.median(single)), p95=float(np.percentile(single, 95))),
           classifier_batch47_ms_per_record=float(np.median(batch)),
           total_single_ms=dict(median=float(np.median(total)), p95=float(np.percentile(total, 95)),
                                max=float(np.max(total))),
           platform=dict(cpu=cpu_name(), logical_cpus=os.cpu_count(), python=platform.python_version(),
                         numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                         extra_trees_n_jobs=2))
json.dump(res, open(os.path.join(paths.RESULTS, 'timing.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
