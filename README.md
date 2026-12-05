# Angle-synchronous dual-reference cycle decomposition (AS-DRCD)

Code for the manuscript *"Angle-synchronous dual-reference cycle decomposition with line-voltage
self-calibration for incipient fault detection and classification in resonant-earthed overhead distribution
networks"* (submitted to the International Journal of Electrical Power & Energy Systems).

AS-DRCD detects and classifies incipient faults in substation waveform records. The labelled field records used
to develop and evaluate it come from overhead lines of 10 kV, 50 Hz networks earthed through arc-suppression
(Petersen) coils, where arcing earth faults often extinguish and reignite before they become permanent; the
line-voltage self-calibration is designed to keep the zero-sequence voltage of these earth faults. The method
makes no assumption specific to overhead lines or cables, but cable feeders and other earthing methods have not
been tested.

| Stage | Step | Settings used in the paper |
| --- | --- | --- |
| I. Signal conditioning | Frequency tracking from the dominant sequence phasor (positive, or negative for ACB channels) | 3 iterations, accepted 47.5–52.5 Hz |
| | Angle-synchronous resampling | M = 128 samples per cycle, K = ⌊(N−1)f/fs⌋ complete cycles (16 at 50 Hz; input fs = 4096 Hz, 81.92 samples/cycle) |
| | Onset (MAD change point) | reference = novelty of cycles 1–3; fallback: cycle of largest novelty |
| | Line-voltage self-calibration of the VT gains | on the averaged reference phasor (cycles before the onset); L-BFGS-B, 10 starts, gain ratios ≤ 4:1, V0 preserved |
| II. Detection | C1: current novelty contrast and amplitude | R ≥ 3 and A ≥ 0.2 (pu of load current) |
| | C2: neutral-voltage displacement | max \|V0\|/\|V1\| ≥ 0.3 |
| III. Representation | Novelty map N = C(k) − C(k−1), superimposed map S = C(k) − T | noise floor from orders 0.6–0.93 of the input Nyquist order fs/(2f) (25–38 at 4096 Hz) |
| | 91 phase-invariant descriptors + 63 phase-sorted spectral statistics | 154 features per record |
| IV. Classification | Extra-Trees | 300 trees, √d features per split, balanced class weights |

## Layout

```
src/        method, baselines, evaluation protocols and experiment scripts
charts/     figure scripts (SVG charts rendered to PNG with Playwright/Chromium) and the rendered figures in charts/png/
results/    JSON files with every number reported in the paper
data/       downloaded datasets (not part of the repository; created by the preparation scripts)
cache/      cached baseline features (created by src/make_features.py)
```

Core modules: `carm.py` (frequency tracking, angle resampling, onset, N/S maps, line-voltage self-calibration),
`features.py` (91 descriptors), `baselines.py` (B1–B5), `invariant.py` (phase sorting), `evaluate.py`
(stratified and event-grouped cross-validation), `scenarios.py` (noise and off-nominal frequency),
`mini7z.py` (standard-library 7z extractor for the OscGrid archive).

## Requirements

Python ≥ 3.11 with NumPy, SciPy, scikit-learn and Matplotlib (`pip install -r requirements.txt`).
The results were produced with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9 and Matplotlib 3.11.
The SVG charts are rendered with Playwright (`pip install playwright && playwright install chromium`).

## Data

1. **Field incipient-fault dataset** (Xiong et al., IEEE Trans. Smart Grid 2020; 236 records, SIF/MIF/PF/TD,
   12 subtypes; recorded in July 2016 on 103 overhead lines of 10 kV, 50 Hz networks earthed through
   arc-suppression coils; 4 cycles before and 12 cycles after the trigger at 4096 Hz):
   clone <https://github.com/xiongsiheng/Incipient-fault-waveform-dataset> into `data/`
   (IEEE DataPort: <https://doi.org/10.21227/bwjy-7e05>).
2. **OscGrid** (independent recordings, used for the calibration and false-detection checks): download
   `unlabeled_50_6400.7z` from <https://doi.org/10.6084/m9.figshare.28465427> into `data/oscgrid/`.
   OscGrid is distributed under CC BY-NC-ND 4.0; this repository contains no OscGrid data.

Paths can be changed with the environment variables `XIONG_DIR`, `OSCGRID_7Z`, `ASDRCD_DATA`,
`ASDRCD_RESULTS` and `ASDRCD_CACHE` (see `src/paths.py`).

## Reproducing the paper

```bash
cd src
python prepare_xiong.py        # data/xiong.npz
python prepare_oscgrid.py      # data/oscgrid/u6400_recs.npz
python make_features.py        # cache/: baseline features B1-B5
python run_detection.py        # Table 6 (detection), pickup sensitivity
python run_final.py            # Tables 7, 9, 10, Figs. 9 and 13 (about 30 min on 2 cores)
python run_extra.py            # Table 8, Table 12, Figs. 11, 12 and 14
python paper_stats.py          # Figs. 7 and 10
python oscgrid_calib.py        # Fig. 16
python figure_data.py          # data of Figs. 5, 8 and 12
python figs_waveforms.py       # Figs. 1, 2, 4 and 6
python run_revision.py         # fold-level t-tests, Table 8 AUC, fused-model ablations (Table 10b),
                               # noise diagnostics, OscGrid detector checks, VT-gain test (about 60 min)
python bo_window2.py ABC       # Section 6.9, Table 11: Bayesian search over 13 time-window parameters (about 2 h)
python window_example.py       # data of Fig. 15a-b
cd ../charts
python charts_a.py && python charts_b.py && python charts_c.py && python charts_d.py && python render.py   # Figs. 3, 5, 7-16
```

| Paper item | Script | Output |
| --- | --- | --- |
| Table 6 | `src/run_detection.py` | `results/detection_summary.json`, `results/detect_stats2.json` |
| Tables 7, 9, 10; Figs. 9, 13 | `src/run_final.py` | `results/final.json` |
| Tables 8, 12; Figs. 11, 12, 14 | `src/run_extra.py` | `results/extra.json` |
| Figs. 7, 10 | `src/paper_stats.py` | `results/paper_stats.json` |
| Fig. 16 | `src/oscgrid_calib.py` | `results/oscgrid_calibration.json` |
| Section 6.9, Table 11, Fig. 15 | `src/bo_window2.py`, `src/window_example.py` | `results/window_search2.json`, `results/window_example.json` |
| Figs. 5, 8, 12 | `src/figure_data.py` | `results/descriptor_dump.json`, `results/detect_example.json` |
| Section 5.1 tests, Table 8, Table 10b, Sections 3.3, 4.2, 4.3, 6.1, 6.7, 6.11 | `src/run_revision.py` | `results/revision.json` |
| Figs. 1, 2, 4, 6 | `src/figs_waveforms.py` | `charts/png/fig_samples.png`, `fig_scenarios.png`, `fig_calibration.png`, `fig_maps.png` |
| Figs. 3, 5, 7–16 | `charts/*.py`, `charts/render.py` | `charts/png/fig_*.png` |

Figure files: 1 `fig_samples`, 2 `fig_scenarios`, 3 `fig_framework`, 4 `fig_calibration`, 5 `fig_detection`,
6 `fig_maps`, 7 `fig_v0traj`, 8 `fig_descriptors`, 9 `fig_confusion`, 10 `fig_recall`, 11 `fig_tsne`,
12 `fig_importance`, 13 `fig_robustness`, 14 `fig_sensitivity`, 15 `fig_windows`, 16 `fig_oscgrid`.

`src/bo_window.py` is the first, smaller search over the onset, template and post-onset windows
(`results/window_search.json`); `src/bo_window2.py` extends it to all thirteen time-window parameters. The window
settings live in `carm.WIN`; the paper setting (one-cycle frames, no overlap, one-cycle novelty lag) runs the
cycle-based code and reproduces the published features exactly.

## Use of AI-assisted tools

Parts of this code and the plotting scripts were written with the assistance of Claude Opus 5.5 (Anthropic).
The authors specified the methods, checked the code and its outputs, and take responsibility for them.

## Citation

If you use this code, please cite the article (reference to be added on publication).
