# Angle-synchronous dual-reference cycle decomposition (AS-DRCD)

Code for the manuscript *"Angle-synchronous dual-reference cycle decomposition with line-voltage
self-calibration for incipient fault detection and classification in resonant-earthed overhead distribution
networks"*.

AS-DRCD detects and classifies incipient faults in substation waveform records. The labelled field records used
to develop and evaluate it come from overhead lines of 10 kV, 50 Hz networks earthed through arc-suppression
(Petersen) coils, where arcing earth faults often extinguish and reignite before they become permanent; the
line-voltage self-calibration is designed to keep the zero-sequence voltage of these earth faults.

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
python dataset_example.py      # data of Fig. 1 (one raw record, records per class and subtype)
python prepare_oscgrid.py      # data/oscgrid/u6400_recs.npz
python make_features.py        # cache/: baseline features B1-B5
python run_detection.py        # Table 6 (detection), pickup sensitivity
python run_final.py            # Tables 7, 9, 10, Figs. 10 and 14 (about 30 min on 2 cores)
python run_extra.py            # Table 8, Figs. 12, 13 and 15
python timing.py               # Table 12: processing time of every step on all 236 records, with CPU and versions
python paper_stats.py          # Figs. 8 and 11
python oscgrid_calib.py        # Fig. 17
python figure_data.py          # data of Figs. 6, 9 and 13
python figs_waveforms.py       # Figs. 2, 3, 5 and 7
python run_b1_order.py         # B1 statistics on the resampled record (Sections 4.7, 6.7) and fallback records (Section 6.4)
python run_revision.py         # fold-level t-tests, Table 8 AUC, fused-model ablations (Table 10b),
                               # noise diagnostics, OscGrid detector checks, VT-gain test (about 60 min)
python bo_window2.py ABC       # Section 6.9, Table 11: Bayesian search over 13 time-window parameters (about 2 h)
python window_example.py       # data of Fig. 16a-b
cd ../charts
python charts_a.py && python charts_b.py && python charts_c.py && python charts_d.py && python charts_e.py && python render.py   # Figs. 1, 4, 6, 8-17
```

| Paper item | Script | Output |
| --- | --- | --- |
| Table 6 | `src/run_detection.py` | `results/detection_summary.json`, `results/detect_stats2.json` |
| Tables 7, 9, 10; Figs. 10, 14 | `src/run_final.py` | `results/final.json` |
| Table 8; Figs. 12, 13, 15 | `src/run_extra.py` | `results/extra.json` |
| Table 12, Section 6.11 | `src/timing.py` | `results/timing.json` |
| Sections 4.7, 6.4, 6.7 (B1 on the resampled record, fallback records) | `src/run_b1_order.py` | `results/b1_order.json` |
| Figs. 8, 11 | `src/paper_stats.py` | `results/paper_stats.json` |
| Fig. 17 | `src/oscgrid_calib.py` | `results/oscgrid_calibration.json` |
| Section 6.9, Table 11, Fig. 16 | `src/bo_window2.py`, `src/window_example.py` | `results/window_search2.json`, `results/window_example.json` |
| Figs. 6, 9, 13 | `src/figure_data.py` | `results/descriptor_dump.json`, `results/detect_example.json` |
| Significance tests, Table 8, Table 10b, Sections 3.3, 4.2, 4.3, 6.1, 6.2, 6.6, 6.7 | `src/run_revision.py` | `results/revision.json` |
| Figs. 2, 3, 5, 7 | `src/figs_waveforms.py` | `charts/png/fig_samples.png`, `fig_scenarios.png`, `fig_calibration.png`, `fig_maps.png` |
| Fig. 1 | `src/dataset_example.py`, `charts/charts_e.py` | `results/dataset_example.json`, `charts/png/fig_dataset.png` |
| Figs. 4, 6, 8–17 | `charts/*.py`, `charts/render.py` | `charts/png/fig_*.png` |

Figure files: 1 `fig_dataset`, 2 `fig_samples`, 3 `fig_scenarios`, 4 `fig_framework`, 5 `fig_calibration`,
6 `fig_detection`, 7 `fig_maps`, 8 `fig_v0traj`, 9 `fig_descriptors`, 10 `fig_confusion`, 11 `fig_recall`,
12 `fig_tsne`, 13 `fig_importance`, 14 `fig_robustness`, 15 `fig_sensitivity`, 16 `fig_windows`,
17 `fig_oscgrid`.

`src/bo_window.py` is the first, smaller search over the onset, template and post-onset windows
(`results/window_search.json`); `src/bo_window2.py` extends it to all thirteen time-window parameters. The window
settings live in `carm.WIN`; the paper setting (one-cycle frames, no overlap, one-cycle novelty lag) runs the
cycle-based code and reproduces the published features exactly.

## Use of AI-assisted tools

Parts of this code and the plotting scripts were written with the assistance of Claude Opus 5.5 (Anthropic).
The authors specified the methods, checked the code and its outputs, and take responsibility for them.

## Citation

If you use this code, please cite the article (reference to be added on publication).
