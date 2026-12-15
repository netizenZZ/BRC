# BRC: Background-Relative Counting for event-wise segmentation of tiny UAVs

Code and trained weights for the paper. BRC labels every event of a stream as target or background. For each event it
counts the events in short and long velocity tubes and in boxes around it, and turns every count into a saliency
relative to the **local background rate** of the event's neighborhood. A small MLP (the seeder) selects confident target
events as seeds. A second stage counts the seeds near every event, including matched-velocity counts on a velocity grid,
and a second MLP (the judge) labels all events.

## Requirements

* Linux with an NVIDIA GPU and the CUDA toolkit (`nvcc`). Two counting kernels are CUDA extensions compiled with
  `torch.utils.cpp_extension.load_inline` on first import (cached in `brc/_build/`), and two are Triton kernels.
* Python packages: see `requirements.txt`. The results of the paper were obtained with PyTorch 2.8.0 (CUDA 12.8) on a
  single NVIDIA GPU.

## Data

**EV-UAV.** The release of EV-UAV with `train/`, `val/`, and `test/` folders and one `.npz` file per stream, with keys
`ev_loc` (x, y, t in ms) and `evs_norm` (column 4: target label, column 5: instance id). Set `BRC_EVUAV` to its folder
(default `data/ev_uav`). The official metrics use the EV-UAV repository (`configs/evisseg_evuav.yaml` and `utils/eval.py`);
set `BRC_EVUAV_REPO` to its folder (default `third_party/EV-UAV`).

**ES-UAV.** Convert the ten released sequences (`NNN/label_opint.csv`) to 8-s segments in the EV-UAV layout, after the
removal of the stuck pixels:

```
python scripts/esuav_convert.py 004 007 010 011 012 013 014 015 016 017 --src RAW_DIR --out data/es_uav
```

This writes 83 segments to `data/es_uav/clips_8s/`. Set `BRC_ESUAV_CLIPS` if they are elsewhere. All 83 segments are
needed even for one fold, because the random streams of the training copies are seeded with the index of a segment in
the sorted list.

Outputs go to `BRC_RUNS` (default `runs`).

## Code

| File | Content |
|---|---|
| `brc/tube_table.py`, `brc/pixel_index.py` | velocity tubes as integer offset tables; per-pixel index of an event set |
| `brc/tube_triton.py`, `brc/tube_cuda.py` | exact tube and box counts (Triton; CUDA kernel grouped by pixel offset) |
| `brc/velocity_grid.py` | matched-velocity seed counts on a velocity grid (CUDA) |
| `brc/event_counts.py`, `brc/seed_votes.py`, `brc/grid_votes.py` | first-stage counts, seed counts, three grid scales |
| `brc/local_rate.py` | local background rate (8 px x 8 px x 50 ms cells, two rings) and the seeder saliencies |
| `brc/design.py`, `brc/features.py` | feature designs: raw counts with the stream-level rate (V2), BRC saliencies |
| `brc/stages.py` | the two stages, the training copies (noise injection, thinning), row weights, MLPs |
| `brc/perturb.py` | test perturbations: noise, thinning, replay speed, hot pixels, ramp, bursts, local clutter |
| `brc/fast_gpu.py` | GPU implementation of BRC inference used for the runtime |
| `brc/esuav/` | the same pipeline at 1280 x 720, the ten-fold protocol, and its metrics |

## Released weights

`weights/evuav/<name>/` and `weights/esuav/<variant>_f<F>/` hold `seeder.pt`, `judge.pt`, and `config.json` (variant,
theta = 0.9, the threshold tau chosen on validation, and the feature names).

| Folder | Paper | Features | Training copies |
|---|---|---|---|
| `evuav/brc_s0` ... `brc_s4` | BRC, five training runs | saliencies relative to the local rate | orig, n0.25, n0.5, n1, k0.5 |
| `evuav/v1_s0` | V1 | raw counts and the stream-level rate | orig |
| `evuav/v2_s0` | V2 | raw counts and the stream-level rate | all five |
| `evuav/v3_s0` | V3 | saliencies relative to the stream-level rate | all five |
| `evuav/v4_s0` | V4 | saliencies relative to the local rate | orig |
| `esuav/brc_f1` ... `brc_f10` | BRC on ES-UAV, folds 1-10 | as `evuav/brc` | all five |
| `esuav/v2_f1` ... `v2_f10` | V2 on ES-UAV, folds 1-10 | as `evuav/v2` | all five |

## Reproducing the results

**EV-UAV, released weights.** Label the test split and compute the official metrics:

```
python scripts/predict_evuav.py --weights weights/evuav/brc_s0 --out runs/pred_brc_s0
python scripts/eval_evuav_official.py runs/official_brc_s0.json runs/pred_brc_s0/pred/test
```

**EV-UAV, training.**

```
python scripts/train_evuav.py --out runs/brc_s0 --variant brc --copies all --seed 0
python scripts/eval_evuav_official.py runs/official.json runs/brc_s0/pred/test
```

`--variant v2 --copies orig` trains V1, `--variant v2` V2, `--variant v3` V3, and `--variant brc --copies orig` V4.
`--seed 1` to `4` repeat the run with other initializations and batch orders; the training rows do not depend on it.
`--smoke` runs a few streams for one epoch to check the setup.

**Robustness (perturbed test streams).**

```
python scripts/eval_perturbations.py runs/perturb.json weights/evuav/brc_s0 weights/evuav/v2_s0
```

**Runtime.** Times the GPU implementation on the 24 test streams and checks that its labels equal those of the
reference pipeline:

```
python scripts/benchmark_runtime.py --weights weights/evuav/brc_s0 --out runs/runtime.json --ref runs/pred_brc_s0/pred/test
```

**ES-UAV, ten folds.** Train and test one fold, or test with the released weights; then summarize:

```
python scripts/run_esuav_fold.py --fold 1 --variant brc
python scripts/run_esuav_fold.py --fold 1 --weights weights/esuav/brc_f1 --out runs/esuav/brc_f1_s0
python scripts/summarize_esuav.py
```

## Expected results

**EV-UAV test split** (24 streams). `train_evuav.py` and `predict_evuav.py` report the event IoU over the split
(`result.json` / `counts.json`); `eval_evuav_official.py` reports the official IoU, ACC, P_d, and F_a. The released
weights give:

| Weights | TP / FP / FN | IoU (%) | ACC (%) | P_d (%) | F_a (1e-4) |
|---|---|---|---|---|---|
| `brc_s0` | 68,615 / 4,070 / 2,792 | 90.91 | 96.09 | 95.58 | 0.080 |
| `brc_s1` | 68,705 / 4,155 / 2,702 | 90.93 | 96.22 | 95.52 | 0.077 |
| `brc_s2` | 68,675 / 3,984 / 2,732 | 91.09 | 96.17 | 95.43 | 0.077 |
| `brc_s3` | 68,733 / 3,873 / 2,674 | 91.30 | 96.26 | 95.37 | 0.076 |
| `brc_s4` | 68,840 / 4,039 / 2,567 | 91.24 | 96.41 | 95.49 | 0.080 |
| mean +- sample std. | | 91.09 +- 0.18 | 96.23 +- 0.12 | 95.48 +- 0.08 | 0.078 +- 0.002 |

The variants give an IoU of 92.11 (`v1_s0`), 92.68 (`v2_s0`), 92.19 (`v3_s0`), and 90.43 (`v4_s0`) on the original test
streams. The paper compares the variants under the perturbations of `eval_perturbations.py` and reports means over
five training runs per variant.

**Runtime.** BRC averaged 19.9 ms per EV-UAV test stream in direct measurements on an NVIDIA GeForce RTX 3090.
Following `benchmark_runtime.py`, we took the median of five timed passes after two warm-up passes for each
stream, then averaged the medians over the 24 streams. Timing covers the full GPU pipeline and excludes disk I/O.

**ES-UAV, ten folds** (`summarize_esuav.py`, one training run per fold):

| Variant | IoU (%) | ACC (%) | P_d (%) | `Fa_e6` (1e-6) |
|---|---|---|---|---|
| BRC | 74.28 | 94.37 | 91.75 | 32.57 |
| V2 | 63.52 | 89.10 | 93.39 | 55.74 |

`Fa_e6` is in units of 1e-6; the paper reports the same values in units of 1e-4 (0.326 and 0.557). IoU of BRC per test
sequence: 012 93.87, 016 11.88, 017 70.53, 015 82.10, 013 63.47, 004 69.15, 007 59.31, 010 98.02, 011 99.23, 014 95.20.

GPU training is not guaranteed to be bit-for-bit reproducible, so a new training run may differ slightly from the
released weights. Inference with the released weights is deterministic.
