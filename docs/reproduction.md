# Reproducing the BRC results

[Back to the quick start](../README.md#quick-start-on-ev-uav) · [EV-UAV](#ev-uav-evaluation) · [Training](#training-and-variants) · [ES-UAV](#es-uav) · [Runtime](#runtime-and-robustness)

## Environment and data

The paper used Python 3.12, PyTorch 2.8.0 with CUDA 12.8, and Triton 3.4.0 on Linux.
The first import builds CUDA extensions in `brc/_build/`. Keep the CUDA toolkit and a C++ compiler available.
Run the commands from the repository root after installing the [dependencies](../requirements.txt).

The datasets are distributed separately. Relative paths below start at the repository root.
Override the [defaults](../brc/paths.py) with these environment variables.

| Variable | Default | Contents |
| --- | --- | --- |
| `BRC_EVUAV` | `data/ev_uav` | EV-UAV splits, one `.npz` file per stream |
| `BRC_EVUAV_REPO` | `third_party/EV-UAV` | [Official EV-UAV repository](https://github.com/ChenYichen9527/EV-UAV) for the full metrics |
| `BRC_ESUAV_CLIPS` | `data/es_uav/clips_8s` | All 83 converted ES-UAV clips |
| `BRC_RUNS` | `runs` | Default output root for ES-UAV. Explicit `--out` paths take precedence. |

Each [checkpoint folder](../weights/) contains `seeder.pt`, `judge.pt`, and `config.json`. Pass the folder to `--weights`.
The configuration records the variant, feature names, and thresholds.

## EV-UAV evaluation

The [quick start](../README.md#quick-start-on-ev-uav) uses the labeled `test/` split and writes one prediction file per stream.
Each input archive contains `ev_loc` (x, y, time in milliseconds) and `evs_norm` (zero-based columns 4 and 5 hold the target label and instance ID).

For the full metrics, place the official repository in `third_party/EV-UAV` or set `BRC_EVUAV_REPO` to its root.
Run the evaluator on the predictions from the quick start.

```bash
python scripts/eval_evuav_official.py runs/official_brc_s0.json runs/pred_brc_s0/pred/test
```

Use [`brc_s0` through `brc_s4`](../weights/evuav/) for the five runs in Table II.
Each run pools events across 24 streams. The last row reports the mean and sample standard deviation across runs.

| Checkpoint | TP / FP / FN | IoU (%) | ACC (%) | P<sub>d</sub> (%) | F<sub>a</sub> (10⁻⁴) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `brc_s0` | 68,615 / 4,070 / 2,792 | 90.91 | 96.09 | 95.58 | 0.080 |
| `brc_s1` | 68,705 / 4,155 / 2,702 | 90.93 | 96.22 | 95.52 | 0.077 |
| `brc_s2` | 68,675 / 3,984 / 2,732 | 91.09 | 96.17 | 95.43 | 0.077 |
| `brc_s3` | 68,733 / 3,873 / 2,674 | 91.30 | 96.26 | 95.37 | 0.076 |
| `brc_s4` | 68,840 / 4,039 / 2,567 | 91.24 | 96.41 | 95.49 | 0.080 |
| **Mean ± SD** | | **91.09 ± 0.18** | 96.23 ± 0.12 | 95.48 ± 0.08 | 0.078 ± 0.002 |

## Training and variants

Training requires `train/`, `val/`, and `test/` under `BRC_EVUAV`. The training script saves weights, `result.json`, and test predictions under `--out`.

```bash
python scripts/train_evuav.py --out runs/brc_s0 --variant brc --copies all --seed 0
python scripts/eval_evuav_official.py runs/official.json runs/brc_s0/pred/test
```

The table gives **seed 0** IoU on the original test streams. The paper averages the variant comparisons over five runs.
Use a separate output directory per seed. Fresh training runs can differ slightly across GPU environments.

| Checkpoint | `--variant` | `--copies` | IoU (%) |
| --- | --- | --- | ---: |
| `brc_s0` | `brc` | `all` | 90.91 |
| `v1_s0` | `v2` | `orig` | 92.11 |
| `v2_s0` | `v2` | `all` | 92.68 |
| `v3_s0` | `v3` | `all` | 92.19 |
| `v4_s0` | `brc` | `orig` | 90.43 |

`orig` uses only the original streams. `all` adds three noise levels and one thinned copy.
For a short setup check, add `--smoke` to the training command and `--allow-partial` to the evaluator.

## ES-UAV

Replace `RAW_DIR` with the directory holding the ten sequence folders, each containing `label_opint.csv`.
Convert all ten sequences before running any fold. The [fold protocol](../brc/esuav/protocol.py) uses each clip's position in the sorted list of 83 clips.

```bash
python scripts/esuav_convert.py 004 007 010 011 012 013 014 015 016 017 --src RAW_DIR --out data/es_uav
```

Use the [released checkpoints](../weights/esuav/) to evaluate each fold. The summary script reads the per-fold `result.json` files and writes `runs/esuav/summary.json` by default.

```bash
for fold in {1..10}; do
  python scripts/run_esuav_fold.py --fold "$fold" --weights "weights/esuav/brc_f$fold"
done
python scripts/summarize_esuav.py
```

For V2, change `brc_f` to `v2_f` in the checkpoint path. The ten-fold mean stays `null` until all ten folds for that variant finish.

To train a fold from scratch, use a separate output directory to preserve the checkpoint evaluation.

```bash
python scripts/run_esuav_fold.py --fold 1 --variant brc --out runs/train/brc_f1_s0
```

| Variant | IoU (%) | ACC (%) | P<sub>d</sub> (%) | F<sub>a</sub> (10⁻⁶) |
| --- | ---: | ---: | ---: | ---: |
| BRC | **74.28** | 94.37 | 91.75 | 32.57 |
| V2 | 63.52 | 89.10 | 93.39 | 55.74 |

The summary uses `Fa_e6` (10⁻⁶). Divide by 100 for the paper's 10⁻⁴ units.

<details>
<summary>BRC results by test sequence</summary>

| Fold | Sequence | IoU (%) |
| ---: | --- | ---: |
| 1 | `012` | 93.87 |
| 2 | `016` | 11.88 |
| 3 | `017` | 70.53 |
| 4 | `015` | 82.10 |
| 5 | `013` | 63.47 |
| 6 | `004` | 69.15 |
| 7 | `007` | 59.31 |
| 8 | `010` | 98.02 |
| 9 | `011` | 99.23 |
| 10 | `014` | 95.20 |

</details>

## Runtime and robustness

Run the [EV-UAV quick start](../README.md#quick-start-on-ev-uav) first. The benchmark compares its output with the saved reference labels.
For each stream, it takes the median of five timed passes after two warm-up passes. The reported time averages those medians across 24 streams.

```bash
python scripts/benchmark_runtime.py --weights weights/evuav/brc_s0 --out runs/runtime.json --ref runs/pred_brc_s0/pred/test
```

The perturbation evaluation compares the released BRC and V2 checkpoints on the same test streams.

```bash
python scripts/eval_perturbations.py runs/perturb.json weights/evuav/brc_s0 weights/evuav/v2_s0
```
