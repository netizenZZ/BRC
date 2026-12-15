# BRC

**Background-Relative Counting for Backbone-Free Event-Wise Segmentation of Tiny UAVs**

| Benchmark | Evaluation | Event IoU (%) | Pretrained weights |
| :--- | :--- | ---: | :--- |
| EV-UAV | 24 test streams, 5 training runs | **91.09** ± 0.18 | [BRC and V1–V4](weights/evuav/) |
| ES-UAV | 10 folds, one test sequence per fold | **74.28** | [BRC and V2](weights/esuav/) |

BRC has **71,810 trainable parameters** and averages **19.9 ms per EV-UAV test stream** on an RTX 3090, excluding disk I/O.

## Quick start on EV-UAV

Use Linux with an NVIDIA GPU, CUDA-enabled PyTorch, and the CUDA toolkit (`nvcc`).
Place the 24 [EV-UAV](https://github.com/ChenYichen9527/EV-UAV) test files (`.npz`) in `data/ev_uav/test/` or set `BRC_EVUAV` to the directory containing `test/`.

From the repository root, install the dependencies and evaluate [`brc_s0`](weights/evuav/brc_s0/).

```bash
python -m pip install -r requirements.txt
python scripts/predict_evuav.py --weights weights/evuav/brc_s0 --out runs/pred_brc_s0
```

Expect **90.91%** event IoU in `runs/pred_brc_s0/counts.json` for this checkpoint. The EV-UAV result above averages five runs.

## Reproduction guide

[Setup](docs/reproduction.md#environment-and-data) · [Official metrics](docs/reproduction.md#ev-uav-evaluation) · [Training and variants](docs/reproduction.md#training-and-variants) · [ES-UAV](docs/reproduction.md#es-uav) · [Runtime and robustness](docs/reproduction.md#runtime-and-robustness)
