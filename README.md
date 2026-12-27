# FlaxMultitaskDrivingFinetune

A small Flax transformer that reads the last 3.2 seconds of a drive and predicts three things about the next 2 seconds.
I train it on real nuScenes logs from Boston and Singapore and test how well it moves from one city to the other.
I compare LoRA, full fine-tuning and training from scratch, and I check all of them against boosted trees.

Hardware: a 4-core GitHub Actions runner (AMD EPYC 9V74), CPU only. No GPU or TPU was used.

## Results

nuScenes v1.0-trainval, 850 scenes, split by log so that no drive is in both training and test.
Neural network rows are the mean of 3 seeds. Brackets are 95% intervals from resampling the test logs.

**Both cities together** (17,457 training and 3,719 test windows, [`results/both_cities.json`](results/both_cities.json))

| | event macro-F1 | event accuracy | gap error, m | hard brake PR-AUC |
|---|---|---|---|---|
| Transformer (800k parameters) | 0.580 [0.532, 0.623] | **0.840** [0.807, 0.864] | 9.88 [7.85, 12.46] | 0.261 [0.073, 0.392] |
| Boosted trees | **0.614** [0.569, 0.670] | 0.761 [0.712, 0.804] | **9.05** [6.96, 11.73] | **0.326** [0.046, 0.492] |
| "The next 2 s are like the last 2 s" | 0.488 [0.445, 0.521] | 0.751 [0.708, 0.790] | 10.88 [8.32, 14.17] | 0.311 [0.197, 0.515] |

The transformer has the best accuracy. Boosted trees are ahead on the other three, and the intervals overlap.
Only 30 test windows have a hard brake, so the last column cannot rank the models.

**Moving to a new city** ([`results/city_shift.json`](results/city_shift.json))

| model, tested on the new city | Boston → Singapore F1 | accuracy | Singapore → Boston F1 | accuracy |
|---|---|---|---|---|
| Old city only | 0.512 | 0.771 | 0.422 | 0.661 |
| + LoRA, 500 steps (17,926 trained parameters) | 0.546 | 0.786 | 0.586 | 0.873 |
| + full fine-tuning, 500 steps | 0.569 | 0.790 | 0.599 | 0.875 |
| + heads only, 500 steps (1,542 parameters) | 0.538 | 0.779 | 0.525 | 0.859 |
| New city from scratch, 500 steps | 0.542 | 0.784 | 0.604 | 0.879 |
| New city from scratch, 2,000 steps | 0.542 | 0.771 | 0.615 | 0.874 |
| Boosted trees trained on the new city | **0.590** | 0.757 | **0.644** | 0.857 |

- Going from Singapore to Boston costs a lot, and 500 steps of LoRA win nearly all of it back while training 2% of the weights. A LoRA step took 80 ms and a full step 116 ms.
- Pretraining on the other city did not help: a model trained from scratch for the same 500 steps does about as well.
- The gap error did not improve with fine-tuning in Singapore (12.6 m before, 13.0 m after LoRA).

**Hard-brake probabilities.** Rescaling them on validation logs lowered the calibration error from 0.0080 to 0.0056. With a 0.8% base rate both are small.

Earlier versions of this README had tables for calibration, prevalence, loss weights and city recovery that did not come from runs, and its LoRA rows trained only the heads. Those numbers are gone, and none of them should be reused.

## What is validated

- **Checked:** the results above; no feature sees the future and no log crosses a split (tests); LoRA starts identical to the base model and changes only its own weights and the heads (tests); sharded gradients equal single-device gradients (test).
- **Not checked:** any GPU or TPU, any speed-up from more devices, other datasets, camera or lidar input, or use in a car.

## How it works

`loaders/nuscenes.py` turns the label tables into 10 Hz rows (speed, turning, gap to the vehicle ahead, road users nearby, rain, night). `data/sql.py` cuts windows with DuckDB and splits them by log. The labels describe the next 2 seconds:

- **event**: steady, turns (over 15°), slows or speeds up (by over 1.5 m/s)
- **gap**: the smallest distance to the vehicle ahead, up to 60 m
- **hard brake**: deceleration above 2.5 m/s²

`models/lora.py` adds rank-8 LoRA to the attention query and value weights. `experiments/run.py` picks the loss weights on validation logs and writes every file in `results/`.

## How to run

```bash
make setup && source .venv/bin/activate
make test
make data train    # made-up logs, to try the code without a download
```

For the real results, accept the nuScenes terms, unpack `v1.0-trainval_meta.tgz` (no sensor data needed) into `nuscenes/`, then:

```bash
python -m fmdf.loaders.nuscenes --root nuscenes
python -m fmdf.data.sql
python -m fmdf.experiments.run    # about 1 h 40 min on 4 CPU cores
```

The `nuscenes` workflow does the same on GitHub Actions. No nuScenes data is in this repo.

## Limitations

- 11 test logs are few. Most differences between models are smaller than the intervals.
- Road users are labelled twice a second, so the gap between labels is estimated from their last speed.
- Labels come from the car's own motion. "Hard brake" is a threshold, not a near miss.
- There is one model size, and LoRA was tried with one rank.

## What I learned

- TODO
- TODO
- TODO
