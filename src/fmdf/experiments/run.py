"""Every experiment: loss weights, both cities together, and moving between cities.

Writes loss_weights.json, both_cities.json and city_shift.json. All choices are
made on validation logs; test logs are only used for the reported scores.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from fmdf.data.labels import FEATURES
from fmdf.data.pipeline import Scaler, Windows, read_windows
from fmdf.eval.baselines import boosted_trees, carry_on
from fmdf.eval.calibration import calibration, fit_scaling, sigmoid
from fmdf.eval.metrics import log_interval, score
from fmdf.models.lora import MODES
from fmdf.models.transformer import DrivingModel
from fmdf.train.loop import init_params, predict, train

CITIES = ["boston", "singapore"]


def pick(preds: dict, index: np.ndarray) -> dict:
    return {k: v[index] for k, v in preds.items()}


def report(data: Windows, runs: list[dict]) -> dict:
    """Mean score over seeds, the spread of seeds, and a 95% interval over logs."""
    each = [score(data, p) for p in runs]

    def mean_score(index: np.ndarray) -> dict:
        part = data.take(index)
        scores = [score(part, pick(p, index)) for p in runs]
        return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}

    interval = log_interval(data, mean_score)
    return {
        k: {
            "mean": round(float(np.mean([s[k] for s in each])), 4),
            "seeds": [round(s[k], 4) for s in each],
            "ci95": [round(v, 4) for v in interval[k]],
        }
        for k in each[0]
    }


class Lab:
    def __init__(self, windows: str, config: dict, seeds: int, out: Path) -> None:
        self.windows, self.config, self.seeds, self.out = windows, config, range(seeds), out
        self.model = DrivingModel(**config["model"])

    def read(self, split: str, cities: list[str]) -> Windows:
        return read_windows(self.windows, split, cities)

    def pretrain(self, data: Windows, seed: int, config: dict | None = None, steps: int | None = None):
        config = config or self.config
        params = init_params(self.model, len(FEATURES), seed)
        return train(self.model, params, data, steps or config["training"]["pretrain_steps"], config, seed)

    def save(self, name: str, result: dict) -> None:
        (self.out / name).write_text(json.dumps(result, indent=1) + "\n")
        print(name, json.dumps(result)[:1500], flush=True)

    def loss_weights(self) -> None:
        """Try a few weights for the rare task, keep the best on validation logs."""
        train_set, val = self.read("train", CITIES), self.read("val", CITIES)
        scale = Scaler.fit(train_set)
        tried = []
        for pos_weight in (1.0, 5.0, 20.0):
            for task_weight in (1.0, 3.0):
                config = copy.deepcopy(self.config)
                config["loss_weights"] |= {"brake_pos_weight": pos_weight, "hard_brake": task_weight}
                params, _ = self.pretrain(scale(train_set), 100, config)
                found = score(val, predict(self.model, params, scale(val)))
                tried.append({"brake_pos_weight": pos_weight, "hard_brake": task_weight, **found})
        # Mean of the two classification scores, so one task cannot win alone.
        best = max(tried, key=lambda r: r["brake_pr_auc"] + r["event_macro_f1"])
        for name in ("brake_pos_weight", "hard_brake"):
            self.config["loss_weights"][name] = best[name]
        self.save("loss_weights.json", {"validation": tried, "chosen": self.config["loss_weights"]})

    def both_cities(self) -> None:
        train_set, val, test = (self.read(s, CITIES) for s in ("train", "val", "test"))
        scale = Scaler.fit(train_set)
        runs, info, before, after, scaling, prevalence = [], [], [], [], [], []
        rng = np.random.default_rng(0)
        for seed in self.seeds:
            params, i = self.pretrain(scale(train_set), seed)
            preds = predict(self.model, params, scale(test))
            runs.append(preds)
            info.append(i)
            temperature, offset = fit_scaling(predict(self.model, params, scale(val))["hard_brake"], val.hard_brake)
            scaling.append([temperature, offset])
            before.append(calibration(test.hard_brake, sigmoid(preds["hard_brake"])))
            after.append(calibration(test.hard_brake, sigmoid(preds["hard_brake"] / temperature + offset)))
            prevalence.append(by_prevalence(test.hard_brake, preds["hard_brake"], rng))
        trees = boosted_trees(train_set, test)
        self.save(
            "both_cities.json",
            {
                "windows": {"train": len(train_set), "val": len(val), "test": len(test)},
                "test_logs": len(np.unique(test.log_id)),
                "hard_brake_rate": float(test.hard_brake.mean()),
                "transformer": report(test, runs),
                "boosted_trees": report(test, [trees]),
                "carry_on": report(test, [carry_on(test)]),
                "training": info,
                "brake_calibration": {
                    "before": {k: float(np.mean([c[k] for c in before])) for k in before[0]},
                    "after": {k: float(np.mean([c[k] for c in after])) for k in after[0]},
                    "temperature_and_offset": scaling,
                },
                "brake_by_prevalence": {
                    rate: {k: float(np.mean([p[rate][k] for p in prevalence])) for k in prevalence[0][rate]}
                    for rate in prevalence[0]
                },
            },
        )

    def city_shift(self) -> None:
        steps = self.config["training"]["finetune_steps"]
        result = {}
        for source, target in (CITIES, CITIES[::-1]):
            home, away = self.read("train", [source]), self.read("train", [target])
            home_test, away_test = self.read("test", [source]), self.read("test", [target])
            scale = Scaler.fit(home)  # the target city must fit into the model it gets
            names = ["zero_shot", *MODES, "scratch_same_steps", "scratch_long"]
            runs: dict[str, list] = {n: [] for n in ("home", *names)}
            info: dict[str, list] = {n: [] for n in names[1:]}
            for seed in self.seeds:
                base, _ = self.pretrain(scale(home), seed)
                runs["home"].append(predict(self.model, base, scale(home_test)))
                runs["zero_shot"].append(predict(self.model, base, scale(away_test)))
                for mode in MODES:
                    params, i = train(self.model, base, scale(away), steps, self.config, seed, mode)
                    runs[mode].append(predict(self.model, params, scale(away_test)))
                    info[mode].append(i)
                own = Scaler.fit(away)
                for name, budget in (("scratch_same_steps", steps), ("scratch_long", None)):
                    params, i = self.pretrain(own(away), seed, steps=budget)
                    runs[name].append(predict(self.model, params, own(away_test)))
                    info[name].append(i)
            trees = boosted_trees(home, away_test), boosted_trees(away, away_test)
            result[f"{source}_to_{target}"] = {
                "train_windows": {source: len(home), target: len(away)},
                "test_windows": {source: len(home_test), target: len(away_test)},
                "test_logs": {source: len(np.unique(home_test.log_id)), target: len(np.unique(away_test.log_id))},
                f"on_{source}": report(home_test, runs["home"]),
                f"on_{target}": {n: report(away_test, runs[n]) for n in names}
                | {
                    f"trees_from_{source}": report(away_test, [trees[0]]),
                    f"trees_from_{target}": report(away_test, [trees[1]]),
                    "carry_on": report(away_test, [carry_on(away_test)]),
                },
                "training": info,
            }
        self.save("city_shift.json", result)


def by_prevalence(y: np.ndarray, scores: np.ndarray, rng: np.random.Generator, draws: int = 20) -> dict:
    """Thin out the positives to see how the same model looks when they are rarer."""
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = {}
    for rate in (0.0025, 0.005, 0.01, 0.02, 0.04):
        want = int(round(rate / (1 - rate) * len(negative)))
        if not 5 <= want <= len(positive):
            continue
        found = []
        for _ in range(draws):
            index = np.concatenate([negative, rng.choice(positive, want, replace=False)])
            found.append((average_precision_score(y[index], scores[index]), roc_auc_score(y[index], scores[index])))
        pr, roc = np.mean(found, axis=0)
        out[str(rate)] = {"pr_auc": float(pr), "roc_auc": float(roc)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", default="data/windows.parquet")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="a few steps only, to test the code")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    if args.quick:
        config["training"] |= {"pretrain_steps": 30, "finetune_steps": 10}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = Lab(args.windows, config, args.seeds, out)
    lab.loss_weights()
    lab.both_cities()
    lab.city_shift()


if __name__ == "__main__":
    main()
