"""Run one CPU epoch on the bundled head example, outside the user's data directory."""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    fixture = root / "tests/fixtures/fruitfly_aging/tiny_head.h5ad"
    cli = [sys.executable, "-I", "-X", "utf8", "-m", "timeflies.timeflies_cli"]
    work = Path(tempfile.mkdtemp(prefix="timeflies-example-"))
    print(f"Installation check. Files will stay in {work}", flush=True)
    data = work / "data/fruitfly_aging/head"
    data.mkdir(parents=True)
    shutil.copyfile(fixture, data / "drosophila_head_aging_original.h5ad")
    shutil.copytree(root / "configs", work / "configs")
    settings = work / "configs/default.yaml"
    config = yaml.safe_load(settings.read_text(encoding="utf-8"))
    config["hardware"]["processor"] = "CPU"
    config["model"]["training"]["epochs"] = 1
    config["visualizations"]["enabled"] = False
    settings.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="-1")
    for command in ("setup", "train"):
        subprocess.run([*cli, command], cwd=work, env=env, check=True)

    predictions = (
        work
        / "outputs"
        / (
            "fruitfly_aging/experiments/uncorrected/classification/all_runs/"
            "head_cnn_age_all/experiment_1/evaluation/predictions.csv"
        )
    )
    metrics = json.loads(
        predictions.with_name("metrics.json").read_text(encoding="utf-8")
    )
    with predictions.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ages = (5, 30, 50, 70)
    if len(rows) != 8 or {float(row["actual_age"]) for row in rows} != set(ages):
        raise ValueError("Expected all four age labels across eight evaluation rows")
    for row in rows:
        probs = {age: float(row[f"prob_age_{age}"]) for age in ages}
        predicted = float(row["predicted_age"])
        if not all(0 <= p <= 1 for p in probs.values()) or not math.isclose(
            sum(probs.values()), 1, abs_tol=1e-5
        ):
            raise ValueError("Invalid class probabilities")
        if predicted not in probs or probs[predicted] != max(probs.values()):
            raise ValueError("Predicted age does not match the class probabilities")
    correct = sum(
        float(row["actual_age"]) == float(row["predicted_age"]) for row in rows
    )
    if not math.isclose(metrics["accuracy"], correct / len(rows)):
        raise ValueError("Saved accuracy does not match the predictions")
    print(
        f"Checked {len(rows)} predictions. Fixture accuracy has no scientific meaning."
    )
    print(predictions)


if __name__ == "__main__":
    main()
