"""AlphaBind (antibody-antigen affinity) finetuning on Tamarind. Port of the built-in alphabind-finetune (tamarind-utils @
902329d6f: tool_scripts/run-alphabind-finetune.sh, run_scripts/run_alphabind.py, get_inputs.py `alphabind_finetune`),
reporting through tm_track.

The pipeline is the built-in's: validate the CSV, embed every unique sequence with ESM-2 3B (`alphabind.features.build_features`),
then finetune the pretrained AlphaBind transformer on the embeddings (`alphabind.models.train_model`, Lightning), both as
subprocesses. This file adds the reporting: live curves from the trainer's own metrics.csv, the datasets, and ONE checkpoint at
the end holding model.pt (the trainer writes it only after the last epoch) plus a sidecar. The predictor is in predictor.py.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import tamarind as tm

import alphabind_port as ap
import tm_track

ESM_MODEL = "biohub/esm2_t36_3B_UR50D@476b639933c8baad5ad09a60ac1a87f987b656fc"  # facebook/esm2_t36_3B_UR50D, MIT

# CSV header (Lightning CSVLogger written by alphabind.models.train_model) -> reported metric name. Rows are one per
# logged step; `loss` is the per-step training loss (logged every 50 steps), the others come once per epoch.
METRIC_COLUMNS = {
    "loss": "train/loss",
    "val_loss": "val/loss",
    "spearman_rho": "val/spearman_rho",
    "spearman_pval": "val/spearman_pval",
    "epoch": "epoch",
}


def _input_file(name: str) -> Path | None:
    """A file input: the environment variable of that name holds its path, or its name under /app/inputs."""
    raw = os.environ.get(name, "").strip()
    for candidate in (raw, f"/app/inputs/{raw}" if raw else "", f"/app/inputs/{name}"):
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    folder = Path(f"/app/inputs/{name}")
    if folder.is_dir():
        files = sorted(p for p in folder.iterdir() if p.is_file())
        if files:
            return files[0]
    return None


def _run(argv: list[str], cwd: Path) -> None:
    print("+ " + " ".join(argv), flush=True)
    proc = subprocess.run(argv, cwd=str(cwd), env=ap.module_env(), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(argv[:3])} failed with exit code {proc.returncode}")


@tm.training_run(
    gpu="L40S",
    memory="32Gi",
    cpu=4,
    timeout_hours=24,  # the platform maximum, as the built-in; rows x epochs is capped at 10M so a default run fits
    hyperparameters={
        # Same names, defaults and bounds as the built-in form (tamarind-website src/job_settings.js, "alphabind-finetune").
        "epochs": tm.Int(50, 1, 200, description="Training epochs. The model kept is the epoch with the lowest loss on a 10% validation split. "
                         "rows x epochs must not exceed 10,000,000 (it must fit the 24 h limit)."),
        "learningRate": tm.Float(1e-5, 1e-7, 1e-3, description="Optimizer learning rate (Adam)."),
    },
    objective=("val/loss", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "val/spearman_rho"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "scatter", "metric": "val/loss", "x": "learningRate"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    epochs = int(float(hp["epochs"]))
    learning_rate = float(hp["learningRate"])

    csv_file = _input_file("csvFile")
    if csv_file is None:
        raise ap.InputError("no training CSV: set the csvFile input")
    df = ap.validate_pairs(
        ap.read_pairs_csv(csv_file),
        os.environ.get("sequenceColumn"), os.environ.get("targetColumn"), os.environ.get("KdColumn"), need_kd=True,
    )
    ap.check_finetune_size(df, epochs)

    work = ap.scratch_root() / "alphabind_work"
    shutil.rmtree(work, ignore_errors=True)
    (work / "embeddings").mkdir(parents=True)
    input_csv, featurized, log_dir = work / "input.csv", work / "featurized.csv", work / "logs"
    df.to_csv(input_csv, index=False)

    # 1. ESM-2 embeddings of every unique sequence (one fp16 file each, in work/embeddings).
    _run(ap.module_argv("alphabind.features.build_features", "--input_filepath", str(input_csv),
                        "--output_filepath", str(featurized), "--embedding_dir_path", str(work / "embeddings"),
                        "--batch_size", "16"), work)
    # Upstream drops any sequence it will not embed and leaves that row's path empty; the trainer would fail on a NaN path.
    featurized_df = pd.read_csv(featurized)
    unembedded = featurized_df[["embedding_location_a", "embedding_location_alpha"]].isna().any(axis=1)
    if unembedded.any():
        raise RuntimeError(f"{int(unembedded.sum())} row(s) were not embedded")

    # 2. Finetune the pretrained AlphaBind on them, following the trainer's metrics.csv while it runs.
    # The weights this run actually trains, as upstream releases them; ESM-2 3B above only embeds (frozen, in `esmModel`).
    tm.base_model("alphabind_pretrained_checkpoint.pt")
    model_file = work / "model.pt"
    clock = tm_track.StepClock()
    tailer = tm_track.CsvTailer(ap.metrics_csv_path(log_dir), METRIC_COLUMNS, step_column="step", clock=clock, poll_seconds=5.0).start()
    try:
        _run([sys.executable, str(ap.ROOT / "alphabind_launch.py"),
              "--dataset_csv_path", str(featurized), "--tx_model_path", str(ap.pretrained_checkpoint()),
              "--max_epochs", str(epochs), "--learning_rate", str(learning_rate), "--seed", "0",
              "--output_model_path", str(model_file), "--log_dir", str(log_dir)], work)
    finally:
        tailer.stop()
    if not model_file.is_file() or model_file.stat().st_size == 0:
        raise RuntimeError(f"the finetuned model was not written ({model_file})")

    metrics_csv = ap.metrics_csv_path(log_dir)
    best = ap.best_epoch(metrics_csv)
    if best is None:
        raise RuntimeError("the trainer wrote no validation metrics (metrics.csv has no val_loss): nothing to register")
    run_dir = tm.run_dir()
    shutil.copyfile(metrics_csv, run_dir / "training_metrics.csv")
    n_train, n_val = ap.row_counts(len(df))
    ap.write_metrics_json(run_dir / "metrics.json", best, len(df), epochs)

    # The rows trained and validated on: YMDataModule's random_split with generator seed 42, reproduced.
    train_idx, val_idx = ap.split_indices(len(df))
    key = ["sequence_a", "sequence_alpha"]
    tm_track.log_dataset_safe(df.iloc[train_idx], "train", name="AlphaBind 90% split", key=key)
    tm_track.log_dataset_safe(df.iloc[val_idx], "validation", name="AlphaBind 10% split (seed 42)", key=key)

    best_step = best["step"]
    metrics = tm_track.numeric({"val/loss": best["val_loss"], "val/spearman_rho": best.get("spearman_rho"),
                                "val/spearman_pval": best.get("spearman_pval")})
    sidecar = {
        "tool": "alphabind-finetune",
        "model": "model.pt",
        "esmModel": ESM_MODEL,
        "esmDtype": "float32",
        "epochs": epochs,
        "learningRate": learning_rate,
        "bestEpoch": best["epoch"],
        "trainRows": n_train,
        "valRows": n_val,
        "maxSequenceLength": ap.MAX_SEQ_LEN,
        "maxPairLength": ap.MAX_PAIR_LEN,
        "hyperparameters": hp,
    }
    # model.pt exists only now, so the one checkpoint is written at the end and holds the whole model.
    tm_track.save_checkpoint(best_step, metrics, lambda path: shutil.copyfile(model_file, path / "model.pt"), sidecar=sidecar)
    tm_track.log_final(metrics, best_step=best_step)
    shutil.rmtree(work, ignore_errors=True)  # the per-sequence embeddings are scratch
    print(f"done: best epoch {best['epoch']} of {epochs}, val/loss {best['val_loss']:.4f}", flush=True)


if __name__ == "__main__":
    main()
