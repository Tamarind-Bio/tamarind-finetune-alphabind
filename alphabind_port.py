"""Shared pieces of the AlphaBind finetuning tool: input validation, size limits, run helpers.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:
  - get_inputs.py:345-374 (the constants) and 17174-17335 (`_alphabind_input_csv`, `_alphabind_check_finetune_size`)
  - run_scripts/run_alphabind.py:1-171 (the feature and train commands, the best-epoch rule, metrics.json)
Every check guards a failure the upstream code reports badly or not at all: a missing column is a bare KeyError, an
over-long sequence is dropped without a word, a pair longer than the model's frame is an IndexError mid-batch.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

MAX_SEQ_LEN = 449
MIN_SEQ_LEN = 5
MAX_PAIR_LEN = 600
MIN_TRAIN_ROWS = 20
MAX_ABS_KD = 65504.0            # YMDataset casts each Kd to float16
MIN_ABS_KD = 2.0 ** -14         # smaller nonzero values are molar Kd, which float16 loses
EMBED_BYTES_PER_RESIDUE = 2560 * 2
# The built-in capped the embeddings at 40 GB of its 80 GiB pod volume. A custom tool's /home/ubuntu volume is at most
# 50 GiB (homeDiskGi), so the same half-the-volume rule gives 25 GB.
MAX_EMBEDDING_BYTES = 25e9
MAX_ROW_EPOCHS = 10_000_000     # ~11 h on an A10G, half of the 24 h limit; the cap that makes a default run fit
SCORE_COLUMN = "kd_pred"
# What the feature step adds to the training table: featurize_ppis_using_esm joins the embedding file path of each sequence on as
# "<column>_a" and "<column>_alpha" (the column being "embedding_location"). A table that already has one of these makes pandas raise
# "columns overlap but no suffix specified", after the embedding phase that takes most of the run's setup time. Training only: scoring
# hands the model the two sequence lists and never joins the customer's columns.
EMBEDDING_COLUMNS = ("embedding_location_a", "embedding_location_alpha")
VALIDATION_SEED = 42            # YMDataModule's split seed
TRAIN_FRACTION = 0.9            # YMDataModule.setup split_size


class InputError(ValueError):
    """The submission is wrong in a way the customer can fix (the built-in raised TamarindInputError)."""


def scratch_root() -> Path:
    """Where the embeddings (tens of GB) go: the pod's /home/ubuntu volume (sized by homeDiskGi) when there is one."""
    for candidate in (os.environ.get("ALPHABIND_SCRATCH_DIR"), "/home/ubuntu"):
        if candidate and os.path.isdir(candidate) and os.access(candidate, os.W_OK):
            return Path(candidate)
    return Path(tempfile.gettempdir())


def pretrained_checkpoint() -> Path:
    return Path(os.environ.get("ALPHABIND_PRETRAINED", "/opt/alphabind/alphabind_pretrained_checkpoint.pt"))


# ------------------------------------------------------------------------------------------------ input validation

def read_pairs_csv(path: str | Path) -> pd.DataFrame:
    """Every cell stays the customer's own text (no "NA" -> NaN, no "001" -> 1); only an empty cell is missing."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""]).dropna(how="all")


def validate_pairs(
    df: pd.DataFrame, sequence_column: str | None, target_column: str | None, kd_column: str | None, need_kd: bool
) -> pd.DataFrame:
    """Validate the CSV and rename the mapped columns to the upstream contract (sequence_a, sequence_alpha, Kd).

    Training (`need_kd`) also upper-cases the sequences and converts Kd to numbers; inference keeps the customer's text
    (the caller normalises the copy it hands to the model), so the sequences come back exactly as submitted.
    """
    wanted = {"sequence_a": (sequence_column, "antibody sequence"), "sequence_alpha": (target_column, "target sequence")}
    if need_kd:
        wanted["Kd"] = (kd_column, "Kd")
    mapping: dict[str, str] = {}
    for canonical, (col, label) in wanted.items():
        if col is None or str(col).strip() in ("", "None", "null") or col not in df.columns:
            raise InputError(f"The {label} column {col!r} was not found in your CSV. Available columns: {list(df.columns)[:20]}")
        mapping[col] = canonical
    if len(mapping) != len(wanted):
        raise InputError("Each mapped column must be a different column of your CSV.")
    if SCORE_COLUMN in df.columns:
        raise InputError(f"Your CSV has a column named {SCORE_COLUMN!r}, which AlphaBind writes its prediction into. Rename or remove it.")
    clashes = [c for c in wanted if c in df.columns and c not in mapping]
    if clashes:
        raise InputError(f"Your CSV has a column named {clashes[0]!r} that is not the one you mapped. Rename or remove it, or map it.")
    reserved = [c for c in EMBEDDING_COLUMNS if need_kd and c in df.columns and c not in mapping]
    if reserved:
        raise InputError(
            f"Your CSV has a column named {reserved[0]!r}, which AlphaBind's feature step adds to the table to hold the path of each "
            "sequence's embedding, so training would fail after the embeddings were computed. Rename or remove it."
        )
    if df.empty:
        raise InputError("The uploaded CSV has no rows.")
    df = df.rename(columns=mapping).reset_index(drop=True)

    normalized: dict[str, pd.Series] = {}
    for col in ("sequence_a", "sequence_alpha"):
        label = wanted[col][1]
        blank = df[col].isna() | (df[col].astype(str).str.strip() == "")
        if blank.any():
            raise InputError(f"{int(blank.sum())} row(s) have no {label}, first at CSV line {int(blank.idxmax()) + 2}.")
        seqs = df[col].astype(str).str.strip().str.upper()
        if need_kd:
            df[col] = seqs  # upstream reads this CSV itself, and ESM's vocabulary is upper-case
        bad = ~seqs.str.fullmatch(r"[A-Z]+")
        if bad.any():
            raise InputError(f"{int(bad.sum())} {label}(s) contain characters other than amino-acid letters, first at CSV line {int(bad.idxmax()) + 2}.")
        too_short = seqs.str.len() < MIN_SEQ_LEN
        if too_short.any():
            raise InputError(
                f"{int(too_short.sum())} {label}(s) are shorter than {MIN_SEQ_LEN} residues, first at CSV line "
                f"{int(too_short.idxmax()) + 2}. AlphaBind scores antibody and antigen domains."
            )
        too_long = seqs.str.len() > MAX_SEQ_LEN
        if too_long.any():
            raise InputError(
                f"{int(too_long.sum())} {label}(s) are longer than {MAX_SEQ_LEN} residues, first at CSV line "
                f"{int(too_long.idxmax()) + 2}. AlphaBind cannot embed them; trim to the variable domain or binding region."
            )
        normalized[col] = seqs
    pair = normalized["sequence_a"].str.len() + normalized["sequence_alpha"].str.len()
    over = pair > MAX_PAIR_LEN
    if over.any():
        raise InputError(
            f"{int(over.sum())} row(s) have an antibody plus target longer than {MAX_PAIR_LEN} residues combined, "
            f"first at CSV line {int(over.idxmax()) + 2}. AlphaBind scores pairs up to that combined length."
        )
    if not need_kd:
        return df

    kd = pd.to_numeric(df["Kd"], errors="coerce")
    bad = kd.isna() | kd.abs().eq(float("inf"))
    if bad.any():
        raise InputError(f"{int(bad.sum())} Kd value(s) are missing or not numbers, first at CSV line {int(bad.idxmax()) + 2}.")
    huge = kd.abs() > MAX_ABS_KD
    if huge.any():
        raise InputError(
            f"{int(huge.sum())} Kd value(s) exceed {MAX_ABS_KD:g} in magnitude, first at CSV line {int(huge.idxmax()) + 2}. "
            "AlphaBind trains on log10 Kd (nM); give log10 values."
        )
    tiny = kd.ne(0) & (kd.abs() < MIN_ABS_KD)
    if tiny.any():
        raise InputError(
            f"{int(tiny.sum())} Kd value(s) are nonzero but smaller than {MIN_ABS_KD:.2g} in magnitude, first at CSV line "
            f"{int(tiny.idxmax()) + 2}. These look like molar Kd (e.g. 1e-9 for 1 nM), which AlphaBind's float16 training "
            "targets lose entirely or nearly so (1e-9 becomes 0). Give log10 Kd in nM instead (1e-9 M -> 0, 1e-7 M -> 2)."
        )
    df["Kd"] = kd
    # Upstream's data contract is exactly one Kd per pair, and its row-wise random split would put copies of a pair
    # on both sides of the validation split.
    dup = df.duplicated(subset=["sequence_a", "sequence_alpha"], keep="first")
    if dup.any():
        raise InputError(
            f"{int(dup.sum())} row(s) repeat an antibody-target pair already in the CSV, first at CSV line "
            f"{int(dup.idxmax()) + 2}. AlphaBind needs exactly one Kd per pair; average replicate measurements into a single row."
        )
    if len(df) < MIN_TRAIN_ROWS:
        raise InputError(f"AlphaBind finetuning needs at least {MIN_TRAIN_ROWS} rows (10% are held out for validation); your CSV has {len(df)}.")
    return df


def check_finetune_size(df: pd.DataFrame, epochs: int) -> None:
    """Refuse a training set that would fill the volume or outlast the 24 h timeout, up front instead of hours in."""
    unique = pd.unique(pd.concat([df["sequence_a"], df["sequence_alpha"]], ignore_index=True))
    est_bytes = sum(len(s) + 2 for s in unique) * EMBED_BYTES_PER_RESIDUE
    if est_bytes > MAX_EMBEDDING_BYTES:
        raise InputError(
            f"This training set has {len(unique):,} unique antibody and target sequences, whose ESM-2 embeddings would take "
            f"~{est_bytes / 1e9:.0f} GB of disk; the limit is {MAX_EMBEDDING_BYTES / 1e9:.0f} GB (about "
            f"{int(MAX_EMBEDDING_BYTES // (122 * EMBED_BYTES_PER_RESIDUE)):,} unique 120-residue sequences). Split or "
            "subsample the data, or trim sequences to the variable domain."
        )
    if epochs < 1:
        raise InputError(f"Epochs must be at least 1, got {epochs}.")
    if len(df) * epochs > MAX_ROW_EPOCHS:
        raise InputError(
            f"{len(df):,} rows x {epochs} epochs is {len(df) * epochs:,} row-epochs, more than the {MAX_ROW_EPOCHS:,} that "
            f"fit in the 24-hour run limit with margin. Lower the epochs to at most {max(1, MAX_ROW_EPOCHS // len(df))} or use fewer rows."
        )


# ------------------------------------------------------------------------------------------------ run helpers

def row_counts(n: int) -> tuple[int, int]:
    """(train, validation) rows of the split upstream's YMDataModule.setup draws from n rows: int(n * 0.9) and the rest.

    The one place the split sizes come from: metrics.json, the sidecar and the datasets logged to the run all read it."""
    n_train = int(n * TRAIN_FRACTION)
    return n_train, n - n_train


def split_indices(n: int) -> tuple[list[int], list[int]]:
    """The train and validation row positions YMDataModule draws: random_split with generator seed 42."""
    import torch
    from torch.utils.data import random_split

    n_train, n_val = row_counts(n)
    train, valid = random_split(
        list(range(n)), [n_train, n_val], generator=torch.Generator().manual_seed(VALIDATION_SEED)
    )
    return list(train.indices), list(valid.indices)


def metrics_csv_path(log_dir: Path) -> Path:
    return log_dir / "lightning_logs" / "version_0" / "metrics.csv"


def best_epoch(metrics_csv: Path) -> dict | None:
    """The epoch the trainer kept: the lowest val_loss, as its ModelCheckpoint does. `step` is Lightning's global step."""
    if not metrics_csv.is_file():
        return None
    df = pd.read_csv(metrics_csv)
    val = df[df["val_loss"].notna()] if "val_loss" in df.columns else df.iloc[0:0]
    if val.empty:
        return None
    best = val.loc[val["val_loss"].idxmin()]
    out = {"epoch": int(best["epoch"]) + 1, "step": int(best["step"]), "val_loss": float(best["val_loss"])}
    if "spearman_rho" in best and pd.notna(best["spearman_rho"]):
        out["spearman_rho"] = float(best["spearman_rho"])
    if "spearman_pval" in best and pd.notna(best["spearman_pval"]):
        out["spearman_pval"] = float(best["spearman_pval"])
    return out


def module_env() -> dict[str, str]:
    """Environment for the feature and train subprocesses: this repo's `alphabind` package must be importable."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ROOT), env.get("PYTHONPATH", "")) if p)
    return env


def module_argv(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def write_metrics_json(path: Path, best: dict, n_rows: int, epochs: int) -> None:
    """The built-in's metrics.json. `n_rows` is the whole dataset: train_rows and val_rows are the two sides of its split."""
    keys = ("epoch", "val_loss", "spearman_rho")
    train_rows, val_rows = row_counts(n_rows)
    path.write_text(json.dumps({**{k: best[k] for k in keys if k in best}, "train_rows": train_rows, "val_rows": val_rows, "epochs": epochs}, indent=2))
