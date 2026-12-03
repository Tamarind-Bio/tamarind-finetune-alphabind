"""CPU smoke through the REAL training and serving code of this tool, with exactly one thing stood in:
the ESM-2 3B embedder (11 GB) is replaced by a randomly initialised ESM model with the same hidden size (2560), one layer and
a tiny feed-forward block, written to a temp directory in the test. Everything else is the real path: the vendored AlphaBind
package, the pretrained AlphaBind checkpoint (65 MB, needs ALPHABIND_PRETRAINED or a local copy; the test is skipped without
it), build_features, the Lightning trainer on CPU, the metrics follower, the checkpoint, the predictor and the checker.
"""

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PRETRAINED = os.environ.get("ALPHABIND_PRETRAINED", "")

needs_checkpoint = pytest.mark.skipif(
    not PRETRAINED or not Path(PRETRAINED).is_file(),
    reason="set ALPHABIND_PRETRAINED to the pretrained AlphaBind checkpoint (see the Dockerfile for its source)",
)

ESM_TOKENS = ["<cls>", "<pad>", "<eos>", "<unk>", *"LAGVSERTIDPKQNFYMHWCBUZO", ".", "-", "<null_1>", "<mask>"]


def _tiny_esm(directory: Path) -> Path:
    """An ESM-2-shaped model with hidden size 2560 and random weights, plus the real ESM-2 vocabulary, built in code."""
    from transformers import EsmConfig, EsmModel, EsmTokenizer

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "vocab.txt").write_text("\n".join(ESM_TOKENS) + "\n")
    config = EsmConfig(vocab_size=len(ESM_TOKENS), hidden_size=2560, num_hidden_layers=1, num_attention_heads=8,
                       intermediate_size=64, pad_token_id=1, mask_token_id=32, max_position_embeddings=1026)
    EsmModel(config, add_pooling_layer=False).save_pretrained(directory)
    EsmTokenizer(str(directory / "vocab.txt")).save_pretrained(directory)
    return directory


def _pairs_csv(path: Path, n: int = 24) -> Path:
    rng = random.Random(7)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["binder", "antigen", "log10_kd_nM", "name"])
        for i in range(n):
            binder = "".join(rng.choice(aa) for _ in range(rng.randint(12, 24)))
            antigen = "".join(rng.choice(aa) for _ in range(rng.randint(8, 16)))
            writer.writerow([binder, antigen, round(rng.uniform(-1, 4), 3), f"pair{i}"])
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("TAMARIND_METRICS_FILE", "")
    monkeypatch.setenv("ALPHABIND_ESM_MODEL_PATH", str(_tiny_esm(tmp_path / "esm")))
    monkeypatch.setenv("ALPHABIND_SCRATCH_DIR", str(tmp_path / "scratch"))
    # Two CPU-only stand-ins, applied to the subprocesses through a sitecustomize on their PYTHONPATH (no product code is touched):
    #  1. Apple-Silicon dev machines: Lightning would pick the MPS device, whose fp16 matmul asserts. MPS is turned off.
    #  2. On the CPU, Lightning's "16-mixed" is bfloat16, and upstream's validation hook hands those tensors to scipy's spearmanr,
    #     which cannot read bfloat16. On the GPU the trainer runs in fp16, which it reads. The test converts the tensors to float32.
    nomps = tmp_path / "nomps"
    nomps.mkdir()
    (nomps / "sitecustomize.py").write_text(
        "import torch\n\n\ndef _off():\n    return False\n\n\n_off.__wrapped__ = _off  # torch._dynamo reads it\n"
        "torch.backends.mps.is_available = _off\n\n"
        "import scipy.stats as _st\n\n_spearmanr = _st.spearmanr\n\n\n"
        "def _f32(x):\n    return x.float().numpy() if hasattr(x, 'float') else x\n\n\n"
        "_st.spearmanr = lambda a, b=None, *args, **kw: _spearmanr(_f32(a), _f32(b), *args, **kw)\n"
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in (str(nomps), os.environ.get("PYTHONPATH", "")) if p))
    (tmp_path / "scratch").mkdir()
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    return tmp_path / "run"


@needs_checkpoint
def test_train_report_and_serve(env, monkeypatch, tmp_path):
    train_csv = _pairs_csv(tmp_path / "pairs.csv")
    for key, value in {"epochs": "2", "csvFile": str(train_csv), "sequenceColumn": "binder", "targetColumn": "antigen",
                       "KdColumn": "log10_kd_nM"}.items():
        monkeypatch.setenv(key, value)
    import train

    train.main()

    metrics = [json.loads(line) for line in (env / "metrics.jsonl").read_text().splitlines() if line.strip()]
    val_steps = [m["step"] for m in metrics if "val/loss" in m and "final/best_step" not in m]
    assert len(val_steps) >= 2 and val_steps == sorted(val_steps), "one validation point per epoch on an increasing step axis"
    assert any("val/spearman_rho" in m for m in metrics)
    roles = {json.loads(line)["role"]: json.loads(line)["rows"] for line in (env / "datasets.jsonl").read_text().splitlines()}
    assert roles == {"train": 21, "validation": 3}  # 24 rows, int(24 * 0.9) = 21 train
    reported = json.loads((env / "metrics.json").read_text())
    assert (reported["train_rows"], reported["val_rows"]) == (21, 3)  # the split, not the 24 rows in the file

    records = [json.loads(line) for line in (env / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    assert len(records) == 1
    weights = Path(records[0]["path"])
    assert (weights / "model.pt").is_file()
    assert json.loads((weights / "tamarind_sidecar.json").read_text())["valRows"] == 3

    # serve it: the customer's own columns come back after kd_pred, in order
    preds = tmp_path / "preds.csv"
    done = subprocess.run(
        [sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:AlphaBindModel", "--weights", str(weights),
         "--input", f"csvFile={train_csv}", "--input", "sequenceColumn=binder", "--input", "targetColumn=antigen", "--out", str(preds)],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    rows = list(csv.DictReader(preds.open()))
    assert len(rows) == 24 and list(rows[0])[:5] == ["kd_pred", "binder", "antigen", "log10_kd_nM", "name"]
    assert all(r["kd_pred"] != "" for r in rows) and rows[3]["name"] == "pair3"

    check = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(env), "--objective", "val/loss:min", "--require-file", "tamarind_sidecar.json",
         "--require-file", "model.pt", "--source", "train.py", "predictor.py", "--predictions", str(preds), "--columns", "kd_pred"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.parametrize("n_rows, train_rows, val_rows", [(20, 18, 2), (24, 21, 3), (99, 89, 10), (100, 90, 10)])
def test_metrics_json_reports_the_split_it_trained_on(tmp_path, n_rows, train_rows, val_rows):
    import alphabind_port as ap

    ap.write_metrics_json(tmp_path / "metrics.json", {"epoch": 3, "val_loss": 0.5, "spearman_rho": 0.1}, n_rows, 7)
    reported = json.loads((tmp_path / "metrics.json").read_text())
    assert (reported["train_rows"], reported["val_rows"]) == (train_rows, val_rows)
    assert reported["train_rows"] + reported["val_rows"] == n_rows
    assert (reported["epoch"], reported["epochs"]) == (3, 7)


def test_validation_refuses_what_the_built_in_refuses():
    import pandas as pd

    import alphabind_port as ap

    ok = pd.DataFrame({"b": [f"ACDEFGHIK{'A' * i}" for i in range(20)], "t": ["LMNPQRSTV"] * 20, "k": [str(i / 10) for i in range(20)]})
    assert len(ap.validate_pairs(ok.copy(), "b", "t", "k", need_kd=True)) == 20
    cases = [
        (ok.assign(k="1e-9"), "molar"),
        (ok.assign(b="AC1DEFGHIK"), "other than amino-acid"),
        (ok.assign(b="ACD"), "shorter than"),
        (ok.assign(b="A" * 500), "longer than"),
        (ok.assign(b="A" * 400, t="C" * 250), "combined"),
        (ok.iloc[[0, 0, *range(2, 20)]], "repeat"),
        (ok.head(5), "at least 20 rows"),
        (ok.assign(k="inf"), "missing or not numbers"),
        # columns the feature step adds to the training table: a customer column of the same name breaks its join after the embeddings
        (ok.assign(embedding_location_a="x"), "column named 'embedding_location_a'"),
        (ok.assign(embedding_location_alpha="x"), "column named 'embedding_location_alpha'"),
    ]
    for frame, message in cases:
        with pytest.raises(ap.InputError, match=message):
            ap.validate_pairs(frame.copy(), "b", "t", "k", need_kd=True)
    # only training joins them: scoring keeps the customer's column, and a column the customer MAPS to a sequence is renamed first
    assert len(ap.validate_pairs(ok.assign(embedding_location_a="x"), "b", "t", None, need_kd=False)) == 20
    assert len(ap.validate_pairs(ok.rename(columns={"b": "embedding_location_a"}), "embedding_location_a", "t", "k", need_kd=True)) == 20
    with pytest.raises(ap.InputError, match="row-epochs"):
        ap.check_finetune_size(ok.rename(columns={"b": "sequence_a", "t": "sequence_alpha"}), epochs=10**9)


def test_reserved_embedding_columns_are_the_ones_the_feature_step_adds(tmp_path, monkeypatch):
    import pandas as pd

    import alphabind_port as ap
    from alphabind.features import featurize_using_esm_2 as feat

    # the real join of build_features, with the embedding itself stood in for: every sequence maps to {"embedding_location": path}
    monkeypatch.setattr(feat, "featurize_using_esm2nv", lambda sequences, **kw: {s: {"embedding_location": f"{s}.npy"} for s in sequences})
    pairs = pd.DataFrame({"sequence_a": ["ACDEF", "GHIKL"], "sequence_alpha": ["MNPQR", "STVWY"], "Kd": [1.0, 2.0]})
    added = set(feat.featurize_ppis_using_esm(pairs.copy(), embedding_dir_path=tmp_path)) - set(pairs)
    assert added == set(ap.EMBEDDING_COLUMNS)
    for column in ap.EMBEDDING_COLUMNS:  # and a table that has one already is what fails, which validate_pairs now refuses first
        with pytest.raises(ValueError, match="columns overlap"):
            feat.featurize_ppis_using_esm(pairs.assign(**{column: "x"}), embedding_dir_path=tmp_path)
