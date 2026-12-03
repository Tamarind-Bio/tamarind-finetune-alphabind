"""Serve a model trained by this tool. Port of the built-in alphabind-inference (tamarind-utils @ 902329d6f:
tool_scripts/run-alphabind-inference.sh, run_scripts/run_alphabind.py `inference`, get_inputs.py `_alphabind_input_csv`
with need_kd=False).

`model.pt` is the whole pickled `TxRegressorForESMEmbedding`; the ESM-2 3B embedder is baked in the image
(ALPHABIND_ESM_MODEL_PATH), not part of the model. Scoring is `alphabind.models.predict_model.predict_using_alphabind`
(batch size 16, fp32 ESM, autocast on the regressor), which is what the built-in's CLI runs.
Models trained by this tool only (the pretrained AlphaBind is not offered here, as in the built-in).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import tamarind as tm

import alphabind_port as ap


@tm.predictor(
    gpu="L40S",
    memory="32Gi",
    task="score",
    inputs=[
        {"name": "csvFile", "type": "file", "extension": ["csv"], "required": True, "displayName": "Pairs to score",
         "descr": "CSV with one row per binder-target pair. Other columns are kept and returned next to the prediction. "
                  "Each pair can be up to 600 residues combined; use a linker between heavy/light chains (e.g. (G4S)3)."},
        {"name": "sequenceColumn", "type": "text", "required": True, "displayName": "Binder sequence column",
         "descr": "Column holding one amino-acid chain per binder (use the same format as in training)."},
        {"name": "targetColumn", "type": "text", "required": True, "displayName": "Target sequence column",
         "descr": "Column holding the target (antigen) amino-acid sequences."},
    ],
    outputs={"kd_pred": "number"},  # a literal: the build reads decorators without importing
)
class AlphaBindModel:
    def load(self, artifact_dir):
        import torch

        from alphabind.models.model import TxRegressorForESMEmbedding

        model_file = Path(artifact_dir) / "model.pt"
        if not model_file.is_file():
            raise FileNotFoundError(f"{artifact_dir} holds no model.pt: this is not a model trained by alphabind-finetune")
        # The whole module is unpickled (code execution allowed), as the built-in does; the alphabind package must match.
        model = torch.load(model_file, map_location=torch.device("cpu"), weights_only=False)
        if not isinstance(model, TxRegressorForESMEmbedding):
            raise TypeError(f"model.pt must deserialize to TxRegressorForESMEmbedding, got {type(model)}")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = model
        self._inferer = None

    def predict(self, inputs):
        import pandas as pd

        from alphabind.features.featurize_using_esm_2 import load_esm_inferer
        from alphabind.models.predict_model import predict_using_alphabind

        # Non-file inputs arrive in inputs.json; fall back to the environment variable of the same name.
        def field(name: str) -> Any:
            value = inputs.get(name)
            return value if value not in (None, "") else os.environ.get(name)

        csv_path = field("csvFile")
        if csv_path and not Path(str(csv_path)).is_file() and Path("/app/inputs", str(csv_path)).is_file():
            csv_path = str(Path("/app/inputs", str(csv_path)))
        if not csv_path or not Path(str(csv_path)).is_file():
            raise ap.InputError("no CSV of pairs to score: set the csvFile input")
        seq_col, target_col = field("sequenceColumn"), field("targetColumn")
        rows = ap.read_pairs_csv(csv_path)
        original_columns = list(rows.columns)
        validated = ap.validate_pairs(rows, seq_col, target_col, None, need_kd=False)

        # Only the normalised copy (strip + upper-case) goes to the model, so the customer's text comes back unchanged.
        seqs_a = validated["sequence_a"].astype(str).str.strip().str.upper().tolist()
        seqs_alpha = validated["sequence_alpha"].astype(str).str.strip().str.upper().tolist()
        if self._inferer is None:
            self._inferer = load_esm_inferer()
        kd = predict_using_alphabind(
            sequence_a=seqs_a, sequence_alpha=seqs_alpha, alphabind_model=self.model,
            bionemo_inferer=self._inferer, input_device=self.device,
        )
        if len(kd) != len(seqs_a) or not all(math.isfinite(v) for v in kd):
            raise RuntimeError("AlphaBind did not return a finite prediction for every row")

        # The customer's own rows and column names, prediction first.
        out = []
        for value, (_, row) in zip(kd, rows.reset_index(drop=True).iterrows(), strict=True):
            record = {ap.SCORE_COLUMN: float(value)}
            for column in original_columns:
                cell = row[column]
                record[column] = "" if pd.isna(cell) else cell
            out.append(record)
        return out
