# Vendored from A-Alpha-Bio/alphabind @ 15d2582fb0d5c39fb0d479120cf109cbc0a6a554, alphabind/src/alphabind/features/featurize_using_esm_2.py
# MIT, Copyright (c) 2024 A-Alpha Bio, Inc. (full text: alphabind/LICENSE).  Changes: Tamarind patch: HuggingFace ESM-2 3B embedder (HFESMInferer) replaces BioNeMo esm2nv; fp16 embeddings on disk.
import hashlib
import json
import logging
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from torch import Tensor
from tqdm import tqdm


class HFESMInferer:
    """
    Tamarind patch: drop-in replacement for BioNeMo's ESM1nvInference, backed by HuggingFace
    `EsmModel` (facebook/esm2_t36_3B_UR50D, MIT). esm2nv_3B is a conversion of the same weights.

    Only `seq_to_hiddens` is reproduced. It returns (hidden_states, pad_masks) where pad_masks is
    True exactly on residue positions (BOS/EOS/padding are False), so `hidden_state[pad_mask]`
    yields len(sequence) rows, matching what the downstream 601x2561 framing in dataset.py and
    predict_model.py expects.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: str | None = None,
        dtype: str = "float32",
    ):
        import torch
        from transformers import AutoTokenizer, EsmModel

        self.device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        torch_dtype = getattr(torch, dtype)
        if self.device.type == "cpu" and torch_dtype == torch.float16:
            torch_dtype = torch.float32  # fp16 matmuls are slow/unsupported on CPU; bf16 is fine
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = (
            EsmModel.from_pretrained(
                model_name_or_path, torch_dtype=torch_dtype, add_pooling_layer=False
            )
            .to(self.device)
            .eval()
        )

    def seq_to_hiddens(self, sequences: Sequence[str]) -> tuple[Tensor, Tensor]:
        import torch

        sequences = list(sequences)
        encoded = self.tokenizer(
            sequences, return_tensors="pt", padding=True, add_special_tokens=True
        ).to(self.device)
        with torch.no_grad():
            hidden_states = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
            ).last_hidden_state

        attention_mask = encoded["attention_mask"].bool()
        lengths = attention_mask.sum(dim=1)
        pad_masks = attention_mask.clone()
        pad_masks[:, 0] = False  # <cls>
        pad_masks[torch.arange(len(sequences), device=self.device), lengths - 1] = (
            False  # <eos>
        )

        residue_counts = pad_masks.sum(dim=1).tolist()
        for sequence, count in zip(sequences, residue_counts, strict=True):
            if count != len(sequence):
                raise ValueError(
                    f"ESM tokenization produced {count} residue tokens for a sequence of "
                    f"length {len(sequence)}: {sequence[:50]}..."
                )

        return hidden_states, pad_masks


def load_esm_inferer(
    model_name_or_path: str | None = None,
    device: str | None = None,
) -> HFESMInferer:
    """
    Loads ESM-2 3B via HuggingFace transformers and returns an inferer exposing `seq_to_hiddens`.
    Convenience method to instantiate the inferer once instead of multiple times.

    Parameters:
        model_name_or_path: HF hub id or local directory. Defaults to $ALPHABIND_ESM_MODEL_PATH,
                            else facebook/esm2_t36_3B_UR50D.
        device: torch device string. Defaults to cuda:0 when available.
    """
    model_name_or_path = model_name_or_path or os.environ.get(
        "ALPHABIND_ESM_MODEL_PATH", "facebook/esm2_t36_3B_UR50D"
    )
    dtype = os.environ.get("ALPHABIND_ESM_DTYPE", "float32")
    logging.info(f"Loading ESM-2 from {model_name_or_path} ({dtype})")
    return HFESMInferer(model_name_or_path, device=device, dtype=dtype)


# Upstream call sites (build_features, predict_model, scoring_wrapper) import this name.
load_bionemo_inferer = load_esm_inferer


def get_embedding_using_inferer(
    sequences: Sequence[str], bionemo_inferer=None
) -> dict[str, Tensor]:
    """
    Given a batch of sequences and a bionemo inferer (as provided by load_bionemo_inferer), this function runs inference and returns embeddings

    Parameters:
        sequences: Protein sequences in amino acid notation to be passed through the model to generate embeddings
        bionemo_inferer: Bionemo model's inference object returned by bionemo.triton.utils.load_model_for_inference

    Returns:
        dict where the sequences passed above are the keys and their corresponding embeddings are the values
    """

    sequences = list(set(sequences))  # Deduplicate to avoid redundant inference calls

    if bionemo_inferer is None:
        bionemo_inferer = load_bionemo_inferer()

    sequence_to_embeddings = {}
    hidden_states, pad_masks = bionemo_inferer.seq_to_hiddens(sequences)

    for sequence, hidden_state, pad_mask in zip(
        *[sequences, hidden_states, pad_masks], strict=True
    ):
        truncated_hidden_state = hidden_state[pad_mask]
        sequence_to_embeddings[sequence] = truncated_hidden_state

    return sequence_to_embeddings


def featurize_using_esm2nv(
    sequences: Iterable[str],
    embedding_dir_path: os.PathLike,
    batch_size: int = 16,
    upper_limit_len: int = 450,
    bionemo_inferer=None,
) -> dict[str, os.PathLike]:
    """
    Given a batch of sequences, a folder path, and a bionemo inferer, get embeddings and store them as npy files in the folder

    Parameters:
        sequences: Protein sequences in amino acid notation to be passed through the model to generate embeddings
        embedding_dir_path: folder path to store the embedding npy files in
        batch_size: batch_size used during inferencing. This is defaulted to 16 for V100 but can be larger for larger GPUs
        upper_limit_len: Maximum sequence length allowed. Filter out sequences that have a length higher than this
        bionemo_inferer: Bionemo model's inference object returned by bionemo.triton.utils.load_model_for_inference

    Returns:
        dict where the sequences passed above are the keys and their corresponding embedding file paths are the values
    """

    sequences = list(sequences)
    seqs = [seq for seq in sequences if len(seq) < upper_limit_len]
    if len(seqs) != len(sequences):
        logging.warning(
            f"Dropped {len(sequences) - len(seqs)} of {len(sequences)} sequences with "
            f"length >= {upper_limit_len}; rows using them will have no embedding"
        )

    sequence_to_flocation = {}
    for i in tqdm(range(0, len(seqs), batch_size)):
        seq_batch = list(seqs[i : i + batch_size])
        seq_batch_embeddings = get_embedding_using_inferer(seq_batch, bionemo_inferer)

        for sequence, embedding in seq_batch_embeddings.items():
            fname = f"{hashlib.md5(sequence.encode('utf-8')).hexdigest()}.npy"
            flocation = os.path.join(embedding_dir_path, fname)
            # YMDataset reads these into a float16 frame, so fp16 on disk is lossless for
            # training and halves the 3B embedding footprint.
            np.save(flocation, embedding.cpu().numpy().astype(np.float16))

            sequence_to_flocation[sequence] = {}
            sequence_to_flocation[sequence]["embedding_location"] = flocation

    return sequence_to_flocation


def featurize_ppis_using_esm(
    ppi_df: pd.DataFrame,
    embedding_dir_path: os.PathLike,
    batch_size: int = 16,
    key_file_name: str | os.PathLike = "sequence_key.json",
    bionemo_inferer=None,
) -> pd.DataFrame:
    """
    Given a pandas dataframe of protein pairs (sequence_a and sequence_alpha), compute embeddings of all unique protein sequences
    and return a dataframe with paths to the computed embeddings

    Parameters:
        ppi_df: Pandas datafame with sequence_a and sequence_alpha
        embedding_dir_path: folder path to store the embedding npy files in
        batch_size: batch_size used during inferencing. This is defaulted to 16 for V100 but can be larger for larger GPUs
        key_file_name: filename to save sequence to embeddings mapping in
        bionemo_inferer: Bionemo model's inference object returned by bionemo.triton.utils.load_model_for_inference

    Returns:
        dict where the sequences passed above are the keys and their corresponding embedding file paths are the values
    """

    sequence_a_mapping = featurize_using_esm2nv(
        set(ppi_df.sequence_a),
        embedding_dir_path=embedding_dir_path,
        batch_size=batch_size,
        bionemo_inferer=bionemo_inferer,
    )

    sequence_alpha_mapping = featurize_using_esm2nv(
        set(ppi_df.sequence_alpha),
        embedding_dir_path=embedding_dir_path,
        batch_size=batch_size,
        bionemo_inferer=bionemo_inferer,
    )

    df_a = pd.DataFrame.from_dict(sequence_a_mapping, orient="index")
    df_a.columns = df_a.columns.map(lambda x: str(x) + "_a")
    df_alpha = pd.DataFrame.from_dict(sequence_alpha_mapping, orient="index")
    df_alpha.columns = df_alpha.columns.map(lambda x: str(x) + "_alpha")

    ppi_df = ppi_df.join(df_a, on="sequence_a", how="left")
    ppi_df = ppi_df.join(df_alpha, on="sequence_alpha", how="left")

    # Save a copy of sequence paths in the directory in case we need to refer to it later
    key_path = os.path.join(embedding_dir_path, key_file_name)
    with open(key_path, "w") as f:
        json.dump(sequence_a_mapping | sequence_alpha_mapping, f)

    logging.info(
        f"The dictionary for sequence to key mapping was stored at: {key_path}"
    )

    return ppi_df
