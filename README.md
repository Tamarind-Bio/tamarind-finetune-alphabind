# AlphaBind antibody-antigen affinity (finetune)

Finetune the pretrained [AlphaBind](https://github.com/A-Alpha-Bio/alphabind) transformer on your own binder-target pairs
on Tamarind, watch the loss curves live, compare runs in **Finetuning > Experiments**, and score new pairs with the trained
model. Open source; fork it to change the training. It is a port of Tamarind's built-in `alphabind-finetune` tool, so its
defaults and behaviour are the same.

## What it trains

Every unique sequence is embedded with ESM-2 3B; the pretrained AlphaBind transformer then learns to predict the affinity of
a pair from the two embeddings (binder, delimiter, target, in a 601-row frame). The model predicts **log10 Kd in nM** (lower
is a stronger binder), the scale AlphaBind was pretrained on: give your data on that scale and direction.

Inputs: `csvFile` and three column names. A header row, then one row per pair, for example:

```
binder,target,log10_kd_nM
EVQLVESGGGLVQPGGSLRLSCAAS...,MKTAYIAKQRQISFVK...,1.37
```

`sequenceColumn` = `binder`, `targetColumn` = `target`, `KdColumn` = `log10_kd_nM`. Rules (the same as the built-in tool, each
refused with a message before any GPU time is spent): 20 or more rows; only amino-acid letters; each sequence 5 to 449
residues and each pair at most 600 residues combined (use a linker such as (G4S)3 between heavy and light chains); one Kd
per pair (no repeated pair); Kd finite, at most 65,504 in magnitude, and not a molar value (a nonzero value under 6.1e-5 in
magnitude, like 1e-9, looks like molar Kd and is refused: give log10 nM, where 1e-9 M is 0). Training also refuses a CSV with
a column named `embedding_location_a` or `embedding_location_alpha` (unless you map it as the sequence or Kd column): the feature
step adds columns of those names, and the built-in failed on the clash only after the embeddings had been computed. Rename it.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int, 1 to 200 | 50 | Training epochs. The model kept is the epoch with the lowest validation loss |
| `learningRate` | float, 1e-7 to 1e-3 | 1e-5 | Adam learning rate |

**Time cap.** Every pair is padded to the same 601-row frame, so an epoch costs about the same per row whatever the lengths
(about 4 ms per row-epoch on an A10G). So that a run fits the 24 h limit, **rows x epochs must not exceed 10,000,000**
(about 11 h on an A10G, less on the L40S this tool uses); a default 50-epoch run fits up to 200,000 rows, and a bigger
request is refused up front with the largest epoch count that fits.

## What it reports

Live, as the trainer's own `metrics.csv` grows (x-axis: the trainer's global step, one validation point per epoch):
`train/loss` (per-step training loss, logged every 50 steps, so a run of fewer than 50 steps per epoch has none),
`val/loss`, `val/spearman_rho`, `val/spearman_pval`, `epoch`.

Objective: **`val/loss`, minimise.** The trainer writes the finetuned model (`model.pt`, the whole module) only after the
last epoch, from the epoch with the lowest `val/loss`; so one checkpoint is recorded at the end, at that epoch's step, and it
holds `model.pt` plus a sidecar. A run stopped before it finishes registers no model. Datasets (`tm.log_dataset`): `train`
(90%) and `validation` (10%), reproduced from the trainer's split (`random_split`, seed 42).

**No held-out test set, and the validation set also picks the checkpoint**: `val/loss` and `val/spearman_rho` are optimistic
for new pairs. With fewer than 100 rows the validation split has fewer than 10 rows and its Spearman is not meaningful.
This is how the built-in tool works and it is kept.

## Serving the model

`@tm.predictor` (`predictor.py`), L40S / 32 Gi. Inputs: `csvFile` (pairs to score), `sequenceColumn`, `targetColumn`. Output
`predictions.csv`: `kd_pred` (log10 Kd in nM, lower is better) first, then every column of your CSV unchanged. The same input
rules apply (without Kd). Models trained by this tool only; the pretrained AlphaBind is not offered, as in the built-in tool.
`model.pt` is a pickled PyTorch module and is loaded with `weights_only=False`: only serve models you trained.

## Differences from the built-in Tamarind tool

Changes the platform forces, that tracking needs, and one input check listed last:

- **Disk.** The built-in had an 80 GiB pod volume and refused training sets whose embeddings exceed 40 GB. A custom tool's
  working volume is at most 50 GiB (`homeDiskGi`, set in `config.json`), so the limit here is **25 GB** of embeddings, about
  40,000 unique 120-residue sequences (the built-in: about 65,000). The embeddings are written under `/home/ubuntu` when it
  exists.
- **Image.** A public `pytorch/pytorch` base with the built-in's library versions instead of its private CUDA image. ESM-2 3B
  comes from the public Hugging Face repo at a pinned revision instead of Tamarind's model bucket; the pretrained AlphaBind
  checkpoint comes from the upstream GitHub repo at a pinned commit (sha256 checked).
- The AlphaBind code is vendored in `alphabind/` (upstream plus the built-in's three small patches: the Hugging Face ESM
  embedder, `weights_only=False`, a `.float()`), and the trainer is started through `alphabind_launch.py`, which only makes
  Lightning's CSV logger flush `metrics.csv` every step (default every 100) so the curves are live.
- One checkpoint at the end of the run (see above) registers the model; the built-in uploaded `model.pt`, `training_metrics.csv`
  and `metrics.json` from `out/`. The last two are still written to the run output. In `metrics.json`, `train_rows` is the rows the
  model trained on (90%); the built-in wrote the whole file's row count under that name (`val_rows` is the same in both).
- The column pickers become plain `text` inputs; `timeout_hours` is 24 (the maximum, as the built-in).
- One input check the built-in does not have: a training CSV with an unmapped column named `embedding_location_a` or
  `embedding_location_alpha` is refused up front (the built-in's feature step raised `columns overlap` on it after the embedding
  phase). Scoring is not affected: it never joins your columns, so they come back unchanged beside `kd_pred`.

## Known defects, kept as they are (faithful port)

- Selection and reporting on the same 10% validation split; no test split.
- The model file exists only after the last epoch (no per-epoch checkpoint).
- The dataloaders hard-code `num_workers=7` while 4 CPUs are requested.
- The pretrained AlphaBind was trained on BioNeMo `esm2nv` embeddings; Hugging Face weights of the same model replace them for
  both training and prediction, so the two agree with each other.

## Upstream and licences

Upstream code: [A-Alpha-Bio/alphabind](https://github.com/A-Alpha-Bio/alphabind) @ `15d2582fb0d5c39fb0d479120cf109cbc0a6a554`,
MIT (copy in `alphabind/LICENSE`). Weights: the pretrained AlphaBind checkpoint ships in that repository (MIT); ESM-2 3B,
Hugging Face `biohub/esm2_t36_3B_UR50D` (formerly `facebook/esm2_t36_3B_UR50D`) @ `476b639933c8baad5ad09a60ac1a87f987b656fc`,
licence MIT (Hugging Face model tag).

## Develop locally (CPU, no Docker)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch "numpy<2" pandas==2.2.3 scipy==1.13.1 lightning==2.4.0 transformers==4.46.3 \
  click tqdm python-dotenv pytest \
  https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz
# the 65 MB pretrained checkpoint (sha256 in the Dockerfile) is needed by the smoke test
ALPHABIND_PRETRAINED=/path/to/alphabind_pretrained_checkpoint.pt .venv/bin/python -m pytest tests -q
```

The smoke test runs the real code path on the CPU; the only stand-in is the ESM-2 3B embedder, replaced by a randomly
initialised ESM model of the same hidden size (2560) generated by the test. `tm_track.py` and `dev/check_conformance.py` are
shared across the Tamarind finetuning repos and identical in each.
