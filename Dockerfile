# AlphaBind finetuning on Tamarind (antibody-antigen affinity). Public base image only; everything the run needs is baked
# here, outside /app, because the runtime has no network and uploaded source replaces /app.
# Versions follow the built-in tool's image: torch 2.4.1, lightning 2.4.0, transformers 4.46.3, numpy < 2.
FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    "numpy<2" pandas==2.2.3 scipy==1.13.1 lightning==2.4.0 transformers==4.46.3 click tqdm python-dotenv

# ESM-2 3B (the AlphaBind embedder, ~11 GB fp32), from the public Hugging Face repo at a pinned revision. The repo was
# facebook/esm2_t36_3B_UR50D and is now biohub/esm2_t36_3B_UR50D (the Hub redirects the old name); MIT. TF/Flax copies skipped.
ENV ALPHABIND_ESM_MODEL_PATH=/opt/esm2_t36_3B_UR50D ALPHABIND_ESM_DTYPE=float32
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('biohub/esm2_t36_3B_UR50D', revision='476b639933c8baad5ad09a60ac1a87f987b656fc', \
local_dir='/opt/esm2_t36_3B_UR50D', \
allow_patterns=['config.json', 'vocab.txt', 'tokenizer_config.json', 'special_tokens_map.json', 'pytorch_model*'])" \
    && test -f /opt/esm2_t36_3B_UR50D/pytorch_model.bin.index.json \
    && python -c "from transformers import AutoConfig, AutoTokenizer; \
AutoTokenizer.from_pretrained('/opt/esm2_t36_3B_UR50D'); \
assert AutoConfig.from_pretrained('/opt/esm2_t36_3B_UR50D').hidden_size == 2560"

# The pretrained AlphaBind checkpoint (65,077,603 bytes, MIT), from the public upstream repo at a pinned commit.
ENV ALPHABIND_PRETRAINED=/opt/alphabind/alphabind_pretrained_checkpoint.pt
RUN mkdir -p /opt/alphabind \
    && python -c "import hashlib, urllib.request; \
p='/opt/alphabind/alphabind_pretrained_checkpoint.pt'; \
urllib.request.urlretrieve('https://github.com/A-Alpha-Bio/alphabind/raw/15d2582fb0d5c39fb0d479120cf109cbc0a6a554/alphabind/models/alphabind_pretrained_checkpoint.pt', p); \
h=hashlib.sha256(open(p,'rb').read()).hexdigest(); \
assert h=='29596d70685bc88e4b91e7721bdd2b0f4f1d2b699a38e620228b8ba7a6bb9c23', h"

# Nothing is fetched at run time.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY . /app
