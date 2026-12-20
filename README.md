# Ettu Brute

Ettu Brute is a series of language models trained from scratch. The project began with 50M and 97M parameter models and now focuses on training a **300M parameter transformer toward a 20 billion token target**.

[Model checkpoints and training artifacts](https://huggingface.co/buckets/raaaaa32/Ettu_Brute) · [V2 training code](train_v2.py) · [Wikipedia search](wiki/wiki_search.py)

## Training status

**V2 training is in progress.** The [public checkpoint metadata](https://huggingface.co/buckets/raaaaa32/Ettu_Brute/resolve/v2_300m/meta.json) recorded 1,310,720 tokens at step 40 when this README was prepared. That snapshot may lag behind ongoing training. The published trainer uses a time budget, so reaching the 20B target requires tracking cumulative tokens across sessions.

| Stage | Focus | Hugging Face bucket folders |
| --- | --- | --- |
| 50M | Early pretraining experiments | `checkpoints/`, `pretrain/` |
| 97M | Continued pretraining, supervised fine-tuning and chat | `run_97m/`, `run2/`, `run3/`, `sft_v3/` through `sft_v5/` |
| Retrieval | Search over Wikipedia passages | `wiki/` |
| 300M | TPU training with JAX and Flax | `v2_300m/` |

## Training data

The full v2 run samples documents from four Hugging Face datasets. These percentages describe sampling probabilities. Actual token shares depend on document length.

| Dataset | Configuration | Probability |
| --- | --- | ---: |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | sample-100BT | 45% |
| [DCLM](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | baseline 1.0 | 25% |
| [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | cosmopedia-v2 | 20% |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | finemath-3plus | 10% |

The short smoke test uses FineWeb-Edu alone. Earlier experiments included TinyStories. The [pretraining](legacy/1_build_pretrain3.py) and [chat](legacy/2_build_chat_v4.py) scripts also reference SmolTalk, Smol-SmolTalk, UltraChat, OpenOrca and LMSYS-Chat-1M. Each dataset has its own access and licensing terms.

## PyTorch · 97M

Install torch, numpy and tokenizers in a fresh environment. For a short continuation run, download a trusted compatible checkpoint and the paired training data from the bucket into your working directory. Check the dataset terms before use.

    python legacy/train.py ettu_brute_97m_chat_v2.pt data_v4.npz --steps 10

Use run2/ettu_brute_97m_chat_v2.pt and sft_v4/data_v4.npz. The trainer also accepts a one-dimensional .npy stream of token IDs for continued pretraining. It starts a fresh AdamW optimizer and writes continued.pt. Use the matching 16K BPE tokenizer.

The shared Claude conversation supplied the model definition, interactive chat, pretraining data preparation, v4 chat data preparation and Wikipedia index builder. The original Kaggle training attachment was empty in the shared copy. [The replacement loop](legacy/train.py) is a reconstruction and does not reproduce the original training schedule. Checkpoint compatibility has not been verified.

The numbered legacy scripts are Colab references. Review their Drive paths, access requirements and dataset licenses before running them in separate runtimes. They use datasets, huggingface_hub and pyarrow for data preparation. Chat looks for run2 or run_97m in MyDrive/ETTU_BRUTE. The Wikipedia search helper requires a separate SQLite index.

## JAX / Flax · 300M experiment

[The v2 trainer](train_v2.py) adapts the final Google Doc script for local checkpoint storage. It uses 22 layers, 16 query heads, four key/value heads and a 2,048-token context. It uses the SmolLM2-135M tokenizer, separate from the 97M tokenizer.

In a fresh TPU environment with accelerator-compatible JAX installed, run

    pip install flax optax datasets huggingface_hub transformers safetensors zstandard
    python train_v2.py

The default test runs up to 40 steps on streamed data. It still allocates the full model. FULL_RUN=1 enables the longer training schedule. Set LOCAL_CKPT to a fresh directory per experiment. Only set TRUST_LOCAL_OPT=1 for optimizer state you created yourself. Never unpickle untrusted files. No automatic bucket uploads occur.

The [metadata snapshot](v2_300m/meta.json) describes the public checkpoint. It does not establish completion of a full training run. The training scripts are experimental and have not been validated end to end.
