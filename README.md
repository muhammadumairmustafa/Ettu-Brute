# Ettu Brute

Ettu Brute explores training small language models from scratch, adapting them for conversation and retrieving Wikipedia passages. The project includes a PyTorch 97M chat model and a separate experimental 300M JAX transformer.

[Checkpoints, tokenizer and training artifacts on Hugging Face](https://huggingface.co/buckets/raaaaa32/Ettu_Brute)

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
