# Local Small Language Model (SLM)

A clean, from-scratch Llama-style decoder-only Small Language Model (~4.26M trainable parameters) built with PyTorch, optimized for local Windows CPU execution under a 6 GB RAM budget using memory-mapped `uint16` token shards and gradient accumulation.

## Project Structure

- [config.py](config.py): Dataclasses (`DataConfig`, `ModelConfig`, `TrainConfig`, `SLMConfig`) holding all hyperparameters.
- [prepare_data.py](prepare_data.py): Streams `roneneldan/TinyStories` (or reads `--custom_txt`), trains a 4096-vocab byte-level BPE tokenizer (`data/tokenizer.json`), and writes `data/train.bin` / `data/val.bin` (`uint16`).
- [model.py](model.py): Llama-style decoder-only Transformer with RMSNorm, RoPE, causal `scaled_dot_product_attention`, SwiGLU FFN, and tied input/output embeddings.
- [train.py](train.py): Memory-mapped training loop with AdamW, cosine LR decay + 10% warmup, gradient accumulation, `psutil` RAM telemetry, and atomic checkpointing.
- [generate.py](generate.py): Streaming CLI text generator with temperature, top-k, and top-p sampling.
- [chat_gui.py](chat_gui.py) & [chat_ui.html](chat_ui.html): Zero-dependency local web Chat & Completion GUI with real-time token streaming and live sampling controls.
- [launch_chat_gui.bat](launch_chat_gui.bat): One-click Windows batch launcher for the Chat GUI.
- [data/persona_seed.jsonl](data/persona_seed.jsonl): 60 conversational seed examples giving the model a warm, witty, concise persona.
- [prepare_chat_data.py](prepare_chat_data.py): Builds assistant-masked SFT tensors (`data/chat_train.pt`, `data/chat_val.pt`).
- [finetune_chat.py](finetune_chat.py): Stage 2 Supervised Fine-Tuning (SFT) script outputting `checkpoints/chat_best.pt`, `checkpoints/chat_latest.pt`, and `logs/chat_metrics.csv`.
- [chat.py](chat.py): Interactive terminal chat CLI with rolling context, repetition penalty, and `/reset`, `/persona`, `/exit` commands.

## Windows PowerShell Setup

```powershell
# Create and activate virtual environment (if not already present)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install torch numpy tokenizers datasets tqdm psutil
```

## Quickstart Commands (Windows PowerShell)

### 1. Prepare Tokenizer & Dataset

Default (first 20,000 rows of `roneneldan/TinyStories`):

```powershell
python prepare_data.py
```

Custom subset size or local `.txt` corpus:

```powershell
python prepare_data.py --num_samples 5000
python prepare_data.py --custom_txt path\to\corpus.txt
```

### 2. Train the Model

Pick your final `--max_steps` upfront so `get_cosine_lr` decays smoothly to `min_lr` (`6e-5`) without an upward LR jump on `--resume`, and widen `--eval_interval` to reduce disk I/O (`50` for 1,000 steps; `100` for 3,000 steps):

```powershell
# 1,000-step run (evaluates & saves every 50 steps)
.\run_train.ps1 --max_steps 1000 --eval_interval 50

# 3,000-step run (evaluates & saves every 100 steps)
.\run_train.ps1 --max_steps 3000 --eval_interval 100
```

Smoke test:

```powershell
.\run_train.ps1 --max_steps 50 --eval_interval 25
```

### 3. Resume Training

Resume an interrupted run from `checkpoints\latest.pt` using the **same** `--max_steps` chosen at start:

```powershell
.\run_train.ps1 --resume --max_steps 3000 --eval_interval 100
```

### 4. Generate Text

```powershell
python generate.py --prompt "Once upon a time" --max_new_tokens 100 --temperature 0.8 --top_k 40 --top_p 0.9
```

Use a specific checkpoint:

```powershell
python generate.py --checkpoint checkpoints\best.pt --prompt "Lily found a little" --max_new_tokens 120
```

### 5. Launch the Chat GUI

Double-click [launch_chat_gui.bat](launch_chat_gui.bat) in Windows Explorer, or run from PowerShell (opens `http://127.0.0.1:7860` automatically):

```powershell
.\launch_chat_gui.bat
```

Or run directly with Python:

```powershell
python chat_gui.py
```

Or specify a port without auto-opening a browser tab:

```powershell
python chat_gui.py --port 7860 --no-browser
```

---

## Stage 2: Conversational Fine-Tuning (SFT) & Terminal Chat

### 1. Prepare Assistant-Masked Chat Dataset

Merges `data\persona_seed.jsonl` (oversampled 5x) with short English dialogues from `HuggingFaceTB/everyday-conversations-llama3.1-2k` (`<= 256` tokens):

```powershell
.\.venv\Scripts\python.exe prepare_chat_data.py
```

Offline / persona-only mode:

```powershell
.\.venv\Scripts\python.exe prepare_chat_data.py --persona_only
```

### 2. Run Conversational SFT

Fine-tunes from `checkpoints\best.pt` (`lr=1e-4`, `epochs=5` default) and logs metrics to `logs\chat_metrics.csv`:

```powershell
.\.venv\Scripts\python.exe finetune_chat.py
```

Quick 2-epoch run:

```powershell
.\.venv\Scripts\python.exe finetune_chat.py --epochs 2
```

### 3. Launch Interactive Terminal Chat

```powershell
.\.venv\Scripts\python.exe chat.py
```

Inside chat: use `/reset` to clear history, `/persona` to view active model/sampling settings, and `/exit` to quit.
