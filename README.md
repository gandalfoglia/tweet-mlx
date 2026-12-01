# tweet-mlx

Local Apple Silicon pipeline that fine-tunes `Qwen3-8B-4bit` with MLX QLoRA on real human X posts and ranks Best-of-N drafts using a rule-based AI-tell filter (`voice_gate_v5`), a local critic pass, and a 3-model human-vs-AI detector ensemble (`SuperEnsembleV5`) on MPS.

Built on [`poseljacob/tweet-human-vs-ai-v5`](https://huggingface.co/datasets/poseljacob/tweet-human-vs-ai-v5) and [`poseljacob/Inkling-2-Mini-tweet-v5`](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5).

## How it works

```text
rough spark (8-18 words)
  -> Qwen3-8B-4bit + LoRA + 6 real human few-shot examples (MLX) -> N drafts
  -> voice_gate_v5 (regex/grounding filter for AI crutches, antithesis, slop)
  -> local Qwen3 critic (natural 1-10, punchy 1-10, faithful bool)
  -> free MLX Metal cache (keeps peak RAM within 18GB unified memory)
  -> SuperEnsembleV5 on MPS (0.40 ModernBERT + 0.35 DeBERTa-v3-large + 0.25 RoBERTa) -> p_human
  -> rank passing drafts by 0.50 * p_human + 0.50 * critic_score
```

## Requirements

- macOS on Apple Silicon (tested on 18GB unified memory)
- `uv` and Python 3.11+
- ~8 GB disk space (~4.5 GB for `Qwen3-8B-4bit`, ~2.85 GB for `SuperEnsembleV5` weights)

## Setup

```bash
uv sync
uv run python scripts/download_vendor.py
uv run python scripts/prepare_data.py
```

`prepare_data.py` pulls `writer_train_v5.jsonl` (619 rows) and `writer_eval_v5.jsonl` (71 rows) from Hugging Face and formats them into MLX chat JSONL (`data/train.jsonl`, `data/valid.jsonl`) using `WRITER_V5_SYSTEM`.

## Training

Runs 150 steps of QLoRA on `mlx-community/Qwen3-8B-4bit` with `--grad-checkpoint` and saves adapters to `./adapters`:

```bash
./scripts/train.sh
```

Reference run (batch size 4, lr `1e-4`, 150 iters):
- Runtime: 35m on Apple Silicon
- Final loss: train `1.048`, val `1.201`
- Extra `mlx_lm.lora` flags can be appended directly (e.g. `./scripts/train.sh --mask-prompt`).

## Usage

Pass a sparse, comma-separated 8 to 18 word spark:

```bash
uv run python tweet.py "fine-tuned Qwen3-8B on MacBook with MLX in 35 min, drained my battery, actually sounds human"
```

Useful flags:
- `--n 8` / `--top 3`: number of drafts to generate and top results to print
- `--temp 0.78` / `--top-p 0.9` / `--min-p 0.05` / `--rep-penalty 1.08`: sampling controls
- `--adapter-path ""`: run base `Qwen3-8B-4bit` without LoRA adapters
- `--no-few-shot`: disable the 6 few-shot human examples in the prompt
- `--no-critic`: skip the local critic pass and rank purely by `p_human`

## Benchmark results

Head-to-head on the same spark (`"fine-tuned Qwen3-8B on MacBook with MLX in 35 min, drained my battery, actually sounds human"`), 8 drafts each, all passing `voice_gate_v5`, scored by `SuperEnsembleV5` on MPS:

| Setup | Best `p_human` | Top draft |
| --- | --- | --- |
| Base `Qwen3-8B-4bit` + few-shot | `0.2243` | `Fine-tuned Qwen3-8B on my MacBook with MLX in 35 minutes. Battery died, but it actually sounds human.` |
| Frontier model (casual prompt, 8 drafts) | `0.2570` | `mlx fine-tuned qwen3-8b in 35 mins on my macbook, drained the whole battery, and somehow it actually sounds human` |
| Local `Qwen3-8B-4bit` LoRA + few-shot | `0.6861` | `i fine-tuned qwen3-8b on a macbook with mlx in 35 mins (and it drained my battery)` / `and it sounds human` |

Notes from testing:
- Base `Qwen3-8B-4bit` collapsed onto the exact same sentence across multiple drafts.
- Frontier casual drafts scored between `0.0704` and `0.2570`. Lowercase text and slang like `"tbh"`, `"battery is cooked"`, and `"rip battery though"` still triggered the adversarially trained detector.
- The 150-step local LoRA scored ~3x higher on `p_human` than both base `Qwen3-8B-4bit` and frontier casual attempts.
- `top_p=0.9`, `min_p=0.05`, and `repetition_penalty=1.08` eliminated rare tail-token artifacts and repetition loops without retraining.

## Practical notes

- Sparse comma-separated sparks work better than full sentences, which the 8B model tends to paraphrase literally.
- `SuperEnsembleV5` measures human-likeness, not engagement. Treat outputs as natural first drafts to lightly edit, or customize `FEW_SHOT_EXAMPLES` in `tweet.py` to match one specific voice.
- If you retrain later while plugged in, pass `--mask-prompt` to `./scripts/train.sh` so loss is computed only on the assistant tweet tokens rather than the system prompt.

## Repository layout

```text
tweet-mlx/
├── tweet.py                    # Best-of-N generator, critic, voice_gate_v5 + SuperEnsembleV5 ranker
├── scripts/
│   ├── download_vendor.py      # Pulls voice_gate_v5 + SuperEnsembleV5 weights into vendor/
│   ├── prepare_data.py         # Builds data/train.jsonl (619) and data/valid.jsonl (71)
│   └── train.sh                # MLX QLoRA training script
├── data/                       # Generated MLX chat JSONL files (gitignored)
├── adapters/                   # Trained LoRA weights (gitignored)
└── vendor/                     # Downloaded detector scripts and weights (gitignored)
```
