#!/usr/bin/env python3
"""Best-of-N local tweet generator & ranker using MLX Qwen3-8B-4bit + critic + SuperEnsembleV5 + voice_gate_v5."""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.sample_utils import make_logits_processors, make_sampler
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
VENDOR_DIR = ROOT / "vendor"
DET_V5_ROOT = VENDOR_DIR / "human_detector_v5"

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from train_human_detector_v5 import (  # noqa: E402
    DB_BASE,
    DebertaMeanPoolDetector,
    get_device,
    predict_cls_p_human,
)
from voice_gate_v5 import voice_gate_v5  # noqa: E402

DEFAULT_MODEL = "mlx-community/Qwen3-8B-4bit"
DEFAULT_ADAPTER_PATH = ROOT / "adapters"

WRITER_V5_SYSTEM = (
    "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
    "Keep it sharp, direct, and natural — never like a marketer, AI assistant, or LinkedIn post. "
    "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
)

# Sharp, varied real human (spark -> tweet) examples from data/train.jsonl
FEW_SHOT_EXAMPLES: list[tuple[str, str]] = [
    (
        "Spark: Others using AI for math breakthroughs; me, just built a clock with it, humble contrast.",
        "some people use ai for mathematical breakthroughs\n\ni made a clock",
    ),
    (
        "Spark: exported kindle, podcast, youtube history, checking real interests, then quick book timeline build",
        "i pulled my kindle, podcast, youtube history to re-affirm what i think is interesting to me\n\nthen quickly spun up this book timeline",
    ),
    (
        "Spark: power as true AI bottleneck, not models or chips — focus shift, energy over compute",
        "If power is the real constraint for AI…maybe worrying about models and chips is a misplaced effort.",
    ),
    (
        "Spark: Ultra vs Max 20x naming, Ultra plan drops 5 hour rate limits for subscribers",
        "Ultra has a better ring to it than Max 20x. Also no more 5 hour rate limits for Ultra subs.",
    ),
    (
        "Spark: bot problem worse on X than YouTube, Instagram, Facebook; X needs to act faster",
        "Other than X I also use YouTube, Instagram, Facebook. There is nowhere the bot apocalypse that there is here. X should move their asses.",
    ),
    (
        "Spark: AI labs feigning surprise at bad user experiences; product quality failures are lab's responsibility, not users'",
        "lab folks - cut this 'gee golly' crap out\n\nif users use a product and its bad, thats YOUR problem.",
    ),
]

CRITIC_SYSTEM = (
    "You are a blunt X editor judging a draft tweet against its input spark. "
    "Score two dimensions from 1 to 10 (be strict; 4-5 is mediocre/paraphrased, 8+ is genuinely sharp):\n"
    "- natural: fluent, idiomatic English that a real person would actually type (penalize awkward grammar or robotic phrasing).\n"
    "- punchy: has rhythm, a clear angle, and isn't a flat word-for-word paraphrase of the spark.\n"
    "- faithful: true if the draft accurately preserves the spark's actual meaning without reversing or garbling it; false otherwise.\n"
    'Return ONLY strict JSON with no extra text: {"natural": <int 1-10>, "punchy": <int 1-10>, "faithful": <true|false>}'
)


class SuperEnsembleV5:
    """3-Architecture Local MPS OSS Human-vs-AI Detector (ModernBERT + DeBERTa-v3-large + RoBERTa)."""

    def __init__(self, device: torch.device, det_root: Path = DET_V5_ROOT):
        self.device = device

        self.mb_tok = AutoTokenizer.from_pretrained(det_root / "modernbert_base")
        self.mb_mod = (
            AutoModelForSequenceClassification.from_pretrained(det_root / "modernbert_base")
            .to(device)
            .eval()
        )

        self.rb_tok = AutoTokenizer.from_pretrained(det_root / "roberta_base")
        self.rb_mod = (
            AutoModelForSequenceClassification.from_pretrained(det_root / "roberta_base")
            .to(device)
            .eval()
        )

        self.db_tok = AutoTokenizer.from_pretrained(det_root / "deberta_v3_large")
        self.db_mod = DebertaMeanPoolDetector(DB_BASE)
        state_dict = torch.load(
            det_root / "deberta_v3_large" / "state_dict.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.db_mod.load_state_dict(state_dict)
        self.db_mod.to(device).eval()

    def predict_p_human(self, texts: list[str], batch_size: int = 24) -> list[float]:
        if not texts:
            return []
        p_mb = predict_cls_p_human(self.mb_mod, self.mb_tok, texts, self.device, batch_size=batch_size)
        p_rb = predict_cls_p_human(self.rb_mod, self.rb_tok, texts, self.device, batch_size=batch_size)
        p_db = predict_cls_p_human(
            self.db_mod, self.db_tok, texts, self.device, batch_size=16, is_deberta=True
        )
        return [round(0.40 * a + 0.35 * c + 0.25 * b, 4) for a, b, c in zip(p_mb, p_rb, p_db)]


def strip_thinking(text: str) -> str:
    """Remove any Qwen3 <think>...</think> blocks cleanly."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S)
    return cleaned.strip()


def format_spark_prompt(idea: str) -> str:
    text = idea.strip()
    if text.startswith(("Spark:", "Quote-tweeting:")):
        return text
    return f"Spark: {text}"


def apply_chat_template_no_think(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_writer_messages(user_prompt: str, use_few_shot: bool) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": WRITER_V5_SYSTEM}]
    if use_few_shot:
        for ex_user, ex_assistant in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": ex_user})
            messages.append({"role": "assistant", "content": ex_assistant})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def parse_critic_json(raw: str) -> dict:
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            natural = max(1, min(10, int(round(float(obj.get("natural", 5))))))
            punchy = max(1, min(10, int(round(float(obj.get("punchy", 5))))))
            faithful = bool(obj.get("faithful", True))
            return {"natural": natural, "punchy": punchy, "faithful": faithful}
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return {"natural": 5, "punchy": 5, "faithful": True}


def critique_draft(model, tokenizer, user_prompt: str, draft: str) -> dict:
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {"role": "user", "content": f"Input:\n{user_prompt}\n\nDraft:\n{draft}\n\nReturn JSON."},
    ]
    prompt = apply_chat_template_no_think(tokenizer, messages)
    raw = mlx_lm.generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=80,
        sampler=make_sampler(temp=0.0),
        verbose=False,
    )
    return parse_critic_json(strip_thinking(raw))


def generate_and_critique(
    model_id: str,
    adapter_path: Path | None,
    user_prompt: str,
    n: int,
    temp: float,
    top_p: float,
    min_p: float,
    rep_penalty: float,
    max_tokens: int,
    use_few_shot: bool,
    use_critic: bool,
) -> list[dict]:
    adapter_arg = str(adapter_path) if adapter_path is not None else None
    model, tokenizer = mlx_lm.load(model_id, adapter_path=adapter_arg)
    prompt = apply_chat_template_no_think(tokenizer, build_writer_messages(user_prompt, use_few_shot))
    sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p)
    logits_processors = make_logits_processors(repetition_penalty=rep_penalty)

    rows: list[dict] = []
    for idx in range(1, n + 1):
        raw = mlx_lm.generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
            verbose=False,
        )
        draft = strip_thinking(raw)
        v_score, viols = voice_gate_v5(draft, user_prompt)
        rows.append(
            {
                "idx": idx,
                "draft": draft,
                "voice_score": v_score,
                "violations": viols,
                "passed_gate": v_score == 1.0 and not viols,
                "critic": None,
            }
        )

    if use_critic:
        # Critique voice_gate-passing drafts (or all drafts if every draft failed the gate)
        targets = [r for r in rows if r["passed_gate"]] or rows
        print(f"Running local critic pass on {len(targets)} drafts...")
        for r in targets:
            r["critic"] = critique_draft(model, tokenizer, user_prompt, r["draft"])

    # Free MLX GPU memory before loading the 3-model PyTorch MPS detector ensemble
    del model, tokenizer
    gc.collect()
    mx.clear_cache()

    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and rank Best-of-N tweets with MLX + critic + SuperEnsembleV5 + voice_gate_v5."
    )
    parser.add_argument("idea", help="Rough 8-18 word tweet spark/idea.")
    parser.add_argument("--n", type=int, default=8, help="Number of drafts to generate (default: 8).")
    parser.add_argument("--temp", type=float, default=0.78, help="Sampling temperature (default: 0.78).")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p (default: 0.9).")
    parser.add_argument("--min-p", type=float, default=0.05, help="Min-p token filter (default: 0.05).")
    parser.add_argument("--rep-penalty", type=float, default=1.08, help="Repetition penalty (default: 1.08).")
    parser.add_argument("--top", type=int, default=3, help="Number of top drafts to display (default: 3).")
    parser.add_argument("--max-tokens", type=int, default=240, help="Max tokens per draft (default: 240).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX model repo/path (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--adapter-path",
        default=str(DEFAULT_ADAPTER_PATH),
        help=f"Path to trained LoRA adapters (default: {DEFAULT_ADAPTER_PATH}). Pass '' to disable.",
    )
    parser.add_argument(
        "--no-few-shot",
        action="store_true",
        help="Disable few-shot real human tweet examples in the prompt.",
    )
    parser.add_argument(
        "--no-critic",
        action="store_true",
        help="Disable the local Qwen3 naturalness/punchiness/faithfulness critic pass.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    user_prompt = format_spark_prompt(args.idea)
    use_few_shot = not args.no_few_shot
    use_critic = not args.no_critic

    adapter_path: Path | None = None
    if args.adapter_path:
        candidate = Path(args.adapter_path)
        if not candidate.exists():
            print(
                f"Error: adapter path '{candidate}' does not exist yet.\n"
                "Run './scripts/train.sh' first, or pass --adapter-path '' to run the base model.",
                file=sys.stderr,
            )
            sys.exit(1)
        adapter_path = candidate

    mode_desc = f"{args.model}" + (f" + {adapter_path.name}" if adapter_path else " (base, no adapter)")
    print(
        f"Generating {args.n} drafts (temp={args.temp}, top_p={args.top_p}, "
        f"min_p={args.min_p}, rep_penalty={args.rep_penalty}, few_shot={use_few_shot}) with {mode_desc}..."
    )
    scored = generate_and_critique(
        model_id=args.model,
        adapter_path=adapter_path,
        user_prompt=user_prompt,
        n=args.n,
        temp=args.temp,
        top_p=args.top_p,
        min_p=args.min_p,
        rep_penalty=args.rep_penalty,
        max_tokens=args.max_tokens,
        use_few_shot=use_few_shot,
        use_critic=use_critic,
    )

    device = get_device()
    print(f"Scoring {len(scored)} drafts with SuperEnsembleV5 on {device}...")
    ensemble = SuperEnsembleV5(device)
    p_humans = ensemble.predict_p_human([r["draft"] for r in scored])

    for r, p_hum in zip(scored, p_humans):
        r["p_human"] = p_hum
        if r["critic"] is not None:
            critic_norm = (r["critic"]["natural"] + r["critic"]["punchy"]) / 20.0
            r["rank_score"] = round(0.50 * p_hum + 0.50 * critic_norm, 4)
        else:
            r["rank_score"] = p_hum

    passing = [row for row in scored if row["passed_gate"]]
    if passing:
        faithful_passing = [
            row for row in passing if row["critic"] is None or row["critic"]["faithful"]
        ]
        pool = faithful_passing if faithful_passing else passing
        ranked = sorted(pool, key=lambda r: r["rank_score"], reverse=True)
        filtered_gate = len(scored) - len(passing)
        filtered_faith = len(passing) - len(pool)
        notes = []
        if filtered_gate:
            notes.append(f"{filtered_gate} filtered by voice_gate_v5")
        if filtered_faith:
            notes.append(f"{filtered_faith} filtered by critic faithfulness")
        note_str = f" ({', '.join(notes)})" if notes else ""
        print(f"\nShowing top {min(args.top, len(ranked))} of {len(pool)} passing drafts{note_str}:")
    else:
        ranked = sorted(scored, key=lambda r: (r["voice_score"], r["rank_score"]), reverse=True)
        print(
            f"\n[WARNING] All {len(scored)} drafts failed voice_gate_v5. "
            f"Showing top {min(args.top, len(ranked))} with violations flagged:"
        )

    # Deduplicate identical drafts while keeping order
    deduped: list[dict] = []
    seen: set[str] = set()
    for row in ranked:
        key = row["draft"].strip().lower()
        if key not in seen:
            seen.add(key)
            deduped.append(row)

    for rank, row in enumerate(deduped[: args.top], 1):
        status = "PASS" if row["passed_gate"] else f"FAIL ({', '.join(row['violations'])})"
        header = f"#{rank} | score={row['rank_score']:.4f} | p_human={row['p_human']:.4f}"
        if row["critic"] is not None:
            c = row["critic"]
            header += f" | critic=nat:{c['natural']}/10,punch:{c['punchy']}/10,faith:{c['faithful']}"
        header += f" | voice_gate_v5={status}"
        print(f"\n{'=' * 72}")
        print(header)
        print("-" * 72)
        print(row["draft"])
    print(f"\n{'=' * 72}")


if __name__ == "__main__":
    main()
