#!/usr/bin/env python3
"""Download voice_gate_v5 and SuperEnsembleV5 detector weights into vendor/."""
from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "vendor"


def main() -> None:
    path = snapshot_download(
        repo_id="poseljacob/Inkling-2-Mini-tweet-v5",
        local_dir=str(VENDOR_DIR),
        allow_patterns=[
            "voice_gate_v3.py",
            "voice_gate_v4.py",
            "voice_gate_v5.py",
            "train_human_detector_v5.py",
            "human_detector_v5/**",
        ],
    )
    print(f"Downloaded vendor files to: {path}")


if __name__ == "__main__":
    main()
