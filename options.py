"""Command-line configuration shared by MSS-Net training and inference."""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "ptb-xl-1.0.3"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)


def build_parser(description: str = "Train MSS-Net on PTB-XL") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "mssnet")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--base-dim", type=int, default=64, help="MSS-Net encoder width; must be even")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a torch device string")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--log-every-steps", type=int, default=20,
        help="Print and append training progress every N batches",
    )
    parser.add_argument(
        "--checkpoint-every-steps", type=int, default=100,
        help="Save a resumable last.pt checkpoint every N training batches",
    )
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-valid-records", type=int, default=None)
    parser.add_argument("--max-test-records", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    return parser


class Options:
    """Small compatibility wrapper for the copied template's Options API."""

    def init(self, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        configured = build_parser(parser.description or "Train MSS-Net on PTB-XL")
        for action in configured._actions[1:]:
            parser._add_action(action)
        return parser
