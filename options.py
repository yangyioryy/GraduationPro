"""Command-line configuration shared by MSS-Net training and inference."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "ptb-xl-1.0.3"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
)


class ResolvedParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def parse_args(self, args=None, namespace=None):
        tokens = list(sys.argv[1:] if args is None else args)
        result = super().parse_args(tokens, namespace)
        explicit = {token.split("=")[0][2:].replace("-", "_") for token in tokens if token.startswith("--")}
        result._explicit = explicit
        if result.model == "resnet1d18" and "base_dim" not in explicit:
            result.base_dim = 64
        if result.preset == "paper":
            # CPU causal controls support disabling coupled L2 for new paper runs.
            # Explicit overrides and saved checkpoint settings still take precedence.
            defaults = dict(model="paper", loss="paper", samples=5000, base_dim=64, fusion_dim=128, attention_heads=8, fusion_stride=1, label_smoothing=.1, optimizer="adam", learning_rate=.001, weight_decay=0., batch_size=64, epochs=100, scheduler="warmup_cosine", schedule_epochs=100, selection_metric="macro_auc")
            for key, value in defaults.items():
                if key not in explicit:
                    setattr(result, key, value)
        if "kv_stride" not in explicit:
            result.kv_stride = 8 if result.paper_revision == 1 else 1
        if result.loss is None:
            result.loss = "paper" if result.model == "paper" else "bce"
        if result.early_stopping_patience < 0:
            self.error("--early-stopping-patience must be nonnegative")
        if not math.isfinite(result.early_stopping_min_delta) or result.early_stopping_min_delta < 0:
            self.error("--early-stopping-min-delta must be finite and nonnegative")
        if not math.isfinite(result.backbone_dropout) or not 0 <= result.backbone_dropout < 1:
            self.error("--backbone-dropout must be finite and in [0,1)")
        if not math.isfinite(result.morphology_residual_scale) or not 0 < result.morphology_residual_scale <= 1:
            self.error("--morphology-residual-scale must be finite and in (0,1]")
        if not math.isfinite(result.bce_positive_weight_power) or not 0 <= result.bce_positive_weight_power <= 1:
            self.error("--bce-positive-weight-power must be finite and in [0,1]")
        if not result.checkpoint and result.bce_positive_weight_power > 0 and result.loss != "bce":
            self.error("--bce-positive-weight-power requires --loss bce")
        if not result.checkpoint and result.model != "paper" and (result.backbone_dropout != 0 or result.dci_mode != "full" or result.fusion_value_norm != "none" or result.morphology_residual_scale != 1.0):
            self.error("nondefault paper controls require --model paper")
        return result


def build_parser(description: str = "Train MSS-Net on PTB-XL") -> argparse.ArgumentParser:
    parser = ResolvedParser(description=description)
    parser.add_argument("--preset", choices=["legacy", "paper"], default="legacy")
    parser.add_argument("--model", choices=["legacy", "paper", "resnet1d18"], default="legacy")
    parser.add_argument("--prior-path", type=Path)
    parser.add_argument("--prior-mode", choices=["raw", "centered"], default="raw",
                        help="Optional centered, row-normalized priors at the original mean row norm")
    parser.add_argument("--loss", choices=["bce", "paper"], default=None)
    parser.add_argument("--bce-positive-weight-power", type=float, default=0.0,
                        help="Opt-in train-fold BCE positive weighting, power in [0,1], capped at 3")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--gamma-pos", type=float, default=0.0)
    parser.add_argument("--gamma-neg", type=float, default=4.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Paper preset assumes 0.1; the paper does not specify the coefficient")
    parser.add_argument("--fusion-dim", type=int, default=128)
    parser.add_argument("--paper-revision", type=int, choices=[1, 2], default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--kv-stride", type=int, default=1,
                        help="DCI temporal K/V stride; >1 is a computational approximation")
    parser.add_argument("--fusion-stride", type=int, default=1)
    parser.add_argument("--fusion-gate-norm", choices=["none", "layernorm"], default="layernorm",
                        help="Parameter-free normalization of each pooled fusion gate descriptor")
    parser.add_argument("--dci-input-norm", choices=["none", "layernorm"], default="none",
                        help="Optional parameter-free channel normalization of both DCI inputs")
    parser.add_argument("--backbone-dropout", type=float, default=0.0)
    parser.add_argument("--dci-mode", choices=["full", "bypass"], default="full")
    parser.add_argument("--fusion-value-norm", choices=["none", "layernorm"], default="none")
    parser.add_argument("--morphology-residual-scale", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=["adamw", "adam"], default="adamw")
    parser.add_argument("--scheduler", choices=["step", "none", "warmup_cosine"], default="step")
    parser.add_argument("--schedule-epochs", type=int, default=None,
                        help="Fixed scheduler horizon, independent of this run's stopping epoch")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--warmup-start-factor", type=float, default=.01)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--selection-metric", choices=["macro_ap", "macro_auc"], default="macro_ap")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs" / "mssnet")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--early-stopping-patience", type=int, default=0,
                        help="Stop after N validation epochs without significant improvement; 0 disables")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.,
                        help="Minimum increase over the early-stopping reference score")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--base-dim", type=int, default=64, help="MSS-Net encoder width; must be even")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--exclude-norm-bias-from-weight-decay", action="store_true",
                        help="AdamW only: exclude bias, vectors, scalars and GRN parameters from decay")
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
