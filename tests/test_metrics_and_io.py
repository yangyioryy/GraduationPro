import json

import numpy as np
import pandas as pd

from dataloader import DEFAULT_LABELS
from inference import build_inference_parser, write_prediction_outputs
from utils.metrics import compute_multilabel_metrics


def test_metrics_tolerate_class_without_both_outcomes():
    targets = np.array([[1, 0, 0], [0, 1, 0]])
    probabilities = np.array([[0.8, 0.2, 0.1], [0.3, 0.7, 0.2]])
    metrics = compute_multilabel_metrics(targets, probabilities, labels=("a", "b", "c"))
    assert metrics["per_class"]["a"]["average_precision"] == 1.0
    assert metrics["per_class"]["c"]["average_precision"] is None
    assert metrics["macro_f1"] is not None


def test_prediction_writer_outputs_ids_targets_probabilities_and_metrics(tmp_path):
    targets = np.eye(5, dtype=np.float32)[:2]
    probabilities = np.full((2, 5), 0.4, dtype=np.float32)
    csv_path, json_path = write_prediction_outputs(
        tmp_path / "predictions", [123, 456], targets, probabilities, DEFAULT_LABELS
    )
    table = pd.read_csv(csv_path)
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert table.ecg_id.tolist() == [123, 456]
    assert "MI_probability" in table
    assert "STTC_prediction" in table
    assert summary["fold"] == 10
    assert summary["record_count"] == 2


def test_inference_defaults_to_small_batches_and_configurable_progress():
    parser = build_inference_parser()
    defaults = parser.parse_args([])
    assert defaults.batch_size == 1
    assert defaults.progress_every_batches == 10

    configured = parser.parse_args(
        ["--batch-size", "2", "--progress-every-batches", "5"]
    )
    assert configured.batch_size == 2
    assert configured.progress_every_batches == 5
