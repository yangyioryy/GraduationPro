import numpy as np
import pandas as pd

from dataloader import DEFAULT_LABELS, PTBXLDataset, aggregate_diagnostic_labels, create_dataloaders


def _write_fake_ptbxl(root):
    (root / "records500" / "00000").mkdir(parents=True)
    database = pd.DataFrame(
        [
            {"ecg_id": 1, "patient_id": 11, "strat_fold": 1, "filename_hr": "records500/00000/1_hr", "scp_codes": "{'NORM': 100.0}"},
            {"ecg_id": 9, "patient_id": 19, "strat_fold": 9, "filename_hr": "records500/00000/9_hr", "scp_codes": "{'IMI': 100.0}"},
            {"ecg_id": 10, "patient_id": 20, "strat_fold": 10, "filename_hr": "records500/00000/10_hr", "scp_codes": "{'NST_': 100.0}"},
            {"ecg_id": 11, "patient_id": 21, "strat_fold": 3, "filename_hr": "records500/00000/11_hr", "scp_codes": "{'UNKNOWN': 100.0}"},
        ]
    )
    database.to_csv(root / "ptbxl_database.csv", index=False)
    statements = pd.DataFrame(
        [
            {"code": "NORM", "diagnostic": 1, "diagnostic_class": "NORM"},
            {"code": "IMI", "diagnostic": 1, "diagnostic_class": "MI"},
            {"code": "NST_", "diagnostic": 1, "diagnostic_class": "STTC"},
            {"code": "RHY", "diagnostic": 0, "diagnostic_class": "NORM"},
        ]
    ).set_index("code")
    statements.to_csv(root / "scp_statements.csv")


def test_label_mapping_ignores_unknown_and_non_diagnostic():
    statements = pd.DataFrame(
        [
            {"diagnostic": 1, "diagnostic_class": "MI"},
            {"diagnostic": 1, "diagnostic_class": "STTC"},
            {"diagnostic": 0, "diagnostic_class": "NORM"},
        ],
        index=["IMI", "NST_", "RHY"],
    )
    result = aggregate_diagnostic_labels("{'IMI': 1, 'NST_': 2, 'RHY': 3, 'BAD': 4}", statements)
    assert result.tolist() == [0, 1, 1, 0, 0]
    assert aggregate_diagnostic_labels("not a dict", statements).shape == (len(DEFAULT_LABELS),)


def test_official_folds_and_supported_label_filter(tmp_path):
    _write_fake_ptbxl(tmp_path)
    train, valid, test = create_dataloaders(
        tmp_path, batch_size=1, samples=64, max_train_records=1, max_valid_records=1, max_test_records=1
    )
    assert [int(train.dataset.metadata.iloc[0].ecg_id)] == [1]
    assert [int(valid.dataset.metadata.iloc[0].ecg_id)] == [9]
    assert [int(test.dataset.metadata.iloc[0].ecg_id)] == [10]
    assert train.dataset.metadata.iloc[0].target.tolist() == [1, 0, 0, 0, 0]


def test_dataset_signal_shape_normalization_and_eval_crop(tmp_path, monkeypatch):
    import wfdb

    metadata = pd.DataFrame(
        [{"ecg_id": 7, "record_path": str(tmp_path / "fake"), "target": np.array([1, 0, 0, 0, 0], dtype=np.float32)}]
    )
    signal = np.arange(120 * 12, dtype=np.float32).reshape(120, 12)
    monkeypatch.setattr(wfdb, "rdsamp", lambda _: (signal.copy(), {}))
    dataset = PTBXLDataset(metadata, samples=64, mode="valid")
    inputs, target, record_id = dataset[0]
    assert inputs.shape == (12, 64)
    assert target.shape == (5,)
    assert record_id == 7
    assert np.isfinite(inputs.numpy()).all()
    assert abs(float(inputs[0].mean())) < 1e-5
