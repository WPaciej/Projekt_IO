import numpy as np
import pytest

from evaluation.dataset import EvaluationDataset
from evaluation.export import SUBMISSION_COLUMNS, export_csv
from evaluation.ground_truth import load_ground_truth, split_indices
from evaluation.hyperview_score import hyperview_score
from services.analysis_service import AnalysisService
from storage.database import SoilDatabase

NAMES = ["B", "Cu", "Zn", "Fe", "S", "Mn"]


def make_targets(n=50, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(1, 100, size=(n, 6))


def test_perfect_prediction_scores_zero():
    y = make_targets()

    result = hyperview_score(y[:10], y[:10], y[10:])

    assert result.final == 0.0


def test_baseline_prediction_scores_one():
    y = make_targets()
    y_train, y_eval = y[:40], y[40:]
    baseline = np.tile(y_train.mean(axis=0), (len(y_eval), 1))

    result = hyperview_score(y_eval, baseline, y_train)

    assert result.final == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in result.per_parameter.values())


def test_score_has_one_value_per_parameter():
    y = make_targets()

    result = hyperview_score(y[:10], y[:10] + 1, y[10:])

    assert list(result.per_parameter.keys()) == NAMES


def test_score_rejects_wrong_shape():
    y = make_targets()

    with pytest.raises(ValueError):
        hyperview_score(y[:10, :5], y[:10, :5], y[10:, :5])

    with pytest.raises(ValueError):
        hyperview_score(y[:10], y[:9], y[10:])


def test_score_rejects_zero_baseline_error():
    y_train = np.ones((5, 6))
    y_true = np.ones((3, 6))

    with pytest.raises(ValueError):
        hyperview_score(y_true, y_true, y_train)


def test_split_is_reproducible_disjoint_and_complete():
    train_a, eval_a = split_indices(100, 0.2, seed=7)
    train_b, eval_b = split_indices(100, 0.2, seed=7)

    assert list(train_a) == list(train_b)
    assert list(eval_a) == list(eval_b)
    assert len(eval_a) == 20
    assert set(train_a).isdisjoint(set(eval_a))
    assert sorted([*train_a, *eval_a]) == list(range(100))


def test_split_rejects_bad_arguments():
    with pytest.raises(ValueError):
        split_indices(1)

    with pytest.raises(ValueError):
        split_indices(10, test_fraction=1.5)


def test_load_ground_truth_uses_parameter_order_not_file_order(tmp_path):
    path = tmp_path / "gt.csv"
    path.write_text(
        "sample_index,Fe,Zn,B,Cu,S,Mn\n"
        "0,4,3,1,2,5,6\n"
        "1,40,30,10,20,50,60\n",
        encoding="utf-8",
    )

    indices, values = load_ground_truth(path)

    assert list(indices) == [0, 1]
    assert list(values[0]) == [1, 2, 3, 4, 5, 6]  # B, Cu, Zn, Fe, S, Mn
    assert list(values[1]) == [10, 20, 30, 40, 50, 60]


def test_load_ground_truth_rejects_missing_column(tmp_path):
    path = tmp_path / "gt.csv"
    path.write_text("sample_index,B,Cu\n0,1,2\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_ground_truth(path)


def test_export_csv_writes_columns_by_name(tmp_path):
    predictions = np.array([[1, 2, 3, 4, 5, 6]], dtype=float)  # B..Mn
    path = tmp_path / "out.csv"

    export_csv(path, predictions)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sample_index," + ",".join(SUBMISSION_COLUMNS)
    # kolejność Fe, Zn, B, Cu, S, Mn
    assert lines[1].split(",") == ["0", "4.0", "3.0", "1.0", "2.0", "5.0", "6.0"]


def test_export_csv_rejects_wrong_shape(tmp_path):
    with pytest.raises(ValueError):
        export_csv(tmp_path / "x.csv", np.zeros((2, 5)))

    with pytest.raises(ValueError):
        export_csv(tmp_path / "x.csv", np.zeros((2, 6)), sample_indices=[0])


def test_analysis_service_evaluates_dataset_and_saves_report(tmp_path):
    dataset_root = tmp_path / "HYPERVIEW2"
    sample_folder = dataset_root / "train" / "msi_satellite"
    sample_folder.mkdir(parents=True)

    sample_indices = [3, 5, 8, 13]
    labels = ["sample_index,B,Cu,Zn,Fe,S,Mn"]
    for position, sample_index in enumerate(sample_indices):
        data = np.full((4, 2, 2), position + 1, dtype=np.float32)
        mask = np.zeros_like(data, dtype=bool)
        np.savez(
            sample_folder / f"{sample_index:04d}.npz",
            data=data,
            mask=mask,
        )
        values = [position * 2 + parameter * 10 + 1 for parameter in range(6)]
        labels.append(f"{sample_index},{','.join(map(str, values))}")
    (dataset_root / "train_gt.csv").write_text(
        "\n".join(labels), encoding="utf-8"
    )

    dataset = EvaluationDataset(
        dataset_root,
        sensor="msi_satellite",
        test_fraction=0.25,
        seed=3,
    )

    assert len(dataset.images) == 1
    assert dataset.images[0].file_name == f"{dataset.sample_indices[0]:04d}.npz"
    assert len(dataset.y_train) == 3

    with SoilDatabase(":memory:") as database:
        service = AnalysisService(database=database)

        report = service.run_evaluation("Baseline Model", dataset)

        assert report.sample_count == 1
        assert report.algorithm_name == "Baseline Model"
        assert np.isfinite(report.hyperview_score)
        saved_reports = database.list_evaluation_reports()
        assert len(saved_reports) == 1
        assert saved_reports[0].id == report.id
        assert saved_reports[0].per_parameter_scores == report.per_parameter_scores
