import numpy as np
import pytest

from domain.models import AnalysisResult, EvaluationReport, MultispectralImage
from domain.soil_parameters import SoilPrediction
from storage.database import SoilDatabase

STEPS = [
    {"name": "normalization", "enabled": True},
    {"name": "feature_extraction", "enabled": True},
]


@pytest.fixture
def db():
    with SoilDatabase(":memory:") as database:
        yield database


def make_image(name="field_0001.npz"):
    return MultispectralImage(
        file_name=name,
        file_path=f"data/{name}",
        data=np.zeros((4, 2, 2)),
        width=2,
        height=2,
        band_count=4,
    )


def make_result(image_id=None, name="field_0001.npz"):
    return AnalysisResult(
        image_name=name,
        algorithm_name="Baseline Model",
        prediction=SoilPrediction(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        pipeline_steps=["normalization", "feature_extraction"],
        image_id=image_id,
    )


def make_report():
    return EvaluationReport(
        algorithm_name="Baseline Model",
        dataset_name="eval 20%",
        sample_count=377,
        hyperview_score=1.0,
        per_parameter_scores={"B": 1.0, "Cu": 1.0},
        meets_criterion=False,
    )


# --- images ---

def test_image_get_list_delete(db):
    image_id = db.save_image_metadata(make_image())

    assert db.get_image(image_id)["file_name"] == "field_0001.npz"
    assert len(db.list_images()) == 1

    assert db.delete_image(image_id) is True
    assert db.get_image(image_id) is None
    assert db.list_images() == []


def test_image_missing_returns_none_and_false(db):
    assert db.get_image(999) is None
    assert db.delete_image(999) is False


def test_deleting_image_keeps_analysis_result(db):
    image_id = db.save_image_metadata(make_image())
    result_id = db.save_analysis_result(make_result(image_id=image_id))

    db.delete_image(image_id)

    kept = db.get_analysis_result(result_id)
    assert kept is not None
    assert kept.image_id is None


# --- pipeline configs ---

def test_pipeline_config_get_by_id(db):
    config_id = db.save_pipeline_config("default", STEPS)

    config = db.get_pipeline_config_by_id(config_id)

    assert config["name"] == "default"
    assert config["steps"] == STEPS
    assert db.get_pipeline_config_by_id(999) is None


def test_pipeline_config_update_name_and_steps(db):
    config_id = db.save_pipeline_config("default", STEPS)
    new_steps = [{"name": "normalization", "enabled": False}]

    assert db.update_pipeline_config(config_id, name="fast", steps=new_steps)

    config = db.get_pipeline_config_by_id(config_id)
    assert config["name"] == "fast"
    assert config["steps"] == new_steps


def test_pipeline_config_update_only_steps_keeps_name(db):
    config_id = db.save_pipeline_config("default", STEPS)

    db.update_pipeline_config(config_id, steps=[])

    config = db.get_pipeline_config_by_id(config_id)
    assert config["name"] == "default"
    assert config["steps"] == []


def test_pipeline_config_update_rejects_duplicate_name(db):
    db.save_pipeline_config("first", STEPS)
    second_id = db.save_pipeline_config("second", STEPS)

    with pytest.raises(ValueError):
        db.update_pipeline_config(second_id, name="first")

    # po błędzie baza nadal działa, a nazwa się nie zmieniła
    assert db.get_pipeline_config_by_id(second_id)["name"] == "second"


def test_pipeline_config_update_rejects_empty_name(db):
    config_id = db.save_pipeline_config("default", STEPS)

    with pytest.raises(ValueError):
        db.update_pipeline_config(config_id, name="   ")


def test_pipeline_config_update_missing_returns_false(db):
    assert db.update_pipeline_config(999, name="x") is False


def test_pipeline_config_delete(db):
    config_id = db.save_pipeline_config("default", STEPS)

    assert db.delete_pipeline_config(config_id) is True
    assert db.list_pipeline_configs() == []
    assert db.delete_pipeline_config(config_id) is False


# --- analysis results ---

def test_analysis_result_get_roundtrip(db):
    result_id = db.save_analysis_result(make_result())

    loaded = db.get_analysis_result(result_id)

    assert loaded.id == result_id
    assert loaded.prediction == SoilPrediction(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert loaded.pipeline_steps == ["normalization", "feature_extraction"]
    assert db.get_analysis_result(999) is None


def test_analysis_result_delete(db):
    first = db.save_analysis_result(make_result())
    second = db.save_analysis_result(make_result(name="field_0002.npz"))

    assert db.delete_analysis_result(first) is True

    remaining = db.list_analysis_results()
    assert [r.id for r in remaining] == [second]
    assert db.delete_analysis_result(first) is False


# --- evaluation reports ---

def test_evaluation_report_get_roundtrip(db):
    report_id = db.save_evaluation_report(make_report())

    loaded = db.get_evaluation_report(report_id)

    assert loaded.hyperview_score == 1.0
    assert loaded.meets_criterion is False
    assert loaded.per_parameter_scores == {"B": 1.0, "Cu": 1.0}
    assert db.get_evaluation_report(999) is None


def test_evaluation_report_delete(db):
    report_id = db.save_evaluation_report(make_report())

    assert db.delete_evaluation_report(report_id) is True
    assert db.list_evaluation_reports() == []
    assert db.delete_evaluation_report(report_id) is False
