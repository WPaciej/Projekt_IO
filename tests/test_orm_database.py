import sqlite3

import numpy as np
import pytest

from domain.models import AnalysisResult
from domain.soil_parameters import SoilPrediction
from storage.database import DatabaseError, SoilDatabase
from storage.orm_models import Base

# schemat sprzed migracji na ORM (surowy SQLite)
LEGACY_SCHEMA = """
CREATE TABLE images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL, file_path TEXT NOT NULL, file_format TEXT NOT NULL,
    source TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    band_count INTEGER NOT NULL, crs TEXT, loaded_at TEXT NOT NULL
);
CREATE TABLE pipeline_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE, steps_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER, image_name TEXT NOT NULL, algorithm_name TEXT NOT NULL,
    boron_b REAL NOT NULL, copper_cu REAL NOT NULL, zinc_zn REAL NOT NULL,
    iron_fe REAL NOT NULL, sulfur_s REAL NOT NULL, manganese_mn REAL NOT NULL,
    pipeline_steps_json TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES images (id) ON DELETE SET NULL
);
CREATE TABLE evaluation_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    algorithm_name TEXT NOT NULL, dataset_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL, hyperview_score REAL NOT NULL,
    per_parameter_scores_json TEXT NOT NULL, meets_criterion INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


@pytest.fixture
def db():
    with SoilDatabase(":memory:") as database:
        yield database


def test_entities_map_the_expected_tables():
    assert set(Base.metadata.tables) == {
        "images",
        "pipeline_configs",
        "analysis_results",
        "evaluation_reports",
    }


def test_database_created_before_orm_can_be_opened(tmp_path):
    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.executescript(LEGACY_SCHEMA)
    connection.execute(
        "INSERT INTO pipeline_configs (name, steps_json, created_at) VALUES (?, ?, ?)",
        ("legacy", '[{"name": "normalization", "enabled": true}]', "2026-12-01T10:00:00+00:00"),
    )
    connection.commit()
    connection.close()

    with SoilDatabase(path) as database:
        configs = database.list_pipeline_configs()

    assert [c["name"] for c in configs] == ["legacy"]
    assert configs[0]["steps"] == [{"name": "normalization", "enabled": True}]


def test_data_survives_closing_and_reopening(tmp_path):
    path = tmp_path / "nested" / "soil.db"   # folder jest tworzony automatycznie

    with SoilDatabase(path) as database:
        database.save_pipeline_config("saved", [{"name": "normalization", "enabled": True}])

    with SoilDatabase(path) as database:
        assert [c["name"] for c in database.list_pipeline_configs()] == ["saved"]


def test_non_ascii_text_round_trips(db):
    config_id = db.save_pipeline_config(
        "Konfiguracja żółta", [{"name": "ćwiczenie", "enabled": True}]
    )

    config = db.get_pipeline_config_by_id(config_id)

    assert config["name"] == "Konfiguracja żółta"
    assert config["steps"] == [{"name": "ćwiczenie", "enabled": True}]


def test_saving_config_with_same_name_overwrites_its_steps(db):
    first = db.save_pipeline_config("x", [])
    second = db.save_pipeline_config("x", [{"name": "a", "enabled": False}])

    assert first == second
    assert len(db.list_pipeline_configs()) == 1
    assert db.get_pipeline_config("x")["steps"] == [{"name": "a", "enabled": False}]


def test_ids_are_not_reused_after_delete(db):
    first = db.save_pipeline_config("a", [])
    db.delete_pipeline_config(first)

    second = db.save_pipeline_config("b", [])

    assert second > first


def test_foreign_key_violation_is_reported_as_database_error(db):
    result = AnalysisResult(
        image_name="x.npz",
        algorithm_name="Baseline Model",
        prediction=SoilPrediction(1, 2, 3, 4, 5, 6),
        pipeline_steps=[],
        image_id=999,   # taki obraz nie istnieje
    )

    with pytest.raises(DatabaseError):
        db.save_analysis_result(result)


def test_closed_database_refuses_further_use():
    database = SoilDatabase(":memory:")
    database.initialize()
    database.close()

    with pytest.raises(DatabaseError):
        database.list_images()