import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from domain.models import AnalysisResult, EvaluationReport, MultispectralImage
from domain.soil_parameters import SoilPrediction


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_format TEXT NOT NULL,
    source TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    band_count INTEGER NOT NULL,
    crs TEXT,
    loaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    steps_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analysis_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER,
    image_name TEXT NOT NULL,
    algorithm_name TEXT NOT NULL,
    boron_b REAL NOT NULL,
    copper_cu REAL NOT NULL,
    zinc_zn REAL NOT NULL,
    iron_fe REAL NOT NULL,
    sulfur_s REAL NOT NULL,
    manganese_mn REAL NOT NULL,
    pipeline_steps_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES images (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS evaluation_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    algorithm_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    hyperview_score REAL NOT NULL,
    per_parameter_scores_json TEXT NOT NULL,
    meets_criterion INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


class SoilDatabase:
    """
    Lokalna relacyjna baza danych SQLite dla aplikacji HyperviewSoil (Prototyp #1).

    Przechowuje:
    - metadane wczytanych zobrazowań (`images`),
    - zapisane konfiguracje potoku preprocessingu (`pipeline_configs`),
    - historię wyników analiz 6 parametrów gleby (`analysis_results`),
    - raporty ewaluacji HYPERVIEW score (`evaluation_reports`).
    """

    def __init__(self, db_path: Union[str, Path] = "data/hyperview_soil.db"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")

    def initialize(self) -> None:
        """Tworzy schemat bazy danych (wszystkie wymagane tabele), jeśli nie istnieją."""
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SoilDatabase":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # --- Zobrazowania ---

    def save_image_metadata(self, image: MultispectralImage) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO images (
                file_name, file_path, file_format, source,
                width, height, band_count, crs, loaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                image.file_name,
                image.file_path,
                image.file_format,
                image.source,
                image.width,
                image.height,
                image.band_count,
                image.crs,
                _utc_now_iso(),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def list_images(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM images ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    # --- Konfiguracje potoku preprocessingu ---

    def save_pipeline_config(
        self, name: str, steps: Sequence[Dict[str, Any]]
    ) -> int:
        now = _utc_now_iso()
        steps_json = json.dumps(list(steps), ensure_ascii=False)
        cursor = self._conn.execute(
            """
            INSERT INTO pipeline_configs (name, steps_json, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                steps_json = excluded.steps_json,
                created_at = excluded.created_at
            """,
            (name, steps_json, now),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id FROM pipeline_configs WHERE name = ?", (name,)
        ).fetchone()
        return int(row["id"]) if row else int(cursor.lastrowid)

    def get_pipeline_config(self, name: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM pipeline_configs WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "steps": json.loads(row["steps_json"]),
            "created_at": row["created_at"],
        }

    def list_pipeline_configs(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM pipeline_configs ORDER BY id DESC"
        ).fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "steps": json.loads(row["steps_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # --- Wyniki analiz gleby ---

    def save_analysis_result(self, result: AnalysisResult) -> int:
        pred = result.prediction
        cursor = self._conn.execute(
            """
            INSERT INTO analysis_results (
                image_id, image_name, algorithm_name,
                boron_b, copper_cu, zinc_zn, iron_fe, sulfur_s, manganese_mn,
                pipeline_steps_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.image_id,
                result.image_name,
                result.algorithm_name,
                pred.boron,
                pred.copper,
                pred.zinc,
                pred.iron,
                pred.sulfur,
                pred.manganese,
                json.dumps(result.pipeline_steps, ensure_ascii=False),
                result.created_at,
            ),
        )
        self._conn.commit()
        result.id = int(cursor.lastrowid)
        return result.id

    def list_analysis_results(self) -> List[AnalysisResult]:
        rows = self._conn.execute(
            "SELECT * FROM analysis_results ORDER BY id DESC"
        ).fetchall()
        results: List[AnalysisResult] = []
        for row in rows:
            results.append(
                AnalysisResult(
                    id=row["id"],
                    image_id=row["image_id"],
                    image_name=row["image_name"],
                    algorithm_name=row["algorithm_name"],
                    prediction=SoilPrediction(
                        boron=row["boron_b"],
                        copper=row["copper_cu"],
                        zinc=row["zinc_zn"],
                        iron=row["iron_fe"],
                        sulfur=row["sulfur_s"],
                        manganese=row["manganese_mn"],
                    ),
                    pipeline_steps=json.loads(row["pipeline_steps_json"]),
                    created_at=row["created_at"],
                )
            )
        return results

    # --- Raporty ewaluacji ---

    def save_evaluation_report(self, report: EvaluationReport) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO evaluation_reports (
                algorithm_name, dataset_name, sample_count,
                hyperview_score, per_parameter_scores_json,
                meets_criterion, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.algorithm_name,
                report.dataset_name,
                report.sample_count,
                report.hyperview_score,
                json.dumps(report.per_parameter_scores, ensure_ascii=False),
                1 if report.meets_criterion else 0,
                report.created_at,
            ),
        )
        self._conn.commit()
        report.id = int(cursor.lastrowid)
        return report.id

    def list_evaluation_reports(self) -> List[EvaluationReport]:
        rows = self._conn.execute(
            "SELECT * FROM evaluation_reports ORDER BY id DESC"
        ).fetchall()
        reports: List[EvaluationReport] = []
        for row in rows:
            reports.append(
                EvaluationReport(
                    id=row["id"],
                    algorithm_name=row["algorithm_name"],
                    dataset_name=row["dataset_name"],
                    sample_count=row["sample_count"],
                    hyperview_score=row["hyperview_score"],
                    per_parameter_scores=json.loads(
                        row["per_parameter_scores_json"]
                    ),
                    meets_criterion=bool(row["meets_criterion"]),
                    created_at=row["created_at"],
                )
            )
        return reports
