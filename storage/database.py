import functools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import URL
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from domain.models import AnalysisResult, EvaluationReport, MultispectralImage
from domain.soil_parameters import SoilPrediction
from storage.orm_models import (
    AnalysisResultRecord,
    Base,
    EvaluationReportRecord,
    ImageRecord,
    PipelineConfigRecord,
)


class DatabaseError(Exception):
    """Any failure of the local database (the GUI catches only this type)."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _enable_foreign_keys(dbapi_connection, connection_record) -> None:
    # SQLite ignores foreign keys unless this is switched on for each connection.
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def _translate_errors(method):
    """Turns SQLAlchemy errors into DatabaseError (ValueError passes through)."""

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        try:
            return method(*args, **kwargs)
        except SQLAlchemyError as exc:
            raise DatabaseError(str(exc)) from exc

    return wrapper


# --- entity -> dict / domain object ---

def _image_to_dict(record: ImageRecord) -> Dict[str, Any]:
    return {
        "id": record.id,
        "file_name": record.file_name,
        "file_path": record.file_path,
        "file_format": record.file_format,
        "source": record.source,
        "width": record.width,
        "height": record.height,
        "band_count": record.band_count,
        "crs": record.crs,
        "loaded_at": record.loaded_at,
    }


def _pipeline_config_to_dict(record: PipelineConfigRecord) -> Dict[str, Any]:
    return {
        "id": record.id,
        "name": record.name,
        "steps": list(record.steps),
        "created_at": record.created_at,
    }


def _to_analysis_result(record: AnalysisResultRecord) -> AnalysisResult:
    return AnalysisResult(
        id=record.id,
        image_id=record.image_id,
        image_name=record.image_name,
        algorithm_name=record.algorithm_name,
        prediction=SoilPrediction(
            boron=record.boron_b,
            copper=record.copper_cu,
            zinc=record.zinc_zn,
            iron=record.iron_fe,
            sulfur=record.sulfur_s,
            manganese=record.manganese_mn,
        ),
        pipeline_steps=list(record.pipeline_steps),
        created_at=record.created_at,
    )


def _to_evaluation_report(record: EvaluationReportRecord) -> EvaluationReport:
    return EvaluationReport(
        id=record.id,
        algorithm_name=record.algorithm_name,
        dataset_name=record.dataset_name,
        sample_count=record.sample_count,
        hyperview_score=record.hyperview_score,
        per_parameter_scores=dict(record.per_parameter_scores),
        meets_criterion=bool(record.meets_criterion),
        created_at=record.created_at,
    )


class SoilDatabase:
    """
    Local SQLite database of the HyperviewSoil application, accessed through
    the SQLAlchemy ORM (entities in storage/orm_models.py).

    It stores:
    - metadata of loaded images (`images`),
    - saved preprocessing pipeline configurations (`pipeline_configs`),
    - the history of soil analyses (`analysis_results`),
    - HYPERVIEW score evaluation reports (`evaluation_reports`).

    The public methods are the same as before the ORM migration, so the rest
    of the application did not change. Database failures are raised as
    DatabaseError.
    """

    def __init__(self, db_path: Union[str, Path] = "data/hyperview_soil.db"):
        self.db_path = str(db_path)

        if self.db_path == ":memory:":
            url: Union[str, URL] = "sqlite://"
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            url = URL.create("sqlite", database=self.db_path)

        self._engine = create_engine(url, json_serializer=_dump_json)
        event.listen(self._engine, "connect", _enable_foreign_keys)
        self._session_factory = sessionmaker(
            bind=self._engine, expire_on_commit=False
        )

    @_translate_errors
    def initialize(self) -> None:
        """Creates the missing tables (existing ones are left untouched)."""
        Base.metadata.create_all(self._require_engine())

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None

    def __enter__(self) -> "SoilDatabase":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _require_engine(self):
        if self._engine is None:
            raise DatabaseError("The database is closed.")
        return self._engine

    def _session(self):
        self._require_engine()
        return self._session_factory()

    # --- Images ---

    @_translate_errors
    def save_image_metadata(self, image: MultispectralImage) -> int:
        record = ImageRecord(
            file_name=image.file_name,
            file_path=image.file_path,
            file_format=image.file_format,
            source=image.source,
            width=image.width,
            height=image.height,
            band_count=image.band_count,
            crs=image.crs,
            loaded_at=_utc_now_iso(),
        )
        with self._session() as session:
            session.add(record)
            session.commit()
            return int(record.id)

    @_translate_errors
    def list_images(self) -> List[Dict[str, Any]]:
        with self._session() as session:
            records = session.scalars(
                select(ImageRecord).order_by(ImageRecord.id.desc())
            ).all()
            return [_image_to_dict(record) for record in records]

    @_translate_errors
    def get_image(self, image_id: int) -> Optional[Dict[str, Any]]:
        with self._session() as session:
            record = session.get(ImageRecord, image_id)
            return _image_to_dict(record) if record is not None else None

    @_translate_errors
    def delete_image(self, image_id: int) -> bool:
        """Deletes the image metadata; saved analyses stay (their image_id becomes NULL)."""
        return self._delete(ImageRecord, image_id)

    # --- Preprocessing pipeline configurations ---

    @_translate_errors
    def save_pipeline_config(
        self, name: str, steps: Sequence[Dict[str, Any]]
    ) -> int:
        """Creates the configuration, or overwrites the steps of the one with this name."""
        with self._session() as session:
            record = session.scalars(
                select(PipelineConfigRecord).where(
                    PipelineConfigRecord.name == name
                )
            ).first()

            if record is None:
                record = PipelineConfigRecord(
                    name=name, steps=list(steps), created_at=_utc_now_iso()
                )
                session.add(record)
            else:
                record.steps = list(steps)
                record.created_at = _utc_now_iso()

            session.commit()
            return int(record.id)

    @_translate_errors
    def get_pipeline_config(self, name: str) -> Optional[Dict[str, Any]]:
        with self._session() as session:
            record = session.scalars(
                select(PipelineConfigRecord).where(
                    PipelineConfigRecord.name == name
                )
            ).first()
            return _pipeline_config_to_dict(record) if record is not None else None

    @_translate_errors
    def get_pipeline_config_by_id(self, config_id: int) -> Optional[Dict[str, Any]]:
        with self._session() as session:
            record = session.get(PipelineConfigRecord, config_id)
            return _pipeline_config_to_dict(record) if record is not None else None

    @_translate_errors
    def update_pipeline_config(
        self,
        config_id: int,
        name: Optional[str] = None,
        steps: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> bool:
        """
        Changes the name and/or the steps. An omitted argument stays unchanged.
        Returns False when the configuration does not exist; raises ValueError
        when the name is empty or already used by another configuration.
        """
        with self._session() as session:
            record = session.get(PipelineConfigRecord, config_id)
            if record is None:
                return False

            new_name = record.name if name is None else name.strip()
            if not new_name:
                raise ValueError("Pipeline config name must not be empty.")

            record.name = new_name
            if steps is not None:
                record.steps = list(steps)

            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                raise ValueError(
                    f"Pipeline config named '{new_name}' already exists."
                ) from exc
            return True

    @_translate_errors
    def delete_pipeline_config(self, config_id: int) -> bool:
        return self._delete(PipelineConfigRecord, config_id)

    @_translate_errors
    def list_pipeline_configs(self) -> List[Dict[str, Any]]:
        with self._session() as session:
            records = session.scalars(
                select(PipelineConfigRecord).order_by(PipelineConfigRecord.id.desc())
            ).all()
            return [_pipeline_config_to_dict(record) for record in records]

    # --- Soil analysis results ---

    @_translate_errors
    def save_analysis_result(self, result: AnalysisResult) -> int:
        prediction = result.prediction
        record = AnalysisResultRecord(
            image_id=result.image_id,
            image_name=result.image_name,
            algorithm_name=result.algorithm_name,
            boron_b=prediction.boron,
            copper_cu=prediction.copper,
            zinc_zn=prediction.zinc,
            iron_fe=prediction.iron,
            sulfur_s=prediction.sulfur,
            manganese_mn=prediction.manganese,
            pipeline_steps=list(result.pipeline_steps),
            created_at=result.created_at,
        )
        with self._session() as session:
            session.add(record)
            session.commit()
            result.id = int(record.id)
            return result.id

    @_translate_errors
    def list_analysis_results(self) -> List[AnalysisResult]:
        with self._session() as session:
            records = session.scalars(
                select(AnalysisResultRecord).order_by(AnalysisResultRecord.id.desc())
            ).all()
            return [_to_analysis_result(record) for record in records]

    @_translate_errors
    def get_analysis_result(self, result_id: int) -> Optional[AnalysisResult]:
        with self._session() as session:
            record = session.get(AnalysisResultRecord, result_id)
            return _to_analysis_result(record) if record is not None else None

    @_translate_errors
    def delete_analysis_result(self, result_id: int) -> bool:
        return self._delete(AnalysisResultRecord, result_id)

    # --- Evaluation reports ---

    @_translate_errors
    def save_evaluation_report(self, report: EvaluationReport) -> int:
        record = EvaluationReportRecord(
            algorithm_name=report.algorithm_name,
            dataset_name=report.dataset_name,
            sample_count=report.sample_count,
            hyperview_score=report.hyperview_score,
            per_parameter_scores=dict(report.per_parameter_scores),
            meets_criterion=bool(report.meets_criterion),
            created_at=report.created_at,
        )
        with self._session() as session:
            session.add(record)
            session.commit()
            report.id = int(record.id)
            return report.id

    @_translate_errors
    def list_evaluation_reports(self) -> List[EvaluationReport]:
        with self._session() as session:
            records = session.scalars(
                select(EvaluationReportRecord).order_by(
                    EvaluationReportRecord.id.desc()
                )
            ).all()
            return [_to_evaluation_report(record) for record in records]

    @_translate_errors
    def get_evaluation_report(self, report_id: int) -> Optional[EvaluationReport]:
        with self._session() as session:
            record = session.get(EvaluationReportRecord, report_id)
            return _to_evaluation_report(record) if record is not None else None

    @_translate_errors
    def delete_evaluation_report(self, report_id: int) -> bool:
        return self._delete(EvaluationReportRecord, report_id)

    # --- Shared ---

    def _delete(self, entity, row_id: int) -> bool:
        with self._session() as session:
            record = session.get(entity, row_id)
            if record is None:
                return False
            session.delete(record)
            session.commit()
            return True