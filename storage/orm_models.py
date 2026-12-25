"""
ORM entities (SQLAlchemy 2.0) for the local HyperviewSoil database.

Table and column names are identical to the earlier raw-SQLite schema, so
database files created before the ORM migration can be opened unchanged.

    ImageRecord             -> images              (metadata of loaded images)
    PipelineConfigRecord    -> pipeline_configs    (saved preprocessing pipelines)
    AnalysisResultRecord    -> analysis_results    (history of analyses)
    EvaluationReportRecord  -> evaluation_reports  (HYPERVIEW score reports)

The domain classes (MultispectralImage, AnalysisResult, EvaluationReport)
stay independent of the database; SoilDatabase converts between them and
the entities below.
"""
from typing import List, Optional

from sqlalchemy import JSON, ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Common base class of all ORM entities."""


class ImageRecord(Base):
    __tablename__ = "images"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    file_name: Mapped[str]
    file_path: Mapped[str]
    file_format: Mapped[str]
    source: Mapped[str]
    width: Mapped[int]
    height: Mapped[int]
    band_count: Mapped[int]
    crs: Mapped[Optional[str]]
    loaded_at: Mapped[str]

    # one image can be the source of many analyses (the analyses are kept
    # when the image record is deleted: their image_id becomes NULL)
    results: Mapped[List["AnalysisResultRecord"]] = relationship(
        back_populates="image"
    )


class PipelineConfigRecord(Base):
    __tablename__ = "pipeline_configs"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    steps: Mapped[list] = mapped_column("steps_json", JSON)
    created_at: Mapped[str]


class AnalysisResultRecord(Base):
    __tablename__ = "analysis_results"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("images.id", ondelete="SET NULL")
    )
    image_name: Mapped[str]
    algorithm_name: Mapped[str]
    boron_b: Mapped[float]
    copper_cu: Mapped[float]
    zinc_zn: Mapped[float]
    iron_fe: Mapped[float]
    sulfur_s: Mapped[float]
    manganese_mn: Mapped[float]
    pipeline_steps: Mapped[list] = mapped_column("pipeline_steps_json", JSON)
    created_at: Mapped[str]

    image: Mapped[Optional["ImageRecord"]] = relationship(
        back_populates="results"
    )


class EvaluationReportRecord(Base):
    __tablename__ = "evaluation_reports"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    algorithm_name: Mapped[str]
    dataset_name: Mapped[str]
    sample_count: Mapped[int]
    hyperview_score: Mapped[float]
    per_parameter_scores: Mapped[dict] = mapped_column(
        "per_parameter_scores_json", JSON
    )
    meets_criterion: Mapped[bool]
    created_at: Mapped[str]