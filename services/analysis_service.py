from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from domain.models import AnalysisResult, EvaluationReport, MultispectralImage
from evaluation.dataset import EvaluationDataset
from evaluation.evaluator import ModelEvaluator
from predictors.registry import PredictorRegistry, create_default_registry
from preprocessing.pipeline import PreprocessingPipeline
from storage.csv_exporter import CsvExporter
from storage.database import SoilDatabase
from storage.image_loader import ImageLoader


class AnalysisService:
    """
    Fasada warstwy aplikacyjnej spinająca główne moduły systemu bez zależności od GUI:
    - wczytywanie zobrazowań (`ImageLoader`),
    - elastyczny preprocessing (`PreprocessingPipeline`),
    - wybór algorytmu z rejestru wtyczek (`PredictorRegistry`),
    - zapis metadanych i wyników w bazie SQLite (`SoilDatabase`),
    - eksport wyniku do pliku CSV (`CsvExporter`).
    """

    def __init__(
        self,
        database: Optional[SoilDatabase] = None,
        registry: Optional[PredictorRegistry] = None,
        image_loader: Optional[ImageLoader] = None,
        pipeline: Optional[PreprocessingPipeline] = None,
    ):
        self.database = database
        self.registry = registry if registry is not None else create_default_registry()
        self.image_loader = image_loader if image_loader is not None else ImageLoader()
        self.pipeline = pipeline if pipeline is not None else PreprocessingPipeline()

    def load_image(self, file_path: Union[str, Path]) -> Tuple[MultispectralImage, Optional[int]]:
        image = self.image_loader.load(file_path)
        image_id = None
        if self.database is not None:
            image_id = self.database.save_image_metadata(image)
        return image, image_id

    def run_analysis(
        self,
        image: MultispectralImage,
        algorithm_name: str,
        image_id: Optional[int] = None,
    ) -> Tuple[AnalysisResult, Dict[str, Any]]:
        predictor = self.registry.get(algorithm_name)
        pipeline_output = self.pipeline.process(
            image.data,
            band_mapping=image.band_mapping,
            soil_mask=image.soil_mask,
        )

        if "cloud_mask" in pipeline_output:
            image.cloud_mask = pipeline_output["cloud_mask"]

        prediction = predictor.predict(pipeline_output["image"])
        result = AnalysisResult(
            image_name=image.file_name,
            algorithm_name=predictor.name,
            prediction=prediction,
            pipeline_steps=pipeline_output["executed_steps"],
            image_id=image_id,
        )

        if self.database is not None:
            self.database.save_analysis_result(result)

        return result, pipeline_output

    def run_evaluation(
        self,
        algorithm_name: str,
        dataset: EvaluationDataset,
    ) -> EvaluationReport:
        """Evaluates a registered predictor and persists its report when configured."""
        predictor = self.registry.get(algorithm_name)
        evaluator = ModelEvaluator(
            baseline_means=dataset.y_train.mean(axis=0),
            pipeline=self.pipeline,
        )
        report = evaluator.evaluate(
            predictor,
            images=dataset.images,
            y_true=dataset.y_true,
            dataset_name=dataset.name,
        )

        if self.database is not None:
            self.database.save_evaluation_report(report)

        return report

    @staticmethod
    def export_result_to_csv(
        result: AnalysisResult, output_path: Union[str, Path]
    ) -> Path:
        return CsvExporter.export_analysis_result(result, output_path)