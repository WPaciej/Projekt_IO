import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union
import numpy as np

from domain.models import EvaluationReport, MultispectralImage
from domain.soil_parameters import SOIL_PARAMETER_NAMES
from predictors.base import ISoilPredictor
from predictors.baseline import HYPERVIEW2_TRAIN_MEANS
from preprocessing.pipeline import PreprocessingPipeline


def compute_hyperview_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_means: Sequence[float] = HYPERVIEW2_TRAIN_MEANS,
) -> Tuple[float, Dict[str, float]]:
    """
    Oblicza metrykę HYPERVIEW score zgodnie ze specyfikacją wyzwania HYPERVIEW v2
    (`starter_pack.py`, FR.7, FR.8).

    Dla każdego z 6 parametrów (B, Cu, Zn, Fe, S, Mn):
        score_j = MSE(y_true_j, y_pred_j) / MSE(y_true_j, baseline_mean_j)
    Wynik końcowy to średnia arytmetyczna z 6 wartości `score_j`.
    Wartość < 1.0 oznacza algorytm lepszy od trywialnego modelu bazowego (FR.8).
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    base_arr = np.asarray(baseline_means, dtype=np.float64)

    if y_true_arr.ndim != 2 or y_true_arr.shape[1] != 6:
        raise ValueError(
            f"Oczekiwano macierzy y_true o kształcie (N, 6), otrzymano: {y_true_arr.shape}."
        )
    if y_pred_arr.shape != y_true_arr.shape:
        raise ValueError(
            f"Kształt y_pred {y_pred_arr.shape} nie zgadza się z y_true {y_true_arr.shape}."
        )
    if base_arr.shape != (6,):
        raise ValueError("Wektor średnich modelu bazowego musi mieć długość 6.")

    baseline_preds = np.broadcast_to(base_arr, y_true_arr.shape)
    baseline_mse = np.mean((y_true_arr - baseline_preds) ** 2, axis=0)

    if np.any(baseline_mse == 0):
        raise ValueError(
            "MSE modelu bazowego wynosi 0 dla co najmniej jednego parametru — "
            "nie można obliczyć ilorazu HYPERVIEW score."
        )

    model_mse = np.mean((y_true_arr - y_pred_arr) ** 2, axis=0)
    per_param_array = model_mse / baseline_mse
    final_score = float(np.mean(per_param_array))

    per_param_dict = {
        name: float(score)
        for name, score in zip(SOIL_PARAMETER_NAMES, per_param_array)
    }

    return final_score, per_param_dict


class ModelEvaluator:
    """
    Moduł ewaluacji jakości algorytmów estymacji (FR.7, FR.8).
    """

    def __init__(
        self,
        baseline_means: Sequence[float] = HYPERVIEW2_TRAIN_MEANS,
        pipeline: Optional[PreprocessingPipeline] = None,
    ):
        self.baseline_means = np.asarray(baseline_means, dtype=np.float64)
        self.pipeline = pipeline

    def evaluate(
        self,
        predictor: ISoilPredictor,
        images: Sequence[Union[np.ndarray, MultispectralImage]],
        y_true: np.ndarray,
        dataset_name: str = "HYPERVIEW2 test subset",
        band_mapping: Optional[Dict[str, int]] = None,
    ) -> EvaluationReport:
        if len(images) == 0:
            raise ValueError("Podzbiór testowy nie może być pusty.")

        predictions = []
        for image in images:
            if isinstance(image, MultispectralImage):
                tensor = image.data
                sample_band_mapping = image.band_mapping or band_mapping
                soil_mask = image.soil_mask
            else:
                tensor = image
                sample_band_mapping = band_mapping
                soil_mask = None

            if self.pipeline is not None:
                tensor = self.pipeline.process(
                    tensor,
                    band_mapping=sample_band_mapping,
                    soil_mask=soil_mask,
                )["image"]
            pred = predictor.predict(tensor)
            predictions.append(pred.to_array())

        y_pred = np.asarray(predictions, dtype=np.float64)
        final_score, per_param = compute_hyperview_score(
            y_true=y_true,
            y_pred=y_pred,
            baseline_means=self.baseline_means,
        )

        return EvaluationReport(
            algorithm_name=predictor.name,
            dataset_name=dataset_name,
            sample_count=len(images),
            hyperview_score=final_score,
            per_parameter_scores=per_param,
            meets_criterion=final_score < 1.0,
        )

    @staticmethod
    def save_report(
        report: EvaluationReport, output_path: Union[str, Path]
    ) -> Path:
        """Zapisuje raport ewaluacji w formacie JSON na dysku (FR.7)."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "algorithm_name": report.algorithm_name,
            "dataset_name": report.dataset_name,
            "sample_count": report.sample_count,
            "hyperview_score": report.hyperview_score,
            "meets_criterion": report.meets_criterion,
            "per_parameter_scores": report.per_parameter_scores,
            "created_at": report.created_at,
        }

        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path
