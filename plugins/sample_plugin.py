import numpy as np

from domain.soil_parameters import SoilPrediction
from predictors.baseline import HYPERVIEW2_TRAIN_MEANS
from predictors.base import ISoilPredictor


class SamplePlugin(ISoilPredictor):
    """Image-dependent spectral heuristic; not calibrated for scientific use."""

    @property
    def name(self) -> str:
        return "Sample Plugin"

    def predict(self, image: np.ndarray) -> SoilPrediction:
        array = np.asarray(image, dtype=np.float64)
        if array.ndim != 3 or 0 in array.shape:
            raise ValueError(
                "Oczekiwano obrazu 3D (pasma, wysokość, szerokość)."
            )

        spectrum = np.asarray(
            [
                band[np.isfinite(band)].mean()
                for band in array
                if np.isfinite(band).any()
            ],
            dtype=np.float64,
        )
        if spectrum.size == 0:
            raise ValueError("Obraz nie zawiera żadnych skończonych wartości.")

        low, high = np.percentile(spectrum, (5, 95))
        if high <= low:
            features = np.full(6, 0.5)
        else:
            sampled_spectrum = np.interp(
                np.linspace(0, spectrum.size - 1, 6),
                np.arange(spectrum.size),
                spectrum,
            )
            features = np.clip((sampled_spectrum - low) / (high - low), 0, 1)

        estimates = np.asarray(HYPERVIEW2_TRAIN_MEANS) * (0.8 + 0.4 * features)
        return SoilPrediction.from_array(estimates)
