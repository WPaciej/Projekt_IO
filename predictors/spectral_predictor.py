from typing import Optional
import numpy as np

from domain.soil_parameters import SoilPrediction
from predictors.base import ISoilPredictor
from predictors.baseline import HYPERVIEW2_TRAIN_MEANS


class SpectralIndicesPredictor(ISoilPredictor):
    """
    Szkielet algorytmu opartego o wskaźniki spektralne (FR.3).

    Status (Prototyp #1): klasa realizuje kontrakt `ISoilPredictor` i wyznacza
    podstawowe statystyki pasm wejściowych, zwracając poprawny wektor 6 parametrów
    w kolejności HYPERVIEW v2 (B, Cu, Zn, Fe, S, Mn). Docelowa kalibracja
    współczynników regresji na zbiorze HYPERVIEW2 zostanie podłączona w kolejnym etapie.
    """

    def __init__(self, reference_means=None):
        self._reference_means = np.asarray(
            reference_means if reference_means is not None else HYPERVIEW2_TRAIN_MEANS,
            dtype=np.float64,
        )

    @property
    def name(self) -> str:
        return "Wskaźniki spektralne"

    def predict(self, image: np.ndarray) -> SoilPrediction:
        if image is None:
            raise ValueError("Nie przekazano obrazu.")

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(
                f"Oczekiwano obrazu 3D (pasma, wysokość, szerokość), otrzymano: {arr.shape}."
            )

        # Prototyp #1: weryfikacja wejścia i zwrócenie referencyjnego wektora 6 parametrów.
        # W docelowej wersji wektor cech ze wskaźników NDVI/NDWI trafi do wytrenowanego regresora.
        _band_means = np.nanmean(arr, axis=(1, 2))
        if not np.all(np.isfinite(np.nan_to_num(_band_means))):
            raise ValueError("Obraz wejściowy zawiera nieprawidłowe wartości.")

        return SoilPrediction.from_array(self._reference_means)
