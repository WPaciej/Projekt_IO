from pathlib import Path
from typing import Optional, Union
import numpy as np

from domain.soil_parameters import SoilPrediction
from predictors.base import ISoilPredictor
from predictors.baseline import HYPERVIEW2_TRAIN_MEANS


class CustomMLPredictor(ISoilPredictor):
    """
    Szkielet własnego algorytmu ML zespołu (FR.3, FR.8).

    Status (Prototyp #1): przygotowany interfejs pod wczytanie wytrenowanego modelu
    (np. scikit-learn / LightGBM / PyTorch) ze ścieżki `weights_path`.
    Do momentu podłączenia wag modelu zwraca wektor referencyjnych średnich HYPERVIEW v2,
    aby umożliwić pełne testy integracyjne architektury i GUI.
    """

    def __init__(self, weights_path: Optional[Union[str, Path]] = None):
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self._model = None

    @property
    def name(self) -> str:
        return "Model własny zespołu"

    def predict(self, image: np.ndarray) -> SoilPrediction:
        if image is None:
            raise ValueError("Nie przekazano obrazu.")

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(
                f"Oczekiwano obrazu 3D (pasma, wysokość, szerokość), otrzymano: {arr.shape}."
            )

        # Prototyp #1: miejsce na ekstrakcję cech i wywołanie `self._model.predict(...)`.
        return SoilPrediction.from_array(HYPERVIEW2_TRAIN_MEANS)
