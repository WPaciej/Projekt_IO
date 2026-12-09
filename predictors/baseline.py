import csv
from pathlib import Path
from typing import Optional, Sequence, Union
import numpy as np

from predictors.base import ISoilPredictor
from domain.soil_parameters import SOIL_PARAMETER_NAMES, SoilPrediction


# Średnie wartości 6 parametrów gleby obliczone ze zbioru treningowego HYPERVIEW v2
# (HYPERVIEW2/train_gt.csv, N = 1876 próbek) w kolejności: B, Cu, Zn, Fe, S, Mn.
HYPERVIEW2_TRAIN_MEANS = (
    0.853838,    # B  (bor)
    2.587100,    # Cu (miedź)
    4.849147,    # Zn (cynk)
    216.308955,  # Fe (żelazo)
    26.473431,   # S  (siarka)
    89.394563,   # Mn (mangan)
)


class BaselinePredictor(ISoilPredictor):
    """
    Trywialny model bazowy odniesienia (FR.3, FR.8).
    Zwraca stały wektor średnich wartości 6 parametrów gleby ze zbioru treningowego HYPERVIEW v2.
    """

    def __init__(self, values: Optional[Sequence[float]] = None):
        if values is None:
            values = HYPERVIEW2_TRAIN_MEANS

        if len(values) != 6:
            raise ValueError(
                "Model musi zwracać dokładnie 6 parametrów (B, Cu, Zn, Fe, S, Mn)."
            )

        self.values = np.asarray(values, dtype=np.float64)

        if not np.all(np.isfinite(self.values)):
            raise ValueError(
                "Wartości modelu muszą być liczbami skończonymi."
            )

    @classmethod
    def from_ground_truth_csv(cls, csv_path: Union[str, Path]) -> "BaselinePredictor":
        """
        Wylicza wektor średnich 6 parametrów bezpośrednio z pliku `train_gt.csv`
        zbioru HYPERVIEW v2.
        """
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku etykiet: {path}")

        totals = np.zeros(6, dtype=np.float64)
        count = 0

        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not all(
                col in reader.fieldnames for col in SOIL_PARAMETER_NAMES
            ):
                raise ValueError(
                    f"Plik CSV musi zawierać kolumny: {', '.join(SOIL_PARAMETER_NAMES)}."
                )

            for row in reader:
                totals += np.array(
                    [float(row[col]) for col in SOIL_PARAMETER_NAMES],
                    dtype=np.float64,
                )
                count += 1

        if count == 0:
            raise ValueError("Plik etykiet nie zawiera żadnych wierszy danych.")

        means = totals / count
        return cls(values=means)

    @property
    def name(self) -> str:
        return "Baseline Model"

    def predict(self, image: np.ndarray) -> SoilPrediction:
        if image is None:
            raise ValueError("Nie przekazano obrazu.")

        return SoilPrediction.from_array(self.values)
