from dataclasses import dataclass
from typing import Dict, List, Sequence
import numpy as np


# Ustalona kolejność 6 parametrów gleby zgodna z wyzwaniem HYPERVIEW v2 (FR.5)
SOIL_PARAMETER_NAMES = ("B", "Cu", "Zn", "Fe", "S", "Mn")
PARAMETER_NAMES = SOIL_PARAMETER_NAMES  # alias używany przez moduł evaluation

SOIL_PARAMETER_LABELS = {
    "B": "Boron (B) [mg/kg]",
    "Cu": "Copper (Cu) [mg/kg]",
    "Zn": "Zinc (Zn) [mg/kg]",
    "Fe": "Iron (Fe) [mg/kg]",
    "S": "Sulfur (S) [mg/kg]",
    "Mn": "Manganese (Mn) [mg/kg]",
}


@dataclass
class SoilPrediction:
    """
    Wektor dokładnie 6 przewidzianych parametrów gleby w ustalonej kolejności (FR.5):
    B (bor), Cu (miedź), Zn (cynk), Fe (żelazo), S (siarka), Mn (mangan).
    Jednostka: mg/kg (zgodnie ze zbiorem HYPERVIEW v2).
    """

    boron: float      # B
    copper: float     # Cu
    zinc: float       # Zn
    iron: float       # Fe
    sulfur: float     # S
    manganese: float  # Mn

    def to_array(self) -> List[float]:
        return [
            self.boron,
            self.copper,
            self.zinc,
            self.iron,
            self.sulfur,
            self.manganese,
        ]

    def to_dict(self) -> Dict[str, float]:
        return {
            "B": self.boron,
            "Cu": self.copper,
            "Zn": self.zinc,
            "Fe": self.iron,
            "S": self.sulfur,
            "Mn": self.manganese,
        }

    @classmethod
    def from_array(cls, values: Sequence[float]) -> "SoilPrediction":
        if len(values) != 6:
            raise ValueError(
                f"Oczekiwano dokładnie 6 parametrów gleby, otrzymano: {len(values)}."
            )

        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "Wszystkie 6 parametrów gleby musi być skończonymi liczbami."
            )

        return cls(
            boron=float(arr[0]),
            copper=float(arr[1]),
            zinc=float(arr[2]),
            iron=float(arr[3]),
            sulfur=float(arr[4]),
            manganese=float(arr[5]),
        )
