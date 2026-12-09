# Katalog wtyczek algorytmów estymacji (`plugins/`)

Aby dodać nowy algorytm bez zmian w kodzie GUI i warstwy danych (FR.4, NFR.2):

1. Utwórz w tym katalogu nowy plik Pythona, np. `my_predictor.py` (nazwa nie może zaczynać się od `_`).
2. Zaimplementuj klasę dziedziczącą po `predictors.base.ISoilPredictor`.
3. Zwracaj obiekt `domain.soil_parameters.SoilPrediction` zawierający dokładnie 6 parametrów w kolejności:
   **B (Boron), Cu (Copper), Zn (Zinc), Fe (Iron), S (Sulfur), Mn (Manganese)** [mg/kg].

## Przykład minimalnej wtyczki

```python
import numpy as np
from domain.soil_parameters import SoilPrediction
from predictors.base import ISoilPredictor


class SamplePlugin(ISoilPredictor):
    @property
    def name(self) -> str:
        return "Sample Plugin"

    def predict(self, image: np.ndarray) -> SoilPrediction:
        return SoilPrediction(
            boron=0.85,
            copper=2.59,
            zinc=4.85,
            iron=216.31,
            sulfur=26.47,
            manganese=89.39,
        )
```

Podczas uruchamiania aplikacji `PredictorRegistry.load_plugins("plugins")` automatycznie wykryje klasę i udostępni ją na liście wyboru w GUI.
