# Katalog wtyczek algorytmów estymacji (`plugins/`)

Aby dodać nowy algorytm bez zmian w kodzie GUI i warstwy danych (FR.4, NFR.2):

1. Utwórz w tym katalogu nowy plik Pythona, np. `moj_predyktor.py` (nazwa nie może zaczynać się od `_`).
2. Zaimplementuj klasę dziedziczącą po `predictors.base.ISoilPredictor`.
3. Zwracaj obiekt `domain.soil_parameters.SoilPrediction` zawierający dokładnie 6 parametrów w kolejności:
   **B (bor), Cu (miedź), Zn (cynk), Fe (żelazo), S (siarka), Mn (mangan)** [mg/kg].

## Przykład minimalnej wtyczki

```python
import numpy as np
from domain.soil_parameters import SoilPrediction
from predictors.base import ISoilPredictor


class PrzykladowaWtyczka(ISoilPredictor):
    @property
    def name(self) -> str:
        return "Przykładowa wtyczka"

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
