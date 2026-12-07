from abc import ABC, abstractmethod
import numpy as np

from domain.soil_parameters import SoilPrediction


class ISoilPredictor(ABC):
    """
    Wspólny interfejs wszystkich algorytmów estymacji właściwości gleby (wzorzec Strategia, FR.4, NFR.2).

    Kontrakt interfejsu:
    - Każdy algorytm (wbudowany lub wtyczka z katalogu `plugins/`) musi dziedziczyć po `ISoilPredictor`.
    - Właściwość `name` zwraca unikalną nazwę algorytmu wyświetlaną na liście wyboru w GUI (FR.3).
    - Metoda `predict(image)` przyjmuje przetworzony tensor zobrazowania `np.ndarray`
      o kształcie `(liczba_pasm, wysokość, szerokość)` (lub wynik słownikowy z `PreprocessingPipeline`)
      i zwraca obiekt `SoilPrediction` z dokładnie 6 parametrami gleby w ustalonej kolejności (FR.5):
      1. B  – bor [mg/kg]
      2. Cu – miedź [mg/kg]
      3. Zn – cynk [mg/kg]
      4. Fe – żelazo [mg/kg]
      5. S  – siarka [mg/kg]
      6. Mn – mangan [mg/kg]
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unikalna nazwa algorytmu prezentowana w GUI i raportach."""
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> SoilPrediction:
        """Wyznacza 6 parametrów gleby na podstawie przetworzonego zobrazowania."""
        pass
