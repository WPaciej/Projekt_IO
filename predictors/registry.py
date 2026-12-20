from pathlib import Path
from typing import Dict, List, Optional, Union

from predictors.base import ISoilPredictor
from predictors.baseline import BaselinePredictor
from predictors.spectral_predictor import SpectralIndicesPredictor
from predictors.custom_predictor import CustomMLPredictor
from predictors.plugin_loader import discover_plugins

DEFAULT_PLUGINS_DIR = Path(__file__).resolve().parent.parent / "plugins"


class PredictorRegistry:
    """
    Centralny rejestr dostępnych algorytmów estymacji (FR.3, FR.4, NFR.2).
    """

    def __init__(self):
        self.predictors: Dict[str, ISoilPredictor] = {}

    def register(self, predictor: ISoilPredictor) -> None:
        if not isinstance(predictor, ISoilPredictor):
            raise TypeError("Model nie implementuje ISoilPredictor")

        if predictor.name in self.predictors:
            raise ValueError(f"Model {predictor.name} jest już zarejestrowany.")

        self.predictors[predictor.name] = predictor

    def get(self, name: str) -> ISoilPredictor:
        if name not in self.predictors:
            raise ValueError(f"Nie znaleziono modelu: {name}")

        return self.predictors[name]

    def list_models(self) -> List[str]:
        return list(self.predictors.keys())

    def load_plugins(self, plugins_dir: Union[str, Path] = DEFAULT_PLUGINS_DIR) -> List[str]:
        """Dynamicznie ładuje i rejestruje wtyczki z podanego katalogu."""
        return discover_plugins(plugins_dir, self)


def create_default_registry(
    plugins_dir: Optional[Union[str, Path]] = DEFAULT_PLUGINS_DIR,
) -> PredictorRegistry:
    """
    Tworzy domyślny rejestr zawierający algorytmy z FR.3 (model bazowy,
    wskaźniki spektralne, model własny zespołu) oraz automatycznie wykrywa
    dodatkowe wtyczki z katalogu `plugins/` (FR.4).
    """
    registry = PredictorRegistry()

    registry.register(BaselinePredictor())
    registry.register(SpectralIndicesPredictor())
    registry.register(CustomMLPredictor())

    if plugins_dir is not None:
        registry.load_plugins(plugins_dir)

    return registry
