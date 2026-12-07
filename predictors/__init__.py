from predictors.base import ISoilPredictor
from predictors.baseline import BaselinePredictor, HYPERVIEW2_TRAIN_MEANS
from predictors.spectral_predictor import SpectralIndicesPredictor
from predictors.custom_predictor import CustomMLPredictor
from predictors.plugin_loader import discover_plugins
from predictors.registry import PredictorRegistry, create_default_registry

__all__ = [
    "ISoilPredictor",
    "BaselinePredictor",
    "HYPERVIEW2_TRAIN_MEANS",
    "SpectralIndicesPredictor",
    "CustomMLPredictor",
    "discover_plugins",
    "PredictorRegistry",
    "create_default_registry",
]
