
import pytest
import numpy as np

from predictors.registry import (
    PredictorRegistry,
    create_default_registry
)

from predictors.baseline import BaselinePredictor


def test_default_registry():

    registry = create_default_registry()

    assert "Baseline Model" in registry.list_models()
    assert "Sample Plugin" in registry.list_models()


def test_sample_plugin_prediction_depends_on_spectral_input():
    plugin = create_default_registry().get("Sample Plugin")
    image = np.tile(np.arange(4, dtype=np.float32)[:, None, None], (1, 2, 2))

    forward = plugin.predict(image).to_array()
    reverse = plugin.predict(image[::-1]).to_array()

    assert len(forward) == 6
    assert np.all(np.isfinite(forward))
    assert forward != reverse


def test_get_predictor():

    registry = create_default_registry()

    model = registry.get("Baseline Model")

    assert isinstance(model, BaselinePredictor)


def test_unknown_predictor():

    registry = create_default_registry()

    with pytest.raises(ValueError):
        registry.get("Nonexistent model")


def test_duplicate_registration():

    registry = create_default_registry()

    with pytest.raises(ValueError):
        registry.register(BaselinePredictor())
