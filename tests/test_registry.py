
import pytest

from predictors.registry import (
    PredictorRegistry,
    create_default_registry
)

from predictors.baseline import BaselinePredictor


def test_default_registry():

    registry = create_default_registry()

    assert "Baseline Model" in registry.list_models()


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
