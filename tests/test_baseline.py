
import numpy as np
import pytest

from predictors.baseline import BaselinePredictor
from domain.soil_parameters import SoilPrediction


def test_baseline_returns_six_parameters():

    model = BaselinePredictor()

    image = np.zeros((4, 10, 10))

    result = model.predict(image)

    assert isinstance(result, SoilPrediction)
    assert len(result.to_array()) == 6


def test_baseline_returns_expected_values():

    model = BaselinePredictor(
        values=[10, 20, 30, 2.5, 6.2, 40]
    )

    result = model.predict(
        np.zeros((4, 10, 10))
    )

    assert result.boron == 10
    assert result.copper == 20
    assert result.zinc == 30
    assert result.iron == 2.5
    assert result.sulfur == 6.2
    assert result.manganese == 40


def test_prediction_to_dict_keeps_order():

    model = BaselinePredictor(
        values=[1, 2, 3, 4, 5, 6]
    )

    result = model.predict(
        np.zeros((4, 10, 10))
    )

    assert list(result.to_dict().keys()) == [
        "B", "Cu", "Zn", "Fe", "S", "Mn"
    ]
    assert list(result.to_dict().values()) == [1, 2, 3, 4, 5, 6]


def test_baseline_rejects_wrong_number_of_values():

    with pytest.raises(ValueError):
        BaselinePredictor(values=[1, 2, 3])


def test_baseline_rejects_invalid_values():

    with pytest.raises(ValueError):
        BaselinePredictor(
            values=[1, 2, 3, 4, 5, float("nan")]
        )
