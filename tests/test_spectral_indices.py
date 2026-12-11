
import numpy as np

from preprocessing.spectral_indices import (
    calculate_ndvi,
    calculate_ndwi
)


def test_ndvi():

    nir = np.array([[0.8, 0.6]])
    red = np.array([[0.2, 0.4]])

    result = calculate_ndvi(nir, red)

    expected = np.array([[0.6, 0.2]])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-6
    )


def test_ndwi():

    green = np.array([[0.6, 0.2]])
    nir = np.array([[0.2, 0.6]])

    result = calculate_ndwi(green, nir)

    expected = np.array([[0.5, -0.5]])

    np.testing.assert_allclose(
        result,
        expected,
        atol=1e-6
    )
