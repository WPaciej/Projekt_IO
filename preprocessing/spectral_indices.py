
import numpy as np


def calculate_ndvi(nir, red):
    """
    Oblicza NDVI.

    NIR - pasmo bliskiej podczerwieni
    RED - pasmo czerwone
    """

    nir = nir.astype(np.float32)
    red = red.astype(np.float32)

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir),
        where=denominator != 0
    )

    return ndvi


def calculate_ndwi(green, nir):
    """
    Oblicza NDWI w wersji Green-NIR.
    """

    green = green.astype(np.float32)
    nir = nir.astype(np.float32)

    denominator = green + nir

    ndwi = np.divide(
        green - nir,
        denominator,
        out=np.zeros_like(green),
        where=denominator != 0
    )

    return ndwi
