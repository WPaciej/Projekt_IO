
import numpy as np

from preprocessing.normalization import normalize_band


def test_normalization():

    band = np.array([
        [0, 25],
        [50, 100]
    ], dtype=np.float32)

    result = normalize_band(band)

    assert result.min() >= 0
    assert result.max() <= 1

    print("Test normalizacji zakonczony!")


if __name__ == "__main__":
    test_normalization()
