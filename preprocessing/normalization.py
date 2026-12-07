
import numpy as np


def normalize_band(band):
    """
    Normalizuje pasmo obrazu do zakresu 0-1.
    """

    band = band.astype(np.float32)

    low = np.nanpercentile(band, 2)
    high = np.nanpercentile(band, 98)

    if high <= low:
        return np.zeros_like(band)

    normalized = (band - low) / (high - low)

    normalized = np.clip(normalized, 0, 1)

    return normalized


def normalize_image(image):
    """
    Normalizuje wszystkie pasma obrazu.

    image: tablica NumPy o wymiarach
    (liczba pasm, wysokość, szerokość)
    """

    normalized_bands = []

    for band in image:
        normalized = normalize_band(band)
        normalized_bands.append(normalized)

    return np.stack(normalized_bands)
