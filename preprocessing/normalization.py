import numpy as np


def normalize_band(band, mask=None):
    """
    Normalizuje pasmo obrazu do zakresu 0-1.

    mask: opcjonalna maska tego samego kształtu (True = piksel pominięty,
    jak w numpy.ma). Percentyle są liczone tylko z pikseli niezamaskowanych;
    gdy wszystkie są zamaskowane, używane jest całe pasmo.
    """

    band = band.astype(np.float32)

    values = band
    if mask is not None:
        valid = band[~np.asarray(mask, dtype=bool)]
        if valid.size > 0:
            values = valid

    low = np.nanpercentile(values, 2)
    high = np.nanpercentile(values, 98)

    if high <= low:
        return np.zeros_like(band)

    normalized = (band - low) / (high - low)

    normalized = np.clip(normalized, 0, 1)

    return normalized


def normalize_image(image, mask=None):
    """
    Normalizuje wszystkie pasma obrazu.

    image: tablica NumPy o wymiarach
    (liczba pasm, wysokość, szerokość)
    mask: opcjonalna maska o tym samym kształcie (True = piksel pominięty)
    """

    if mask is not None and np.shape(mask) != np.shape(image):
        raise ValueError("Maska musi mieć ten sam kształt co obraz.")

    normalized_bands = []

    for i, band in enumerate(image):
        band_mask = None if mask is None else mask[i]
        normalized = normalize_band(band, band_mask)
        normalized_bands.append(normalized)

    return np.stack(normalized_bands)