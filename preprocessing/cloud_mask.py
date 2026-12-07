import numpy as np

from domain.models import CloudMask


def detect_cloud_and_shadow_mask(
    image: np.ndarray,
    bright_threshold: float = 0.85,
    dark_threshold: float = 0.05,
) -> CloudMask:
    """
    Wyznacza binarną maskę chmur i cieni na podstawie średniej jasności pikseli (FR.2).

    Uwaga (Prototyp #1): zastosowano deterministyczną metodę progową na przeskalowanej
    jasności obrazu. Piksele o względnej jasności >= `bright_threshold` (chmury)
    lub <= `dark_threshold` (cienie) oznaczane są wartością True.
    """
    if image is None or image.ndim != 3:
        raise ValueError(
            "Obraz wejściowy musi być tablicą 3D o kształcie (pasma, wysokość, szerokość)."
        )

    img_float = image.astype(np.float32)
    mean_intensity = np.nanmean(img_float, axis=0)

    # Jeżeli obraz nie był wcześniej znormalizowany do [0, 1], skalujemy lokalnie na potrzeby detekcji
    min_val = float(np.nanmin(mean_intensity))
    max_val = float(np.nanmax(mean_intensity))

    if max_val > 1.0 or min_val < 0.0:
        if max_val > min_val:
            scaled = (mean_intensity - min_val) / (max_val - min_val)
        else:
            scaled = np.zeros_like(mean_intensity)
    else:
        scaled = mean_intensity

    cloud_pixels = scaled >= bright_threshold
    shadow_pixels = scaled <= dark_threshold
    combined_mask = np.logical_or(cloud_pixels, shadow_pixels)

    total_pixels = combined_mask.size
    coverage = float(np.sum(combined_mask) / total_pixels) if total_pixels > 0 else 0.0

    return CloudMask(mask=combined_mask, cloud_coverage_ratio=coverage)


def apply_cloud_mask(
    image: np.ndarray,
    cloud_mask: CloudMask,
    fill_value: float = 0.0,
) -> np.ndarray:
    """
    Odfiltrowuje piksele zamaskowane jako chmury/cienie, zastępując je wartością `fill_value`.
    """
    masked_image = image.astype(np.float32, copy=True)
    masked_image[:, cloud_mask.mask] = fill_value
    return masked_image
