from abc import ABC, abstractmethod
from typing import Any, Dict

from preprocessing.normalization import normalize_image
from preprocessing.cloud_mask import detect_cloud_and_shadow_mask, apply_cloud_mask
from preprocessing.spectral_indices import calculate_ndvi, calculate_ndwi


class PreprocessingStep(ABC):
    """
    Abstrakcyjna klasa bazowa kroku w elastycznym potoku preprocessingu (FR.2).
    """

    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self.enabled = enabled

    @abstractmethod
    def apply(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Przetwarza słownik kontekstu (klucz 'image' + opcjonalne metadane) i zwraca zaktualizowany kontekst."""
        pass

    def to_config(self) -> Dict[str, Any]:
        return {"name": self.name, "enabled": self.enabled}


class BandNormalizationStep(PreprocessingStep):
    """Krok (a) potoku: normalizacja pasm spektralnych do zakresu [0, 1]."""

    def __init__(self, enabled: bool = True):
        super().__init__(name="normalization", enabled=enabled)

    def apply(self, context: Dict[str, Any]) -> Dict[str, Any]:
        context["image"] = normalize_image(
            context["image"], mask=context.get("soil_mask")
        )
        return context


class CloudShadowMaskingStep(PreprocessingStep):
    """Krok (b) potoku: detekcja i maskowanie chmur oraz cieni na zobrazowaniu."""

    def __init__(
        self,
        enabled: bool = True,
        bright_threshold: float = 0.85,
        dark_threshold: float = 0.05,
    ):
        super().__init__(name="cloud_masking", enabled=enabled)
        self.bright_threshold = bright_threshold
        self.dark_threshold = dark_threshold

    def apply(self, context: Dict[str, Any]) -> Dict[str, Any]:
        cloud_mask = detect_cloud_and_shadow_mask(
            context["image"],
            bright_threshold=self.bright_threshold,
            dark_threshold=self.dark_threshold,
        )
        context["cloud_mask"] = cloud_mask
        context["image"] = apply_cloud_mask(context["image"], cloud_mask)
        return context


class FeatureExtractionStep(PreprocessingStep):
    """Krok (c) potoku: ekstrakcja cech (wskaźniki spektralne NDVI i NDWI)."""

    def __init__(self, enabled: bool = True):
        super().__init__(name="feature_extraction", enabled=enabled)

    def apply(self, context: Dict[str, Any]) -> Dict[str, Any]:
        band_mapping = context.get("band_mapping")
        if not band_mapping:
            return context

        image = context["image"]
        red = image[band_mapping["red"]]
        green = image[band_mapping["green"]]
        nir = image[band_mapping["nir"]]

        context["ndvi"] = calculate_ndvi(nir, red)
        context["ndwi"] = calculate_ndwi(green, nir)
        return context