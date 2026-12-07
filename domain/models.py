from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional
import numpy as np

from domain.soil_parameters import SoilPrediction


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CloudMask:
    """
    Warstwa maski jakościowej wskazująca piksele zasłonięte przez chmury lub cienie.
    Wartość True oznacza piksel zamaskowany (chmura/cień), False oznacza piksel czysty.
    """

    mask: np.ndarray
    cloud_coverage_ratio: float


@dataclass
class MultispectralImage:
    """
    Reprezentacja wczytanego zobrazowania wielospektralnego (GeoTIFF lub próbka HYPERVIEW v2 .npz).
    Tablica `data` ma kształt (liczba_pasm, wysokość, szerokość).
    """

    file_name: str
    file_path: str
    data: np.ndarray
    width: int
    height: int
    band_count: int
    crs: Optional[str] = None
    file_format: str = "GeoTIFF"
    source: str = "Sentinel-2"
    soil_mask: Optional[np.ndarray] = None
    cloud_mask: Optional[CloudMask] = None
    band_mapping: Optional[Dict[str, int]] = None

    def create_rgb_composition(
        self,
        red_idx: int = 2,
        green_idx: int = 1,
        blue_idx: int = 0,
    ) -> np.ndarray:
        """
        Tworzy kompozycję barwną RGB (H, W, 3) o wartościach uint8 [0, 255].
        """
        if self.band_count < 3:
            raise ValueError(
                "Zobrazowanie musi zawierać co najmniej 3 pasma do utworzenia kompozycji RGB."
            )

        rgb = np.stack(
            [self.data[red_idx], self.data[green_idx], self.data[blue_idx]],
            axis=-1,
        ).astype(np.float32)

        low = np.nanpercentile(rgb, 2)
        high = np.nanpercentile(rgb, 98)

        if high > low:
            rgb = (rgb - low) / (high - low)
        else:
            rgb = np.zeros_like(rgb)

        rgb = np.nan_to_num(rgb)
        rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
        return rgb


@dataclass
class AnalysisResult:
    """
    Wynik pojedynczej analizy gleby (FR.5, FR.9) utrwalany w bazie danych i eksportowany do CSV.
    """

    image_name: str
    algorithm_name: str
    prediction: SoilPrediction
    pipeline_steps: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now_iso)
    id: Optional[int] = None
    image_id: Optional[int] = None


@dataclass
class EvaluationReport:
    """
    Raport ewaluacji jakości algorytmu na podzbiorze testowym HYPERVIEW v2 (FR.7, FR.8).
    """

    algorithm_name: str
    dataset_name: str
    sample_count: int
    hyperview_score: float
    per_parameter_scores: Dict[str, float]
    meets_criterion: bool
    created_at: str = field(default_factory=_utc_now_iso)
    id: Optional[int] = None
