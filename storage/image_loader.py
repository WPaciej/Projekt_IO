from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union
import numpy as np

from domain.models import MultispectralImage, SpectralBand
from readers.npz_reader import SENSORS, load_wavelengths

# `rasterio` jest importowany dopiero przy wczytywaniu GeoTIFF, żeby reszta
# programu działała także bez tej biblioteki.


# Domyślne mapowanie kluczowych pasm Sentinel-2 (indeksowanie od 0, 13 pasm)
SENTINEL2_DEFAULT_BAND_MAPPING: Dict[str, int] = {
    "blue": 1,   # B2
    "green": 2,  # B3
    "red": 3,    # B4
    "nir": 7,    # B8
}


# Środki pasm (nm) używane do NDVI, NDWI i podglądu RGB.
KEY_BAND_TARGETS_NM: Dict[str, float] = {
    "blue": 490.0,
    "green": 560.0,
    "red": 665.0,
    "nir": 842.0,
}
KEY_BAND_TOLERANCE_NM = 30.0

# Klucz w wavelengths.json różni się od nazwy folderu tylko dla zobrazowań lotniczych.
WAVELENGTH_KEYS: Dict[str, str] = {"hsi_airborne": "hsi_aerial_wavelengths"}


def find_wavelengths(path: Path, sensor: Optional[str]) -> Optional[List[float]]:
    """
    Szuka pliku `wavelengths.json` w folderach nadrzędnych próbki
    (HYPERVIEW2/train/hsi_satellite/0000.npz -> HYPERVIEW2/wavelengths.json)
    i zwraca długości fal dla danego sensora albo None, gdy ich nie ma.
    """
    if sensor is None:
        return None

    for folder in list(path.resolve().parents)[:3]:
        candidate = folder / "wavelengths.json"
        if candidate.is_file():
            key = WAVELENGTH_KEYS.get(sensor, f"{sensor}_wavelengths")
            try:
                return load_wavelengths(candidate, key=key)
            except (KeyError, ValueError, TypeError, IndexError, OSError):
                # brak klucza albo nietypowy format: wczytujemy obraz bez długości fal
                return None
    return None


def select_key_bands(bands: Sequence[SpectralBand]) -> Optional[Dict[str, int]]:
    """
    Wybiera pasma blue, green, red i nir po długości fali (najbliższe środki
    z KEY_BAND_TARGETS_NM). Zwraca None, gdy któregoś nie da się znaleźć.
    """
    candidates = [b for b in bands if b.wavelength_nm is not None]
    if not candidates:
        return None

    mapping: Dict[str, int] = {}
    for role, target in KEY_BAND_TARGETS_NM.items():
        best = min(candidates, key=lambda b: abs(b.wavelength_nm - target))
        if abs(best.wavelength_nm - target) > KEY_BAND_TOLERANCE_NM:
            return None
        mapping[role] = best.index
    return mapping


def build_bands(
    data: np.ndarray,
    wavelengths: Optional[Sequence[float]] = None,
    band_mapping: Optional[Dict[str, int]] = None,
) -> List[SpectralBand]:
    """Tworzy listę SpectralBand dla tablicy (pasma, wysokość, szerokość)."""
    if wavelengths is not None and len(wavelengths) != data.shape[0]:
        wavelengths = None  # niezgodna liczba pasm: nie zgadujemy

    roles = {index: role for role, index in (band_mapping or {}).items()}

    return [
        SpectralBand(
            index=i,
            name=roles.get(i, f"Band {i}"),
            wavelength_nm=float(wavelengths[i]) if wavelengths is not None else None,
            data=data[i],
        )
        for i in range(data.shape[0])
    ]


class ImageLoader:
    """
    Moduł wczytywania zobrazowań satelitarnych (FR.1).

    Obsługuje:
    - pliki rastrowe GeoTIFF (`.tif`, `.tiff`) z wykorzystaniem `rasterio`,
    - próbki zbioru HYPERVIEW v2 w formacie `.npz` (MaskedArray: `data` + `mask`).
    """

    SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".npz"}

    def load(self, file_path: Union[str, Path]) -> MultispectralImage:
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Plik zobrazowania nie istnieje: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Nieobsługiwany format pliku '{ext}'. "
                f"Obsługiwane formaty: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}."
            )
        if ext in {".tif", ".tiff"}:
            return self._load_geotiff(path)
        return self._load_hyperview_npz(path)

    def _load_geotiff(self, path: Path) -> MultispectralImage:
        try:
            import rasterio
        except ImportError as exc:
            raise ImportError(
                "Do wczytywania plików GeoTIFF wymagana jest biblioteka `rasterio`."
            ) from exc

        try:
            with rasterio.open(path) as dataset:
                data = dataset.read()
                height = int(dataset.height)
                width = int(dataset.width)
                band_count = int(dataset.count)
                crs = str(dataset.crs) if dataset.crs is not None else None
        except Exception as exc:
            raise ValueError(
                f"Nie udało się wczytać pliku GeoTIFF '{path.name}': {exc}"
            ) from exc

        band_mapping = self._infer_band_mapping(band_count)

        return MultispectralImage(
            file_name=path.name,
            file_path=str(path.resolve()),
            data=data,
            width=width,
            height=height,
            band_count=band_count,
            crs=crs,
            file_format="GeoTIFF",
            source="Sentinel-2",
            band_mapping=band_mapping,
            bands=build_bands(data, band_mapping=band_mapping),
        )

    def _load_hyperview_npz(self, path: Path) -> MultispectralImage:
        try:
            with np.load(path) as npz:
                if "data" in npz and "mask" in npz:
                    masked = np.ma.MaskedArray(data=npz["data"], mask=npz["mask"])
                    data = np.asarray(masked.data)
                    soil_mask = np.asarray(masked.mask, dtype=bool)
                elif len(npz.files) > 0:
                    data = np.asarray(npz[npz.files[0]])
                    soil_mask = None
                else:
                    raise ValueError("Archiwum .npz jest puste.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Nie udało się wczytać próbki HYPERVIEW v2 '{path.name}': {exc}"
            ) from exc

        if data.ndim != 3:
            raise ValueError(
                f"Oczekiwano 3-wymiarowego tensora (pasma, wysokość, szerokość), "
                f"otrzymano kształt: {data.shape}."
            )

        band_count, height, width = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])

        # Długości fal z wavelengths.json (jeśli leży obok danych) pozwalają
        # wybrać pasma po fizycznej długości fali zamiast po stałych indeksach.
        sensor = path.parent.name if path.parent.name in SENSORS else None
        wavelengths = find_wavelengths(path, sensor)
        if wavelengths is not None and len(wavelengths) != band_count:
            wavelengths = None
        bands = build_bands(data, wavelengths)
        band_mapping = select_key_bands(bands) or self._infer_band_mapping(band_count)
        if band_mapping:
            bands = build_bands(data, wavelengths, band_mapping)

        return MultispectralImage(
            file_name=path.name,
            file_path=str(path.resolve()),
            data=data,
            width=width,
            height=height,
            band_count=band_count,
            crs=None,
            file_format="NPZ",
            source="HYPERVIEW v2",
            soil_mask=soil_mask,
            band_mapping=band_mapping,
            bands=bands,
        )

    @staticmethod
    def _infer_band_mapping(band_count: int) -> Optional[Dict[str, int]]:
        # 12-13 pasm: Sentinel-2. Przy większej liczbie (zobrazowania
        # hiperspektralne) numerów pasm nie zgadujemy, bo bez długości fal
        # mapowanie nie miałoby sensu fizycznego.
        if 12 <= band_count <= 13:
            return dict(SENTINEL2_DEFAULT_BAND_MAPPING)
        if 4 <= band_count <= 11:
            return {"blue": 0, "green": 1, "red": 2, "nir": 3}
        return None