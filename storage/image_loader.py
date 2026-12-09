from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import rasterio

from domain.models import MultispectralImage


# Domyślne mapowanie kluczowych pasm Sentinel-2 (indeksowanie od 0, 13 pasm)
SENTINEL2_DEFAULT_BAND_MAPPING: Dict[str, int] = {
    "blue": 1,   # B2
    "green": 2,  # B3
    "red": 3,    # B4
    "nir": 7,    # B8
}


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
        band_mapping = self._infer_band_mapping(band_count)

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
        )

    @staticmethod
    def _infer_band_mapping(band_count: int) -> Optional[Dict[str, int]]:
        if band_count >= 12:
            return dict(SENTINEL2_DEFAULT_BAND_MAPPING)
        if band_count >= 4:
            return {"blue": 0, "green": 1, "red": 2, "nir": 3}
        return None
