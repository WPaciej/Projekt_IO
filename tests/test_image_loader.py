import json

import numpy as np
import pytest

from domain.models import SpectralBand
from storage.image_loader import (
    ImageLoader,
    build_bands,
    select_key_bands,
)


def make_sample(root, split, sensor, index, bands, h=2, w=3, masked=None):
    folder = root / "HYPERVIEW2" / split / sensor
    folder.mkdir(parents=True, exist_ok=True)

    data = np.random.default_rng(0).uniform(0, 1, size=(bands, h, w)).astype(np.float32)
    mask = np.zeros((bands, h, w), dtype=bool)
    if masked is not None:
        mask[:, masked[0], masked[1]] = True

    path = folder / f"{index:04d}.npz"
    np.savez(path, data=data, mask=mask)
    return path, data


def write_wavelengths(root, sensor, values):
    table = {f"{sensor}_wavelengths": {f"Band {i}": v for i, v in enumerate(values)}}
    (root / "HYPERVIEW2" / "wavelengths.json").write_text(
        json.dumps(table), encoding="utf-8"
    )


def test_hyperspectral_bands_get_wavelengths(tmp_path):
    wavelengths = list(np.linspace(400, 2500, 230))
    path, _ = make_sample(tmp_path, "train", "hsi_satellite", 0, bands=230)
    write_wavelengths(tmp_path, "hsi_satellite", wavelengths)

    image = ImageLoader().load(path)

    assert len(image.bands) == 230
    assert image.bands[0].wavelength_nm == pytest.approx(400.0)
    assert image.bands[229].wavelength_nm == pytest.approx(2500.0)


def test_key_bands_are_chosen_by_wavelength_not_by_index(tmp_path):
    wavelengths = list(np.linspace(400, 2500, 230))
    path, _ = make_sample(tmp_path, "train", "hsi_satellite", 0, bands=230)
    write_wavelengths(tmp_path, "hsi_satellite", wavelengths)

    image = ImageLoader().load(path)

    expected = {
        role: int(np.argmin(np.abs(np.array(wavelengths) - target)))
        for role, target in {"blue": 490, "green": 560, "red": 665, "nir": 842}.items()
    }
    assert image.band_mapping == expected
    # to nie są stałe indeksy Sentinel-2 (1, 2, 3, 7)
    assert image.band_mapping != {"blue": 1, "green": 2, "red": 3, "nir": 7}


def test_hyperspectral_without_wavelengths_has_no_guessed_mapping(tmp_path):
    path, _ = make_sample(tmp_path, "train", "hsi_satellite", 0, bands=230)

    image = ImageLoader().load(path)

    assert image.band_mapping is None
    assert all(b.wavelength_nm is None for b in image.bands)


def test_wavelengths_with_wrong_length_are_ignored(tmp_path):
    path, _ = make_sample(tmp_path, "train", "hsi_satellite", 0, bands=230)
    write_wavelengths(tmp_path, "hsi_satellite", [400.0, 410.0])

    image = ImageLoader().load(path)

    assert all(b.wavelength_nm is None for b in image.bands)


def test_msi_wavelengths_with_sentinel_band_names(tmp_path):
    names = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
    centers = [443, 492.4, 559.8, 664.6, 704.1, 740.5, 782.8, 832.8, 864.7, 945.1, 1613.7, 2202.4]
    path, _ = make_sample(tmp_path, "train", "msi_satellite", 0, bands=12)
    table = {"msi_satellite_wavelengths": dict(zip(names, centers))}
    (tmp_path / "HYPERVIEW2" / "wavelengths.json").write_text(
        json.dumps(table), encoding="utf-8"
    )

    image = ImageLoader().load(path)

    assert image.bands[1].wavelength_nm == pytest.approx(492.4)
    assert image.band_mapping == {"blue": 1, "green": 2, "red": 3, "nir": 7}


def test_airborne_images_use_aerial_wavelength_key(tmp_path):
    path, _ = make_sample(tmp_path, "train", "hsi_airborne", 0, bands=430)
    values = list(np.linspace(414, 2357, 430))
    table = {"hsi_aerial_wavelengths": {f"Band {i}": v for i, v in enumerate(values)}}
    (tmp_path / "HYPERVIEW2" / "wavelengths.json").write_text(
        json.dumps(table), encoding="utf-8"
    )

    image = ImageLoader().load(path)

    assert image.bands[0].wavelength_nm == pytest.approx(414.0)
    assert image.band_mapping is not None


def test_broken_wavelengths_file_does_not_break_loading(tmp_path):
    path, _ = make_sample(tmp_path, "train", "msi_satellite", 0, bands=12)
    table = {"msi_satellite_wavelengths": {"coś": "nie liczba"}}
    (tmp_path / "HYPERVIEW2" / "wavelengths.json").write_text(
        json.dumps(table), encoding="utf-8"
    )

    image = ImageLoader().load(path)

    assert all(b.wavelength_nm is None for b in image.bands)
    assert image.band_mapping == {"blue": 1, "green": 2, "red": 3, "nir": 7}


def test_sentinel_like_12_band_image_uses_default_mapping(tmp_path):
    path, _ = make_sample(tmp_path, "train", "msi_satellite", 0, bands=12)

    image = ImageLoader().load(path)

    assert image.band_mapping == {"blue": 1, "green": 2, "red": 3, "nir": 7}
    assert [image.bands[i].name for i in (1, 2, 3, 7)] == [
        "blue", "green", "red", "nir",
    ]


def test_band_data_is_a_view_of_the_image_tensor(tmp_path):
    path, data = make_sample(tmp_path, "train", "msi_satellite", 0, bands=12)

    image = ImageLoader().load(path)

    assert np.array_equal(image.bands[5].data, data[5])
    assert np.shares_memory(image.bands[5].data, image.data)


def test_soil_mask_is_loaded_from_npz(tmp_path):
    path, _ = make_sample(
        tmp_path, "train", "msi_satellite", 0, bands=12, masked=(0, 0)
    )

    image = ImageLoader().load(path)

    assert image.soil_mask.shape == image.data.shape
    assert image.soil_mask[:, 0, 0].all()
    assert not image.soil_mask[:, 1, 1].any()


def test_rgb_composition_uses_band_mapping(tmp_path):
    path, data = make_sample(tmp_path, "train", "msi_satellite", 0, bands=12)
    image = ImageLoader().load(path)

    rgb = image.create_rgb_composition()
    explicit = image.create_rgb_composition(red_idx=3, green_idx=2, blue_idx=1)
    legacy = image.create_rgb_composition(red_idx=2, green_idx=1, blue_idx=0)

    assert rgb.shape == (2, 3, 3)
    assert np.array_equal(rgb, explicit)
    assert not np.array_equal(rgb, legacy)


def test_loader_works_without_rasterio_for_npz(tmp_path):
    # import modułu nie może wymagać rasterio (import dopiero przy GeoTIFF)
    path, _ = make_sample(tmp_path, "test", "msi_satellite", 3, bands=12)

    assert ImageLoader().load(path).file_format == "NPZ"


def test_unsupported_extension_and_missing_file(tmp_path):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"x")

    with pytest.raises(ValueError):
        ImageLoader().load(bad)

    with pytest.raises(FileNotFoundError):
        ImageLoader().load(tmp_path / "nie_ma.npz")


def test_select_key_bands_requires_all_four_within_tolerance():
    bands = [SpectralBand(i, f"Band {i}", w) for i, w in enumerate([490, 560, 665])]

    assert select_key_bands(bands) is None          # brak pasma NIR
    assert select_key_bands([]) is None
    assert select_key_bands(build_bands(np.zeros((3, 1, 1)))) is None  # brak długości fal