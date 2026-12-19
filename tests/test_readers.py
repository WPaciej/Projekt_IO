import json

import numpy as np
import pytest

from readers.npz_reader import (
    image_path,
    load_npz_image,
    load_wavelengths,
    mean_spectrum,
)


def save_image(path, data, mask):
    np.savez(path, data=data, mask=mask)


def test_load_npz_image_returns_masked_array(tmp_path):
    data = np.arange(3 * 2 * 2, dtype=np.float32).reshape(3, 2, 2)
    mask = np.zeros((3, 2, 2), dtype=bool)
    mask[:, 0, 0] = True

    path = tmp_path / "0000.npz"
    save_image(path, data, mask)

    image = load_npz_image(path)

    assert image.shape == (3, 2, 2)
    assert image.mask[0, 0, 0]
    assert not image.mask[0, 1, 1]


def test_load_npz_image_rejects_missing_keys(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, data=np.zeros((1, 2, 2)))

    with pytest.raises(ValueError):
        load_npz_image(path)


def test_load_npz_image_rejects_shape_mismatch(tmp_path):
    path = tmp_path / "bad.npz"
    save_image(path, np.zeros((2, 3, 3)), np.zeros((2, 3, 2), dtype=bool))

    with pytest.raises(ValueError):
        load_npz_image(path)


def test_mean_spectrum_ignores_masked_pixels(tmp_path):
    data = np.zeros((2, 2, 2), dtype=np.float32)
    data[0] = [[1, 3], [100, 100]]
    data[1] = [[2, 4], [100, 100]]
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[:, 1, :] = True

    path = tmp_path / "0001.npz"
    save_image(path, data, mask)

    spectrum = mean_spectrum(load_npz_image(path))

    assert list(spectrum) == [2.0, 3.0]


def test_mean_spectrum_all_masked_gives_nan(tmp_path):
    path = tmp_path / "0002.npz"
    save_image(path, np.ones((2, 2, 2)), np.ones((2, 2, 2), dtype=bool))

    assert np.all(np.isnan(mean_spectrum(load_npz_image(path))))


def test_image_path_format(tmp_path):
    p = image_path(tmp_path, "train", "msi_satellite", 377)

    assert p == tmp_path / "train" / "msi_satellite" / "0377.npz"


def test_image_path_rejects_unknown_sensor(tmp_path):
    with pytest.raises(ValueError):
        image_path(tmp_path, "train", "radar", 1)

    with pytest.raises(ValueError):
        image_path(tmp_path, "valid", "msi_satellite", 1)


def test_load_wavelengths_keeps_file_order_for_named_bands(tmp_path):
    table = {
        "msi_satellite_wavelengths": {
            "B1": 443.0,
            "B2": 492.4,
            "B8": 832.8,
            "B8A": 864.7,
        }
    }
    path = tmp_path / "wavelengths.json"
    path.write_text(json.dumps(table), encoding="utf-8")

    assert load_wavelengths(path, key="msi_satellite_wavelengths") == [
        443.0, 492.4, 832.8, 864.7,
    ]


def test_load_wavelengths_accepts_plain_list(tmp_path):
    path = tmp_path / "wavelengths.json"
    path.write_text(json.dumps({"x_wavelengths": [1, 2, 3]}), encoding="utf-8")

    assert load_wavelengths(path, key="x_wavelengths") == [1.0, 2.0, 3.0]


def test_load_wavelengths_orders_by_band_number(tmp_path):
    table = {
        "hsi_satellite_wavelengths": {
            "Band 10": 478.0,
            "Band 2": 419.0,
            "Band 0": 402.0,
        }
    }
    path = tmp_path / "wavelengths.json"
    path.write_text(json.dumps(table), encoding="utf-8")

    assert load_wavelengths(path) == [402.0, 419.0, 478.0]