"""
Wczytywanie zobrazowań HYPERVIEW2 zapisanych jako .npz.

Każdy plik ma dwa klucze:
    data - kostka (pasma, wysokość, szerokość)
    mask - maska gleby o tym samym kształcie (konwencja numpy.ma:
           True oznacza piksel wyłączony)
Plik odpowiada jednemu polu: nazwa 0000.npz = wiersz sample_index 0 w train_gt.csv.
"""
import json
import re
from pathlib import Path

import numpy as np

SENSORS = ("hsi_airborne", "hsi_satellite", "msi_satellite")


def load_npz_image(path):
    """Zwraca np.ma.MaskedArray o kształcie (pasma, wysokość, szerokość)."""
    with np.load(path, allow_pickle=False) as npz:
        if "data" not in npz.files or "mask" not in npz.files:
            raise ValueError(f"Plik {path} nie ma kluczy 'data' i 'mask'")
        data = npz["data"]
        mask = npz["mask"]

    if data.ndim != 3:
        raise ValueError("Zobrazowanie musi mieć 3 wymiary (pasma, y, x)")
    if data.shape != mask.shape:
        raise ValueError("Kształt maski różni się od kształtu danych")

    return np.ma.MaskedArray(data=data, mask=mask)


def image_path(root, split, sensor, sample_index):
    """Ścieżka pliku, np. root/train/msi_satellite/0377.npz."""
    if split not in ("train", "test"):
        raise ValueError("split musi mieć wartość 'train' lub 'test'")
    if sensor not in SENSORS:
        raise ValueError(f"Nieznany sensor: {sensor}")
    return Path(root) / split / sensor / f"{sample_index:04d}.npz"


def mean_spectrum(image):
    """Średnie widmo pola (po pikselach niewyłączonymi maską); NaN, gdy brak pikseli."""
    return np.ma.mean(image, axis=(1, 2)).filled(np.nan)


def load_wavelengths(json_path, key="hsi_satellite_wavelengths"):
    """
    Długości fal w nm w kolejności pasm.

    Klucze typu "Band 0", "Band 1", ... są sortowane po numerze. Przy innych
    nazwach (np. "B2", "B8A" dla Sentinel-2) obowiązuje kolejność z pliku.
    Lista wartości jest też akceptowana.
    """
    with open(json_path, encoding="utf-8") as f:
        table = json.load(f)[key]

    if isinstance(table, list):
        return [float(value) for value in table]

    items = list(table.items())  # json zachowuje kolejność z pliku
    numbers = [re.search(r"(\d+)$", name) for name, _ in items]
    if items and all(numbers):
        order = sorted(range(len(items)), key=lambda i: int(numbers[i].group(1)))
        items = [items[i] for i in order]

    return [float(value) for _, value in items]