import csv

import numpy as np

from domain.soil_parameters import PARAMETER_NAMES


def load_ground_truth(csv_path):
    """
    Wczytuje train_gt.csv. Zwraca (indeksy, wartości), gdzie wartości
    mają kształt (n, 6) i kolumny w kolejności PARAMETER_NAMES,
    niezależnie od kolejności kolumn w pliku.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        needed = {"sample_index", *PARAMETER_NAMES}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Brak kolumn w pliku: {sorted(missing)}")
        rows = list(reader)

    indices = np.array([int(r["sample_index"]) for r in rows])
    values = np.array(
        [[float(r[name]) for name in PARAMETER_NAMES] for r in rows]
    )
    return indices, values


def split_indices(n_samples, test_fraction=0.2, seed=0):
    """
    Powtarzalny podział na zbiór treningowy i ewaluacyjny.
    Zwraca (indeksy_treningowe, indeksy_ewaluacyjne), posortowane.
    """
    if n_samples < 2:
        raise ValueError("Potrzeba co najmniej 2 próbek")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction musi być w przedziale (0, 1)")

    permutation = np.random.default_rng(seed).permutation(n_samples)
    n_eval = max(1, int(round(n_samples * test_fraction)))

    return np.sort(permutation[n_eval:]), np.sort(permutation[:n_eval])
