import csv

import numpy as np

from domain.soil_parameters import PARAMETER_NAMES

# kolejność kolumn w submission.csv z HYPERVIEW2 (inna niż w train_gt.csv)
SUBMISSION_COLUMNS = ("Fe", "Zn", "B", "Cu", "S", "Mn")


def export_csv(path, predictions, sample_indices=None, column_order=SUBMISSION_COLUMNS):
    """
    Zapisuje predykcje do CSV. 'predictions' ma kolumny w kolejności
    PARAMETER_NAMES; kolejność w pliku wynika z column_order (po nazwach).
    """
    predictions = np.asarray(predictions, dtype=float)

    if predictions.ndim != 2 or predictions.shape[1] != len(PARAMETER_NAMES):
        raise ValueError("predictions musi mieć kształt (n, 6)")

    if sample_indices is None:
        sample_indices = range(len(predictions))
    sample_indices = list(sample_indices)
    if len(sample_indices) != len(predictions):
        raise ValueError("Liczba indeksów różni się od liczby predykcji")

    positions = [PARAMETER_NAMES.index(name) for name in column_order]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_index", *column_order])
        for index, row in zip(sample_indices, predictions):
            writer.writerow([int(index), *(float(row[p]) for p in positions)])
