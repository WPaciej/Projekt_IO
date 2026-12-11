from dataclasses import dataclass

import numpy as np

from domain.soil_parameters import PARAMETER_NAMES


@dataclass
class ScoreResult:
    per_parameter: dict  # {"B": ..., "Cu": ..., ...}
    final: float         # średnia z 6 wyników; model bazowy = 1.0, mniej = lepiej


def hyperview_score(y_true, y_pred, y_train):
    """
    Metryka HYPERVIEW (jak w starter_pack.py):
        wynik_k = MSE modelu / MSE modelu bazowego, dla każdego z 6 parametrów,
        wynik końcowy = średnia z wyników.
    Model bazowy zwraca średnią z y_train dla każdej próbki.
    Wszystkie tablice mają kolumny w kolejności PARAMETER_NAMES.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    n_params = len(PARAMETER_NAMES)
    for name, arr in (("y_true", y_true), ("y_pred", y_pred), ("y_train", y_train)):
        if arr.ndim != 2 or arr.shape[1] != n_params:
            raise ValueError(f"{name} musi mieć kształt (n, {n_params})")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true i y_pred muszą mieć ten sam kształt")

    baseline_prediction = np.mean(y_train, axis=0)

    mse_model = np.mean((y_true - y_pred) ** 2, axis=0)
    mse_baseline = np.mean((y_true - baseline_prediction) ** 2, axis=0)

    if np.any(mse_baseline == 0):
        raise ValueError("MSE modelu bazowego równe 0 - nie można policzyć wyniku")

    scores = mse_model / mse_baseline

    return ScoreResult(
        per_parameter=dict(zip(PARAMETER_NAMES, map(float, scores))),
        final=float(np.mean(scores)),
    )
