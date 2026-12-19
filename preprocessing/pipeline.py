from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from preprocessing.steps import (
    PreprocessingStep,
    BandNormalizationStep,
    CloudShadowMaskingStep,
    FeatureExtractionStep,
)


class PreprocessingPipeline:
    """
    Potok preprocessingu zobrazowań wielospektralnych (FR.2).

    Umożliwia:
    - włączanie i wyłączanie poszczególnych kroków (normalizacja pasm, maskowanie chmur i cieni,
      ekstrakcja cech NDVI/NDWI),
    - zmianę kolejności kroków w konfiguracji,
    - zachowanie pełnej kompatybilności z prostym wywołaniem
      `PreprocessingPipeline(normalize=..., mask_clouds=..., calculate_indices=...)`.
    """

    def __init__(
        self,
        normalize: bool = True,
        mask_clouds: bool = False,
        calculate_indices: bool = True,
        steps: Optional[Sequence[PreprocessingStep]] = None,
    ):
        if steps is not None:
            self.steps: List[PreprocessingStep] = list(steps)
        else:
            self.steps = [
                BandNormalizationStep(enabled=normalize),
                CloudShadowMaskingStep(enabled=mask_clouds),
                FeatureExtractionStep(enabled=calculate_indices),
            ]

    def set_step_enabled(self, step_name: str, enabled: bool) -> None:
        """Włącza lub wyłącza krok o podanej nazwie."""
        for step in self.steps:
            if step.name == step_name:
                step.enabled = enabled
                return
        raise ValueError(f"Nie znaleziono kroku preprocessingu: '{step_name}'.")

    def set_step_order(self, step_names: Sequence[str]) -> None:
        """Ustala nową kolejność kroków potoku na podstawie listy ich nazw."""
        by_name = {step.name: step for step in self.steps}
        if set(step_names) != set(by_name.keys()) or len(step_names) != len(self.steps):
            raise ValueError(
                "Lista nazw musi zawierać dokładnie wszystkie kroki obecne w potoku."
            )
        self.steps = [by_name[name] for name in step_names]

    def get_config(self) -> List[Dict[str, Any]]:
        """Zwraca serializowalną konfigurację kroków (np. do zapisu w SQLite)."""
        return [step.to_config() for step in self.steps]

    def get_active_step_names(self) -> List[str]:
        return [step.name for step in self.steps if step.enabled]

    def process(
        self,
        image: np.ndarray,
        band_mapping: Optional[Dict[str, int]] = None,
        soil_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Uruchamia kolejne włączone kroki potoku na wejściowym obrazie.
        soil_mask: maska pikseli (True = pominięty), np. z pliku HYPERVIEW2;
        normalizacja liczy statystyki tylko z pikseli niezamaskowanych.
        """
        context: Dict[str, Any] = {
            "image": image,
            "band_mapping": band_mapping,
            "soil_mask": soil_mask,
            "executed_steps": [],
        }

        for step in self.steps:
            if step.enabled:
                context = step.apply(context)
                context["executed_steps"].append(step.name)

        result: Dict[str, Any] = {
            "image": context["image"],
            "executed_steps": context["executed_steps"],
        }
        if soil_mask is not None:
            result["soil_mask"] = soil_mask
        if "cloud_mask" in context:
            result["cloud_mask"] = context["cloud_mask"]
        if "ndvi" in context:
            result["ndvi"] = context["ndvi"]
        if "ndwi" in context:
            result["ndwi"] = context["ndwi"]

        return result