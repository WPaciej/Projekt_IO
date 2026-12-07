import csv
from pathlib import Path
from typing import Sequence, Union

from domain.models import AnalysisResult
from domain.soil_parameters import SOIL_PARAMETER_NAMES


CSV_COLUMNS = (
    "image_name",
    "algorithm_name",
    *SOIL_PARAMETER_NAMES,
    "created_at",
)


class CsvExporter:
    """
    Eksporter wyników analizy gleby do pliku CSV (FR.9).

    Zapisuje w wierszu:
    - nazwę wczytanego zobrazowania (`image_name`),
    - nazwę użytego algorytmu (`algorithm_name`),
    - 6 wyestymowanych parametrów gleby (`B`, `Cu`, `Zn`, `Fe`, `S`, `Mn`),
    - znacznik czasu analizy (`created_at`).
    """

    @staticmethod
    def export_analysis_result(
        result: AnalysisResult, output_path: Union[str, Path]
    ) -> Path:
        return CsvExporter.export_many([result], output_path)

    @staticmethod
    def export_many(
        results: Sequence[AnalysisResult], output_path: Union[str, Path]
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for result in results:
                row = {
                    "image_name": result.image_name,
                    "algorithm_name": result.algorithm_name,
                    **result.prediction.to_dict(),
                    "created_at": result.created_at,
                }
                writer.writerow(row)

        return path
