"""Skrypt inicjalizujący lokalną bazę danych SQLite (Prototyp #1)."""

from pathlib import Path
from storage.database import SoilDatabase


def main() -> None:
    db_path = Path(__file__).parent / "data" / "hyperview_soil.db"
    with SoilDatabase(db_path) as db:
        db.save_pipeline_config(
            "domyslna",
            [
                {"name": "normalization", "enabled": True},
                {"name": "cloud_masking", "enabled": True},
                {"name": "feature_extraction", "enabled": True},
            ],
        )
    print(f"Zainicjalizowano bazę danych SQLite: {db_path}")


if __name__ == "__main__":
    main()
