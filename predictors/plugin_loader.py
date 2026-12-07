import importlib.util
import inspect
from pathlib import Path
from typing import List, Union

from predictors.base import ISoilPredictor


def discover_plugins(
    plugins_dir: Union[str, Path],
    registry,
) -> List[str]:
    """
    Automatycznie skanuje katalog wtyczek (`plugins/`) i rejestruje wszystkie klasy
    implementujące interfejs `ISoilPredictor` bez zmian w kodzie GUI i warstwy danych
    (FR.4, NFR.2).

    Zwraca listę nazw nowo zarejestrowanych algorytmów.
    """
    directory = Path(plugins_dir)
    if not directory.is_dir():
        return []

    registered_names: List[str] = []

    for py_file in sorted(directory.glob("*.py")):
        if py_file.name.startswith("_"):
            continue

        module_name = f"hyperview_plugin_{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, py_file)
        if spec is None or spec.loader is None:
            continue

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, ISoilPredictor)
                and obj is not ISoilPredictor
                and not inspect.isabstract(obj)
                and obj.__module__ == module_name
            ):
                instance = obj()
                if instance.name not in registry.list_models():
                    registry.register(instance)
                    registered_names.append(instance.name)

    return registered_names
