# HyperviewSoil

Aplikacja desktopowa do estymacji parametrów gleby (B, Cu, Zn, Fe, S, Mn)
ze zobrazowań satelitarnych. Projekt zespołowy z przedmiotu Inżynieria
Oprogramowania; dane z konkursu HYPERVIEW2.

## Uruchomienie

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python init_db.py
python main.py
```

Testy:

```
python -m pytest tests/ -v
```

Testowane na Pythonie 3.14.

## Dane

Zbiór HYPERVIEW2 nie jest częścią repozytorium (licencja do użytku
niekomercyjnego). Pobranie:

```
pip install eotdl
eotdl auth login
eotdl datasets get HYPERVIEW2 -p "ŚCIEŻKA" -a
```

Pliki `.npz` (klucze `data` i `mask`) oraz `wavelengths.json` zostają w
strukturze folderów zbioru, bo program szuka długości fal w folderach
nadrzędnych próbki.

## Struktura

| Katalog | Zawartość |
|---|---|
| `domain/` | klasy danych: zobrazowanie, pasmo, wynik analizy, parametry gleby |
| `storage/` | wczytywanie obrazów (GeoTIFF, NPZ), baza SQLite, eksport CSV |
| `preprocessing/` | potok: normalizacja, maskowanie chmur i cieni, NDVI i NDWI |
| `predictors/` | interfejs algorytmu, rejestr, algorytmy i wtyczki z `plugins/` |
| `services/` | `AnalysisService`: spina moduły bez zależności od GUI |
| `evaluation/` | metryka HYPERVIEW, podział train/eval, eksport wyników |
| `readers/` | niskopoziomowy czytnik plików `.npz` |
| `gui/` | interfejs PySide6: podgląd obrazów, historia, potoki, wyniki i motywy |
| `tests/` | testy jednostkowe i integracyjne |

## Praca w zespole

Każdy pracuje na własnej gałęzi. Przed wypchnięciem uruchom testy. Do
repozytorium nie wchodzą `.venv`, pliki `.db` ani dane.