import json
from services.analysis_service import AnalysisService

ROOT = r"G:\github\HYPERVIEW2\HYPERVIEW2"

with open(ROOT + r"\wavelengths.json", encoding="utf-8") as f:
    print("klucze w wavelengths.json:", list(json.load(f).keys()))

s = AnalysisService()
for sensor in ("hsi_satellite", "msi_satellite"):
    img, _ = s.load_image(ROOT + rf"\train\{sensor}\0377.npz")
    print(sensor, img.data.shape, img.band_mapping, img.bands[0].wavelength_nm)
    res, out = s.run_analysis(img, "Baseline Model")
    print(res.prediction.to_dict(), out["executed_steps"])