import numpy as np

from domain.models import MultispectralImage
from preprocessing.normalization import normalize_band, normalize_image
from preprocessing.pipeline import PreprocessingPipeline
from services.analysis_service import AnalysisService


def test_normalize_band_ignores_masked_pixels():
    band = np.array([[0.0, 1.0], [2.0, 1000.0]], dtype=np.float32)
    mask = np.array([[False, False], [False, True]])   # 1000.0 poza glebą

    with_mask = normalize_band(band, mask)
    without_mask = normalize_band(band)

    # bez maski wartość odstająca ściska resztę zakresu
    assert with_mask[0, 1] > without_mask[0, 1]
    assert with_mask.min() >= 0 and with_mask.max() <= 1


def test_normalize_band_all_masked_falls_back_to_whole_band():
    band = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    mask = np.ones((2, 2), dtype=bool)

    assert np.array_equal(normalize_band(band, mask), normalize_band(band))


def test_normalize_image_rejects_mask_with_wrong_shape():
    image = np.zeros((3, 2, 2))

    try:
        normalize_image(image, mask=np.zeros((2, 2), dtype=bool))
    except ValueError:
        return
    raise AssertionError("brak ValueError")


def test_pipeline_passes_soil_mask_to_normalization():
    image = np.zeros((4, 2, 2), dtype=np.float32)
    image[:, 0, 0] = 1.0
    image[:, 0, 1] = 2.0
    image[:, 1, 0] = 3.0
    image[:, 1, 1] = 1000.0
    mask = np.zeros((4, 2, 2), dtype=bool)
    mask[:, 1, 1] = True

    pipeline = PreprocessingPipeline(normalize=True, calculate_indices=False)

    with_mask = pipeline.process(image, soil_mask=mask)
    without_mask = pipeline.process(image)

    assert with_mask["soil_mask"] is mask
    assert "soil_mask" not in without_mask
    assert with_mask["image"][0, 0, 1] > without_mask["image"][0, 0, 1]


def test_service_uses_soil_mask_of_the_image():
    data = np.zeros((4, 2, 2), dtype=np.float32)
    data[:, 0, 0] = 1.0
    data[:, 0, 1] = 2.0
    data[:, 1, 0] = 3.0
    data[:, 1, 1] = 1000.0
    mask = np.zeros_like(data, dtype=bool)
    mask[:, 1, 1] = True

    image = MultispectralImage(
        file_name="0001.npz",
        file_path="0001.npz",
        data=data,
        width=2,
        height=2,
        band_count=4,
        soil_mask=mask,
        band_mapping={"blue": 0, "green": 1, "red": 2, "nir": 3},
    )

    service = AnalysisService()
    result, output = service.run_analysis(image, "Baseline Model")

    assert output["soil_mask"] is mask
    assert result.algorithm_name == "Baseline Model"
