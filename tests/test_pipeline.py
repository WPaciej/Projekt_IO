
import numpy as np

from preprocessing.pipeline import PreprocessingPipeline


def test_pipeline():

    # Sztuczny obraz z 4 pasmami:
    # 0 - Blue
    # 1 - Green
    # 2 - Red
    # 3 - NIR

    image = np.array([
        [[0.1, 0.2], [0.3, 0.4]],
        [[0.2, 0.3], [0.4, 0.5]],
        [[0.3, 0.4], [0.5, 0.6]],
        [[0.8, 0.7], [0.6, 0.9]]
    ])

    pipeline = PreprocessingPipeline(
        normalize=False,
        calculate_indices=True
    )

    result = pipeline.process(
        image,
        band_mapping={
            "green": 1,
            "red": 2,
            "nir": 3
        }
    )

    assert "image" in result
    assert "ndvi" in result
    assert "ndwi" in result

    assert result["ndvi"].shape == (2, 2)
    assert result["ndwi"].shape == (2, 2)
