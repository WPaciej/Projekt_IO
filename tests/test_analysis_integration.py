import numpy as np

from services.analysis_service import AnalysisService
from storage.database import SoilDatabase


def test_npz_analysis_result_is_saved_with_image_metadata(tmp_path):
    image_path = tmp_path / "sample.npz"
    data = np.arange(4 * 3 * 3, dtype=np.float32).reshape(4, 3, 3)
    mask = np.zeros_like(data, dtype=bool)
    np.savez(image_path, data=data, mask=mask)

    with SoilDatabase(":memory:") as database:
        service = AnalysisService(database=database)
        image, image_id = service.load_image(image_path)

        result, output = service.run_analysis(
            image,
            algorithm_name="Baseline Model",
            image_id=image_id,
        )

        saved_result = database.get_analysis_result(result.id)
        saved_image = database.get_image(image_id)

        assert image_id is not None
        assert saved_image["file_name"] == image_path.name
        assert result.id is not None
        assert saved_result is not None
        assert saved_result.image_id == image_id
        assert saved_result.image_name == image_path.name
        assert len(saved_result.prediction.to_array()) == 6
        assert output["image"].shape == data.shape
