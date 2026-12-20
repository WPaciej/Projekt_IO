from pathlib import Path
from typing import Optional, Union

import numpy as np

from domain.models import MultispectralImage
from evaluation.ground_truth import load_ground_truth, split_indices
from readers.npz_reader import image_path
from storage.image_loader import ImageLoader


class EvaluationDataset:
    """Loads a reproducible train/evaluation split of labeled HYPERVIEW samples."""

    def __init__(
        self,
        root: Union[str, Path],
        sensor: str,
        ground_truth_path: Optional[Union[str, Path]] = None,
        test_fraction: float = 0.2,
        seed: int = 0,
        dataset_name: Optional[str] = None,
        image_loader: Optional[ImageLoader] = None,
    ):
        self.root = Path(root)
        labels_path = (
            Path(ground_truth_path)
            if ground_truth_path is not None
            else self.root / "train_gt.csv"
        )
        sample_indices, targets = load_ground_truth(labels_path)
        training_positions, evaluation_positions = split_indices(
            len(sample_indices), test_fraction=test_fraction, seed=seed
        )

        self.sensor = sensor
        self.name = dataset_name or f"{self.root.name} {sensor} evaluation"
        self.training_sample_indices = sample_indices[training_positions]
        self.y_train = targets[training_positions]
        self.sample_indices = sample_indices[evaluation_positions]
        self.y_true = targets[evaluation_positions]

        loader = image_loader if image_loader is not None else ImageLoader()
        self.images: list[MultispectralImage] = [
            loader.load(image_path(self.root, "train", sensor, int(index)))
            for index in self.sample_indices
        ]
