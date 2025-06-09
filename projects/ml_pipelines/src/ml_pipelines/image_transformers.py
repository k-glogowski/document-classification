from typing import Any, Callable

import albumentations as A
import numpy as np
import torch
from PIL import Image


def transform(
    config: dict[str, Any], seed: int | None = None
) -> Callable[[Image.Image], torch.Tensor]:
    base_transform = A.Compose(
        [
            A.Resize(**config["image_size"]),
            A.GaussianBlur(p=config.get("gaussian_blur_proba", 0)),
            A.RandomBrightnessContrast(p=config.get("random_brightness_contrast_proba", 0)),
            A.ToGray(p=config.get("to_gray_proba", 0)),
            A.Normalize(
                mean=tuple(config["normalization"]["mean"]),
                std=tuple(config["normalization"]["std"]),
            ),
            A.ToTensorV2(),
        ],
        seed=seed,
    )

    # final_transform = lambda img: base_transform(image=np.array(img))["image"]

    return lambda img: base_transform(image=np.array(img))["image"]
