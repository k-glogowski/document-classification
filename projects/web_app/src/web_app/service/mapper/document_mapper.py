import albumentations as A
import numpy as np
import pymupdf
import torch
from PIL import Image

from web_app.utils.device import get_device


class DocumentMapper:
    def __init__(self):
        self.transform_fn = A.Compose(
            [
                A.Resize(height=224, width=224),
                A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
                A.ToTensorV2(),
            ]
        )

    def to_model_input(self, document: bytes) -> tuple[torch.Tensor, torch.Tensor]:
        images = []
        with pymupdf.open(stream=document, filetype="pdf") as pdf_document:
            length = pdf_document.page_count
            for page in pdf_document:
                pix = page.get_pixmap()
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                images.append(self.transform_fn(image=np.array(image))["image"])
        return torch.stack(images).to(get_device()), torch.LongTensor([length]).to(get_device())
