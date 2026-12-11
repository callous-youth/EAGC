"""JPEG preprocessing used in the defense evaluation."""

from io import BytesIO

import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image, to_tensor


def jpeg_compression(x):
    """Round-trip an NCHW batch of RGB images in [0, 1] at JPEG quality 75."""
    decoded = []
    for image in x.detach().cpu():
        with BytesIO() as buffer:
            to_pil_image(image).save(buffer, format="JPEG", quality=75)
            buffer.seek(0)
            with Image.open(buffer) as compressed:
                decoded.append(to_tensor(compressed))
    return torch.stack(decoded).to(x)
