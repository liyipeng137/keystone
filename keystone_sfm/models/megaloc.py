"""MegaLoc global image descriptors for retrieval (https://github.com/gmberton/MegaLoc)."""

from pathlib import Path

from huggingface_hub import constants as hf_constants, try_to_load_from_cache
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


def _load_megaloc():
    """Reuse cached Torch Hub code and Hugging Face weights independently."""
    repo = Path(torch.hub.get_dir()) / "gmberton_MegaLoc_main"
    weights = try_to_load_from_cache("gberton/MegaLoc", "model.safetensors")

    # MegaLoc's hubconf calls hf_hub_download without a local_files_only option.
    previous_offline = hf_constants.HF_HUB_OFFLINE
    try:
        hf_constants.HF_HUB_OFFLINE = isinstance(weights, str)
        if (repo / "hubconf.py").is_file():
            return torch.hub.load(str(repo), "get_trained_model", source="local")
        return torch.hub.load(
            "gmberton/MegaLoc:main", "get_trained_model", trust_repo=True, force_reload=True
        )
    finally:
        hf_constants.HF_HUB_OFFLINE = previous_offline


class MegaLoc:
    def __init__(self):
        self.model = _load_megaloc().cuda().eval()
        self.transform = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    @torch.inference_mode()
    def describe(self, image_paths):
        """Unit-length descriptors (N, D); their dot product is the similarity of two images."""
        descriptors = []
        for path in image_paths:
            with Image.open(path) as image:
                descriptor = self.model(self.transform(image.convert("RGB"))[None].cuda())[0]
            descriptors.append(torch.nn.functional.normalize(descriptor, dim=0).float().cpu().numpy())
        return np.stack(descriptors)
