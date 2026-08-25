from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms

from src.utils import rgb_to_yuv


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


class ImageFolderDataset(Dataset[Tensor]):
    def __init__(
        self,
        root: str | Path,
        image_size: int,
        image_paths: Sequence[Path] | None = None,
        color_mode: str = "rgb",
        uv_offset: float = 0.5,
        multi_scale: bool = False,
        max_short_side: int = 512,
    ) -> None:
        self.root = Path(root)
        self.image_paths = list(image_paths) if image_paths is not None else collect_image_paths(self.root)
        if not self.image_paths:
            raise FileNotFoundError(f"No image files found in: {self.root}")
        self.color_mode = color_mode.lower()
        self.uv_offset = uv_offset

        if multi_scale:
            # 多尺度训练：按短边 cap 到 max_short_side（保持宽高比），
            # 最终目标尺寸由 collate_fn 在每个 batch 随机决定。
            self.transform = transforms.Compose(
                [
                    transforms.Resize(max_short_side),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                ]
            )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tensor:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
            if self.color_mode == "yuv":
                tensor = rgb_to_yuv(tensor.unsqueeze(0), uv_offset=self.uv_offset).squeeze(0)
            return tensor
