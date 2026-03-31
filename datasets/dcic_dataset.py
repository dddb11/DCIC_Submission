# ---------------------------------------------------------------
# © 2026 Your Name or Organization. All rights reserved.
# Licensed under the MIT License.
# ---------------------------------------------------------------

import os
import json
import random
from typing import Optional, Callable, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset
import albumentations as albu
from albumentations.pytorch import ToTensorV2

from .lightning_data_module import LightningDataModule


class DcicTransform:
    """Transforms for DCIC mask dataset (albumentations)."""

    def __init__(self, output_size: tuple[int, int] = (512, 512)):
        self.output_size = output_size

    def get_train_transform(self) -> albu.Compose:
        return albu.Compose([
            albu.Resize(height=self.output_size[0], width=self.output_size[1], p=1),
            albu.HorizontalFlip(p=0.5),
            albu.VerticalFlip(p=0.5),
            albu.RandomBrightnessContrast(
                brightness_limit=(-0.1, 0.1),
                contrast_limit=0.1,
                p=1.0,
            ),
            albu.ImageCompression(quality_lower=50, quality_upper=100, p=0.2),
            albu.RandomRotate90(p=0.5),
            albu.GaussianBlur(blur_limit=(3, 21), p=0.2),
            ToTensorV2(),
        ])

    def get_test_transform(self) -> albu.Compose:
        return albu.Compose([
            albu.Resize(height=self.output_size[0], width=self.output_size[1], p=1.0),
            ToTensorV2(),
        ])


def _is_negative_mask(mask_item) -> bool:
    if mask_item is None:
        return True
    if isinstance(mask_item, str) and mask_item.strip().lower() == "negative":
        return True
    return False


def _read_image_rgb(path: str) -> np.ndarray:
    try:
        return np.array(Image.open(path).convert("RGB"))
    except Exception:
        raise


def _read_mask_binary(path: str) -> np.ndarray:
    """Read mask image and return uint8 binary mask {0,1}."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Mask not found or unreadable: {path}")

    if m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)

    max_val = m.max()
    if max_val == 1:
        m = (m > 0).astype(np.uint8)
    elif max_val == 255:
        m = (m > 250).astype(np.uint8)
    else:
        print(f"Warning: Unexpected max value {max_val} in mask {path}, treating >0 as foreground")
        m = (m > 0).astype(np.uint8)

    return m


class DcicMaskDataset(TorchDataset):
    """
    Training dataset from JSON:
    [
      ["/abs/path/to/image.png", "/abs/path/to/mask.png"],
      ["/abs/path/to/image.jpg", "Negative"],
      ...
    ]
    """

    def __init__(
        self,
        json_path: str,
        root_dir: str = "",
        transforms: Optional[Callable] = None,
        img_size: tuple[int, int] = (512, 512),
        interval: Optional[tuple[bool]] = None,
        training: bool = False,
    ):
        self.json_path = json_path
        self.root_dir = root_dir
        self.transforms = transforms
        self.img_size = img_size
        self.samples = []
        self.training = training
        self.interval = interval
        self._load_json(json_path)

    def _maybe_join(self, p: str) -> str:
        if not isinstance(p, str):
            return p
        if os.path.isabs(p):
            return p
        return os.path.join(self.root_dir, p)

    def _load_json(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSON file not found at {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if self.interval is None:
            iterable = data
        else:
            from itertools import cycle
            iterable = [
                item for item, keep in zip(data, cycle(self.interval))
                if keep
            ]

        for item in iterable:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Bad item in json (expect [img, mask]): {item}")
            img_p, mask_p = item
            self.samples.append({
                "image": img_p,
                "mask": mask_p,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        max_retry = 10
        for _ in range(max_retry):
            sample = self.samples[index]
            image_path = self._maybe_join(sample["image"])
            mask_item = sample["mask"]

            try:
                image = _read_image_rgb(image_path)

                if _is_negative_mask(mask_item):
                    mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    label = 0
                else:
                    mask_path = self._maybe_join(mask_item)
                    if (not isinstance(mask_path, str)) or (not os.path.exists(mask_path)):
                        mask = np.zeros(image.shape[:2], dtype=np.uint8)
                        label = 0
                    else:
                        mask = _read_mask_binary(mask_path)
                        if mask.shape[:2] != image.shape[:2]:
                            mask = cv2.resize(
                                mask,
                                (image.shape[1], image.shape[0]),
                                interpolation=cv2.INTER_NEAREST
                            )
                        label = 1

                if self.transforms is not None:
                    transformed = self.transforms(image=image, mask=mask)
                    image = transformed["image"]
                    mask = transformed["mask"]
                else:
                    image = ToTensorV2()(image=image)["image"]

                if isinstance(mask, np.ndarray):
                    mask = torch.from_numpy(mask)

                if mask.ndim == 2:
                    mask = mask.unsqueeze(0)
                elif mask.ndim == 3 and mask.shape[0] != 1:
                    if mask.shape[-1] == 1:
                        mask = mask.permute(2, 0, 1)

                label = int(mask.max().item() > 0)

                target = {
                    "masks": mask.to(torch.uint8),
                    "file_name": "/".join(image_path.split(os.sep)[-2:]),
                    "labels": torch.tensor([label], dtype=torch.long),
                    "is_crowd": torch.tensor([False]),
                }
                return image, target

            except Exception:
                index = random.randint(0, len(self.samples) - 1)

        raise RuntimeError(f"连续 {max_retry} 次都读取失败")


class DcicDataModule(LightningDataModule):
    """
    LightningDataModule for training only.
    """

    def __init__(
        self,
        path: str,   # train json path
        root_dir: str = "",
        num_workers: int = 4,
        batch_size: int = 16,
        stuff_classes: list[int] = None,
        img_size: tuple[int, int] = (512, 512),
        num_classes: int = 2,
    ) -> None:
        if stuff_classes is None:
            stuff_classes = []

        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            num_classes=num_classes,
            img_size=img_size,
            check_empty_targets=False,
        )
        self.save_hyperparameters(ignore=["_class_path"])
        self.root_dir = root_dir
        self.transforms = DcicTransform(output_size=self.img_size)

    def setup(self, stage: Union[str, None] = None) -> None:
        # 仅初始化训练集
        self.train_dataset = DcicMaskDataset(
            json_path=self.path,
            root_dir=self.root_dir,
            transforms=self.transforms.get_train_transform(),
            img_size=self.img_size,
            interval=None,
            training=True,
        )
        return self

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            collate_fn=self.train_collate,
            **self.dataloader_kwargs,
        )