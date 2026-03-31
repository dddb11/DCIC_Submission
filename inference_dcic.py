#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import json
import yaml
import torch
import numpy as np
import argparse
import importlib
import warnings
import albumentations as albu
from albumentations.pytorch import ToTensorV2
import cv2

from pathlib import Path
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from pycocotools import mask as mask_utils

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

class ImageDirDataset(Dataset):
    def __init__(self, image_dir: str, img_size=None):
        self.image_dir = Path(image_dir)
        if not self.image_dir.exists():
            raise FileNotFoundError(f"image_dir 不存在: {image_dir}")

        self.img_paths = [
            p for p in sorted(self.image_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        if not self.img_paths:
            raise RuntimeError(f"目录下没有图片: {image_dir}")

        self.img_size = img_size

    def __len__(self):
        return len(self.img_paths)

    def _to_tensor_0_1(self, img: Image.Image) -> torch.Tensor:
        arr = np.array(img).astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]

        img = Image.open(img_path).convert("RGB")
        img_np = np.array(img)
        orig_h, orig_w = img_np.shape[:2]

        if self.img_size is not None:
            if isinstance(self.img_size, int):
                target_h = target_w = self.img_size
            else:
                target_h, target_w = int(self.img_size[0]), int(self.img_size[1])

            transform = albu.Resize(height=target_h, width=target_w, p=1.0)
            img_np = transform(image=img_np)["image"]

        x = self._to_tensor_0_1(img_np)

        return {
            "image": x,
            "image_name": img_path.name,
            "orig_size_hw": (orig_h, orig_w),
            "image_path": str(img_path),
        }

    def _to_tensor_0_1(self, arr: np.ndarray) -> torch.Tensor:
        arr = arr.astype(np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)


def collate_fn(batch):
    return batch

def build_model_from_config(config_path: str, checkpoint_path: str, device: torch.device):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    warnings.filterwarnings(
        "ignore",
        message=r".*Attribute 'network' is an instance of nn\.Module and is already saved during checkpointing.*",
    )

    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    inferred_img_size = data_cfg.get("init_args", {}).get("img_size", None)
    if inferred_img_size is None:
        inferred_img_size = model_cfg.get("init_args", {}).get("img_size", None)

    inferred_num_classes = data_cfg.get("init_args", {}).get("num_classes", None)

    # encoder
    encoder_cfg = model_cfg["init_args"]["network"]["init_args"]["encoder"]
    encoder_module_name, encoder_class_name = encoder_cfg["class_path"].rsplit(".", 1)
    encoder_cls = getattr(importlib.import_module(encoder_module_name), encoder_class_name)

    encoder_init_args = dict(encoder_cfg.get("init_args", {}))
    if "img_size" not in encoder_init_args:
        encoder_init_args["img_size"] = inferred_img_size
    encoder = encoder_cls(**encoder_init_args)

    # network
    network_cfg = model_cfg["init_args"]["network"]
    network_module_name, network_class_name = network_cfg["class_path"].rsplit(".", 1)
    network_cls = getattr(importlib.import_module(network_module_name), network_class_name)
    network_kwargs = {k: v for k, v in network_cfg["init_args"].items() if k != "encoder"}

    if inferred_num_classes is None:
        inferred_num_classes = network_kwargs.get("num_classes", None)

    network_kwargs = dict(network_kwargs)
    network_kwargs["masked_attn_enabled"] = False
    network_kwargs["num_classes"] = inferred_num_classes
    network_kwargs["encoder"] = encoder

    network = network_cls(**network_kwargs)

    # lightning module
    lit_module_name, lit_class_name = model_cfg["class_path"].rsplit(".", 1)
    lit_cls = getattr(importlib.import_module(lit_module_name), lit_class_name)
    model_kwargs = {k: v for k, v in model_cfg.get("init_args", {}).items() if k != "network"}

    stuff_classes = config.get("data", {}).get("init_args", {}).get("stuff_classes", None)
    if stuff_classes is None:
        raise ValueError("需要 stuff_classes，但 config['data']['init_args']['stuff_classes'] 未找到")
    model_kwargs["stuff_classes"] = stuff_classes

    if "img_size" not in model_kwargs:
        model_kwargs["img_size"] = inferred_img_size
    if "num_classes" not in model_kwargs:
        model_kwargs["num_classes"] = inferred_num_classes
    model_kwargs["network"] = network

    model = lit_cls(**model_kwargs)

    print(f"加载检查点: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[load_state_dict] missing keys: {len(missing)}")
    if unexpected:
        print(f"[load_state_dict] unexpected keys: {len(unexpected)}")

    model = model.to(device).eval()
    return model, inferred_img_size


def binary_mask_to_rle_json(binary_mask: np.ndarray) -> str:
    """
    binary_mask: [H, W], 值为 0/1
    返回 COCO RLE 的 json string
    """
    binary_mask = binary_mask.astype(np.uint8)
    mask_fortran = np.asfortranarray(binary_mask)
    rle_dict = mask_utils.encode(mask_fortran)
    if isinstance(rle_dict["counts"], bytes):
        rle_dict["counts"] = rle_dict["counts"].decode("utf-8")
    return json.dumps(rle_dict, ensure_ascii=False)


@torch.no_grad()
def export_predictions_to_csv(
        model,
        image_dir: str,
        output_csv: str,
        device: torch.device,
        batch_size: int,
        num_workers: int,
        img_size=None,
        label_value: int = 0,
):
    ds = ImageDirDataset(image_dir=image_dir, img_size=img_size)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    base_model = model.module if hasattr(model, "module") else model

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "label", "location", "explanation"])

        for batch in tqdm(dl, total=len(dl), desc="ExportCSV"):
            imgs = [b["image"].to(device, non_blocking=True) for b in batch]
            x = torch.stack(imgs, dim=0)  # [B,3,H,W]

            mask_logits_per_layer, class_logits_per_layer, image_class_logits = base_model.network(x)

            last_mask_logits = mask_logits_per_layer[-1]
            last_class_logits = class_logits_per_layer[-1]

            for i, b in enumerate(batch):
                label_value = torch.argmax(image_class_logits[i]).item()
                orig_h, orig_w = b["orig_size_hw"]

                mask_logits_up = F.interpolate(
                    last_mask_logits[i:i + 1],
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False
                )

                pred = base_model.to_per_pixel_preds_panoptic(
                    mask_logits_up,
                    last_class_logits[i:i + 1],
                    [0, 1],
                    0.5,
                    0.8,
                )

                pred_orig = pred[0][..., 0].cpu().numpy().astype(np.uint8)

                pr = (pred_orig != 2).astype(np.uint8)

                if label_value == 0:
                    pr = np.zeros_like(pr)

                rle_str = binary_mask_to_rle_json(pr)
                writer.writerow([
                    b["image_name"],
                    label_value,
                    rle_str,
                    "",
                ])

    print(f"\n已导出 csv: {output_csv}")
    print(f"样本数: {len(ds)}")


def main():
    parser = argparse.ArgumentParser("Run model inference and export csv")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/bisai/bisai_large_518_seg_after_cls.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="待预测图片目录",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="输出 csv 路径",
    )

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument(
        "--img_size",
        type=int,
        default=0,
        help="强制正方形 resize 边长；=0 则用 config 推断 img_size；推断不到则不 resize",
    )
    parser.add_argument(
        "--label",
        type=int,
        default=0,
        help="csv 中写入的 label，默认 0",
    )

    args = parser.parse_args()

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )

    model, inferred_img_size = build_model_from_config(args.config, args.checkpoint, device)

    if args.img_size and args.img_size > 0:
        img_size = args.img_size
    else:
        img_size = inferred_img_size

    export_predictions_to_csv(
        model=model,
        image_dir=args.image_dir,
        output_csv=args.output_csv,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=img_size,
        label_value=args.label,
    )


if __name__ == "__main__":
    main()
