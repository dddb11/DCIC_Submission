from typing import List, Optional
import torch.nn as nn
from .mask_classification_loss import MaskClassificationLoss
from .lightning_module import LightningModule

class MaskClassificationPanopticSegAfterCls(LightningModule):
    def __init__(
            self,
            network: nn.Module,
            img_size: tuple[int, int],
            num_classes: int,
            stuff_classes: list[int],
            attn_mask_annealing_enabled: bool,
            attn_mask_annealing_start_steps: Optional[list[int]] = None,
            attn_mask_annealing_end_steps: Optional[list[int]] = None,
            lr: float = 1e-4,
            llrd: float = 0.8,
            weight_decay: float = 0.05,
            num_points: int = 12544,
            oversample_ratio: float = 3.0,
            importance_sample_ratio: float = 0.75,
            poly_power: float = 0.9,
            warmup_steps: List[int] = [500, 1000],
            no_object_coefficient: float = 0.1,
            mask_coefficient: float = 5.0,
            dice_coefficient: float = 5.0,
            class_coefficient: float = 2.0,
            mask_thresh: float = 0.5,
            overlap_thresh: float = 0.8,
            ckpt_path: Optional[str] = None,
            load_ckpt_class_head: bool = True,
    ):
        super().__init__(
            network=network,
            img_size=img_size,
            num_classes=num_classes,
            attn_mask_annealing_enabled=attn_mask_annealing_enabled,
            attn_mask_annealing_start_steps=attn_mask_annealing_start_steps,
            attn_mask_annealing_end_steps=attn_mask_annealing_end_steps,
            lr=lr,
            llrd=llrd,
            weight_decay=weight_decay,
            poly_power=poly_power,
            warmup_steps=warmup_steps,
            ckpt_path=ckpt_path,
            load_ckpt_class_head=load_ckpt_class_head,
        )

        self.save_hyperparameters(ignore=["_class_path"])
        self.mask_thresh = mask_thresh
        self.overlap_thresh = overlap_thresh
        self.stuff_classes = stuff_classes

        self.criterion = MaskClassificationLoss(
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            num_labels=num_classes,
            no_object_coefficient=no_object_coefficient,
        )

    def training_step(self, batch, batch_idx):
        return super().training_step(batch, batch_idx)