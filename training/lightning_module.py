from typing import Optional

import lightning
import torch
import torch.nn as nn
from torch.optim import AdamW
from .two_stage_warmup_poly_schedule import TwoStageWarmupPolySchedule


class LightningModule(lightning.LightningModule):
    def __init__(
            self,
            network: nn.Module,
            img_size: tuple[int, int],
            num_classes: int,
            attn_mask_annealing_enabled: bool,
            attn_mask_annealing_start_steps: Optional[list[int]],
            attn_mask_annealing_end_steps: Optional[list[int]],
            lr: float,
            llrd: float,
            weight_decay: float,
            poly_power: float,
            warmup_steps: tuple[int, int],
            ckpt_path=None,
            load_ckpt_class_head=True,
            ignore_idx=255,
    ):
        super().__init__()

        self.network = network
        self.img_size = img_size
        self.num_classes = num_classes
        self.ignore_idx = ignore_idx
        self.attn_mask_annealing_enabled = attn_mask_annealing_enabled
        self.attn_mask_annealing_start_steps = attn_mask_annealing_start_steps
        self.attn_mask_annealing_end_steps = attn_mask_annealing_end_steps
        self.lr = lr
        self.llrd = llrd
        self.weight_decay = weight_decay
        self.poly_power = poly_power
        self.warmup_steps = warmup_steps

        self.strict_loading = False

        if ckpt_path:
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            if "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
            ckpt = {k: v for k, v in ckpt.items() if "criterion.empty_weight" not in k}
            if not load_ckpt_class_head:
                ckpt = {k: v for k, v in ckpt.items() if "class_head" not in k and "class_predictor" not in k}

            incompatible_keys = self.load_state_dict(ckpt, strict=False)
            if incompatible_keys.missing_keys:
                print(f"Missing keys: {incompatible_keys.missing_keys}")

        self.log = torch.compiler.disable(self.log)

    def forward(self, imgs):
        x = torch.stack(imgs, dim=0) if isinstance(imgs, list) else imgs
        x = x.float() / 255.0
        return self.network(x)

    def training_step(self, batch, batch_idx):
        imgs, targets = batch
        mask_logits_per_block, class_logits_per_block, image_class_logits = self(imgs)

        losses_all_blocks = {}
        for i, (mask_logits, class_logits) in enumerate(list(zip(mask_logits_per_block, class_logits_per_block))):
            losses = self.criterion(
                masks_queries_logits=mask_logits,
                class_queries_logits=class_logits,
                targets=targets,
            )
            block_postfix = self.block_postfix(i)
            losses = {f"{key}{block_postfix}": value for key, value in losses.items()}
            losses_all_blocks |= losses

        if image_class_logits is not None:
            image_labels = torch.tensor([x['labels'][0] for x in targets], device=image_class_logits.device,
                                        dtype=torch.long)
            image_loss = nn.functional.cross_entropy(image_class_logits, image_labels)
            losses_all_blocks["image_classification"] = image_loss

        return self.criterion.loss_total(losses_all_blocks, self.log)

    def block_postfix(self, block_idx):
        if not self.network.masked_attn_enabled:
            return ""
        return f"_block_{-self.network.num_blocks + block_idx + 1}" if block_idx != self.network.num_blocks else ""

    def configure_optimizers(self):
        encoder_param_names = {n for n, _ in self.network.encoder.backbone.named_parameters()}
        backbone_param_groups, other_param_groups = [], []
        backbone_blocks = len(self.network.encoder.backbone.blocks)
        for name, param in reversed(list(self.named_parameters())):
            lr = self.lr
            if name.replace("network.encoder.backbone.", "") in encoder_param_names:
                name_list = name.split(".")
                block_i = 0
                for i, key in enumerate(name_list):
                    if key == "blocks":
                        block_i = int(name_list[i + 1])
                lr *= self.llrd ** (backbone_blocks - 1 - block_i)
                backbone_param_groups.append({"params": [param], "lr": lr, "name": name})
            else:
                other_param_groups.append({"params": [param], "lr": self.lr, "name": name})

        optimizer = AdamW(backbone_param_groups + other_param_groups, weight_decay=self.weight_decay)
        scheduler = TwoStageWarmupPolySchedule(
            optimizer,
            num_backbone_params=len(backbone_param_groups),
            warmup_steps=self.warmup_steps,
            total_steps=self.trainer.estimated_stepping_batches,
            poly_power=self.poly_power
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def to_per_pixel_preds_panoptic(self, mask_logits_list, class_logits, stuff_classes, mask_thresh, overlap_thresh):
        scores, classes = class_logits.softmax(dim=-1).max(-1)
        preds_list = []
        for i in range(len(mask_logits_list)):
            preds = -torch.ones((*mask_logits_list[i].shape[-2:], 2), dtype=torch.long, device=class_logits.device)
            preds[:, :, 0] = self.num_classes
            keep = classes[i].ne(class_logits.shape[-1] - 1) & (scores[i] > mask_thresh)
            if not keep.any():
                preds_list.append(preds)
                continue
            masks = mask_logits_list[i].sigmoid()
            segments = -torch.ones(*masks.shape[-2:], dtype=torch.long, device=class_logits.device)
            mask_ids = (scores[i][keep][..., None, None] * masks[keep]).argmax(0)
            stuff_segment_ids, segment_id = {}, 0
            segment_and_class_ids = []
            for k, class_id in enumerate(classes[i][keep].tolist()):
                orig_mask = masks[keep][k] >= 0.5
                new_mask = mask_ids == k
                final_mask = orig_mask & new_mask
                if orig_mask.sum().item() == 0 or new_mask.sum().item() == 0 or final_mask.sum().item() == 0 or new_mask.sum().item() / orig_mask.sum().item() < overlap_thresh:
                    continue
                if class_id in stuff_classes:
                    if class_id in stuff_segment_ids:
                        segments[final_mask] = stuff_segment_ids[class_id]
                        continue
                    else:
                        stuff_segment_ids[class_id] = segment_id
                segments[final_mask] = segment_id
                segment_and_class_ids.append((segment_id, class_id))
                segment_id += 1
            for segment_id, class_id in segment_and_class_ids:
                segment_mask = segments == segment_id
                preds[:, :, 0] = torch.where(segment_mask, class_id, preds[:, :, 0])
                preds[:, :, 1] = torch.where(segment_mask, segment_id, preds[:, :, 1])
            preds_list.append(preds)
        return preds_list

    def on_save_checkpoint(self, checkpoint):
        checkpoint["state_dict"] = {k.replace("._orig_mod", ""): v for k, v in checkpoint["state_dict"].items()}
