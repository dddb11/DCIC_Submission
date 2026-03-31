import os
import logging
import torch
import warnings
from lightning.pytorch import cli
from lightning.pytorch.callbacks import ModelSummary, LearningRateMonitor, ModelCheckpoint
from gitignore_parser import parse_gitignore

from training.lightning_module import LightningModule
from datasets.lightning_data_module import LightningDataModule


class LightningCLI(cli.LightningCLI):
    def __init__(self, *args, **kwargs):
        logging.getLogger().setLevel(logging.INFO)
        torch.set_float32_matmul_precision("medium")
        # 忽略验证集相关的警告
        warnings.filterwarnings("ignore", message=r".*logging on epoch level in distributed setting.*")
        super().__init__(*args, **kwargs)

    def add_arguments_to_parser(self, parser):
        parser.add_argument("--compile_disabled", action="store_true")
        parser.link_arguments("data.init_args.num_classes", "model.init_args.num_classes")
        parser.link_arguments("data.init_args.num_classes", "model.init_args.network.init_args.num_classes")
        parser.link_arguments("data.init_args.stuff_classes", "model.init_args.stuff_classes")
        parser.link_arguments("data.init_args.img_size", "model.init_args.img_size")
        parser.link_arguments("data.init_args.img_size", "model.init_args.network.init_args.img_size")
        parser.link_arguments("data.init_args.img_size", "model.init_args.network.init_args.encoder.init_args.img_size")
        parser.link_arguments("model.init_args.ckpt_path",
                              "model.init_args.network.init_args.encoder.init_args.ckpt_path")

    def fit(self, model, **kwargs):
        if hasattr(self.trainer.logger.experiment, "log_code"):
            is_gitignored = parse_gitignore(".gitignore")
            include_fn = lambda path: path.endswith(".py") or path.endswith(".yaml")
            self.trainer.logger.experiment.log_code(".", include_fn=include_fn, exclude_fn=is_gitignored)

        if not self.config[self.config["subcommand"]]["compile_disabled"]:
            model = torch.compile(model)

        self.trainer.fit(model, **kwargs)


def cli_main():
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    LightningCLI(
        LightningModule,
        LightningDataModule,
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_callback=None,
        seed_everything_default=0,
        trainer_defaults={
            "precision": "16-mixed",
            "enable_model_summary": False,
            "limit_val_batches": 0,
            "callbacks": [
                ModelSummary(max_depth=3),
                LearningRateMonitor(logging_interval="epoch"),
                ModelCheckpoint(
                    save_top_k=1,
                    monitor="epoch",  # 改为按 epoch 监控
                    mode="max",
                    save_last=False,
                    filename="epoch-{epoch:02d}",
                    auto_insert_metric_name=False,
                ),
            ],
            "devices": 1,
            "gradient_clip_val": 0.01,
            "gradient_clip_algorithm": "norm",
        },
    )


if __name__ == "__main__":
    cli_main()