from __future__ import annotations

import csv
import json
import math
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import yaml
from timm.data import Mixup
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from torch import nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


@dataclass
class ExperimentConfig:
    experiment_name: str = "mobilevit_cifar100"
    run_name: str = "mobilevit_run"
    seed: int = 42

    dataset: str = "cifar100"
    data_dir: str = "./data"
    output_dir: str = "./runs"
    mlflow_tracking_uri: str = "./mlruns"

    model_name: str = "mobilevit_xxs.cvnets_in1k"
    pretrained: bool = True
    num_classes: int = 100
    image_size: int = 256

    batch_size: int = 128
    eval_batch_size: int = 256
    num_workers: int = 4

    epochs: int = 30
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 3

    label_smoothing: float = 0.1
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    random_erase_prob: float = 0.0
    auto_augment: str = "none"
    drop_path_rate: float = 0.0

    amp: bool = True
    channels_last: bool = True
    grad_clip_norm: float | None = 1.0
    save_every: int = 5
    device: str = "auto"


class SubsetWithTransform(Dataset):
    def __init__(self, base_subset: Dataset, transform: transforms.Compose) -> None:
        self.base_subset = base_subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_subset)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        image, target = self.base_subset[index]
        image = self.transform(image)
        return image, target


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def load_config(config_path: str | Path) -> ExperimentConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    default_cfg = asdict(ExperimentConfig())
    default_cfg.update(raw_cfg)
    return ExperimentConfig(**default_cfg)


def save_yaml(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_history_csv(history: List[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return

    fieldnames = list(history[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


def plot_history(history: List[Dict[str, Any]], path: str | Path) -> None:
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_top1"] for row in history]
    val_acc = [row["val_top1"] for row in history]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, label="train_top1")
    plt.plot(epochs, val_acc, label="val_top1")
    plt.xlabel("epoch")
    plt.ylabel("top1 accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def get_device(cfg: ExperimentConfig) -> torch.device:
    if cfg.device == "cpu":
        return torch.device("cpu")
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in config, but torch.cuda.is_available() == False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1, 5)) -> List[float]:
    maxk = min(max(topk), output.size(1))
    batch_size = target.size(0)

    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    results: List[float] = []
    for k in topk:
        kk = min(k, output.size(1))
        correct_k = correct[:kk].reshape(-1).float().sum(0, keepdim=True)
        results.append(float(correct_k.mul_(100.0 / batch_size).item()))
    return results


def build_transforms(cfg: ExperimentConfig) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transforms: List[Any] = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((cfg.image_size, cfg.image_size), interpolation=InterpolationMode.BICUBIC),
    ]

    auto_aug = cfg.auto_augment.lower().strip()
    if auto_aug == "randaugment":
        train_transforms.append(transforms.RandAugment(num_ops=2, magnitude=9))
    elif auto_aug == "autoaugment":
        train_transforms.append(transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10))
    elif auto_aug == "trivialaugment":
        train_transforms.append(transforms.TrivialAugmentWide())
    elif auto_aug != "none":
        raise ValueError(
            "Unsupported auto_augment value. Use one of: none, randaugment, autoaugment, trivialaugment"
        )

    train_transforms.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )

    if cfg.random_erase_prob > 0.0:
        train_transforms.append(transforms.RandomErasing(p=cfg.random_erase_prob))

    eval_transforms = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )

    return transforms.Compose(train_transforms), eval_transforms


def build_dataloaders(
    cfg: ExperimentConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader, Mixup | None, List[str]]:
    if cfg.dataset.lower() != "cifar100":
        raise ValueError("This implementation supports only dataset=cifar100")

    data_dir = Path(cfg.data_dir)
    train_transform, eval_transform = build_transforms(cfg)

    full_train_base = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=None)
    test_dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=eval_transform)

    generator = torch.Generator().manual_seed(cfg.seed)
    train_base, val_base = random_split(full_train_base, [45000, 5000], generator=generator)

    train_dataset = SubsetWithTransform(train_base, train_transform)
    val_dataset = SubsetWithTransform(val_base, eval_transform)

    persistent_workers = cfg.num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=persistent_workers,
    )

    mixup_fn = None
    if cfg.mixup_alpha > 0.0 or cfg.cutmix_alpha > 0.0:
        mixup_fn = Mixup(
            mixup_alpha=cfg.mixup_alpha,
            cutmix_alpha=cfg.cutmix_alpha,
            prob=1.0,
            switch_prob=0.0,
            mode="batch",
            label_smoothing=cfg.label_smoothing,
            num_classes=cfg.num_classes,
        )

    class_names = full_train_base.classes
    return train_loader, val_loader, test_loader, mixup_fn, class_names


def build_model(cfg: ExperimentConfig) -> nn.Module:
    model = timm.create_model(
        cfg.model_name,
        pretrained=cfg.pretrained,
        num_classes=cfg.num_classes,
        drop_path_rate=cfg.drop_path_rate,
    )
    return model


def build_optimizer(cfg: ExperimentConfig, model: nn.Module) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    optim_name = cfg.optimizer.lower().strip()

    if optim_name == "adamw":
        return AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if optim_name == "sgd":
        return SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay, nesterov=True)

    raise ValueError("Unsupported optimizer. Use adamw or sgd")


def build_scheduler(cfg: ExperimentConfig, optimizer: torch.optim.Optimizer) -> LambdaLR:
    if cfg.scheduler.lower().strip() != "cosine":
        raise ValueError("Only cosine scheduler is implemented")

    def lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < cfg.warmup_epochs:
            return float(epoch_idx + 1) / float(max(cfg.warmup_epochs, 1))

        progress = (epoch_idx - cfg.warmup_epochs) / float(max(cfg.epochs - cfg.warmup_epochs, 1))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_factor = cfg.min_lr / cfg.lr
        return min_factor + (1.0 - min_factor) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_criterion(cfg: ExperimentConfig) -> nn.Module:
    if cfg.mixup_alpha > 0.0 or cfg.cutmix_alpha > 0.0:
        return SoftTargetCrossEntropy()
    if cfg.label_smoothing > 0.0:
        return LabelSmoothingCrossEntropy(smoothing=cfg.label_smoothing)
    return nn.CrossEntropyLoss()


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def autocast_context(device: torch.device, use_amp: bool):
    if device.type == "cuda" and use_amp:
        return torch.cuda.amp.autocast()
    return nullcontext()