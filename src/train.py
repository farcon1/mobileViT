from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import mlflow
import torch
from sklearn.metrics import classification_report
from tqdm import tqdm

from common import (
    AverageMeter,
    ExperimentConfig,
    accuracy,
    autocast_context,
    build_criterion,
    build_dataloaders,
    build_model,
    build_optimizer,
    build_scheduler,
    count_trainable_params,
    get_device,
    load_config,
    plot_history,
    save_history_csv,
    save_json,
    save_yaml,
    set_seed,
)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool,
    channels_last: bool,
    mixup_fn,
    grad_clip_norm: float | None,
) -> Dict[str, float]:
    model.train()

    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    pbar = tqdm(loader, desc="train", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        hard_targets = targets.to(device, non_blocking=True)

        if channels_last and device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)

        if mixup_fn is not None:
            images, targets = mixup_fn(images, hard_targets)
        else:
            targets = hard_targets

        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()

        if grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        acc1, acc5 = accuracy(outputs.detach(), hard_targets, topk=(1, 5))

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1, batch_size)
        top5_meter.update(acc5, batch_size)

        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            top1=f"{top1_meter.avg:.2f}",
            top5=f"{top5_meter.avg:.2f}",
        )

    return {
        "loss": loss_meter.avg,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    collect_predictions: bool = False,
) -> Dict[str, Any]:
    model.eval()

    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    all_targets: List[int] = []
    all_preds: List[int] = []

    pbar = tqdm(loader, desc="eval", leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if channels_last and device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)

        with autocast_context(device, use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(acc1, batch_size)
        top5_meter.update(acc5, batch_size)

        if collect_predictions:
            preds = outputs.argmax(dim=1)
            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            top1=f"{top1_meter.avg:.2f}",
            top5=f"{top5_meter.avg:.2f}",
        )

    result: Dict[str, Any] = {
        "loss": loss_meter.avg,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
    }

    if collect_predictions:
        result["targets"] = all_targets
        result["preds"] = all_preds

    return result


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    cfg: ExperimentConfig,
    metrics: Dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": asdict(cfg),
            "metrics": metrics,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    device = get_device(cfg)
    use_amp = bool(cfg.amp and device.type == "cuda")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.output_dir) / f"{timestamp}_{cfg.run_name}"
    checkpoint_dir = run_dir / "checkpoints"
    artifact_dir = run_dir / "artifacts"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg_path = run_dir / "resolved_config.yaml"
    save_yaml(asdict(cfg), resolved_cfg_path)

    train_loader, val_loader, test_loader, mixup_fn, class_names = build_dataloaders(cfg)
    model = build_model(cfg).to(device)

    if cfg.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    criterion_train = build_criterion(cfg)
    criterion_eval = torch.nn.CrossEntropyLoss()

    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    history: List[Dict[str, Any]] = []
    best_val_top1 = -1.0
    best_ckpt_path = checkpoint_dir / "best.pt"

    trainable_params = count_trainable_params(model)

    with mlflow.start_run(run_name=cfg.run_name):
        scalar_params = {}
        for k, v in asdict(cfg).items():
            if isinstance(v, (str, int, float, bool)):
                scalar_params[k] = v
        scalar_params["trainable_params"] = trainable_params
        mlflow.log_params(scalar_params)
        mlflow.log_artifact(str(resolved_cfg_path))

        total_start = time.time()

        for epoch in range(cfg.epochs):
            epoch_start = time.time()

            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion_train,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                use_amp=use_amp,
                channels_last=cfg.channels_last,
                mixup_fn=mixup_fn,
                grad_clip_norm=cfg.grad_clip_norm,
            )

            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion_eval,
                device=device,
                use_amp=use_amp,
                channels_last=cfg.channels_last,
                collect_predictions=False,
            )

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            epoch_time = time.time() - epoch_start

            row = {
                "epoch": epoch + 1,
                "lr": current_lr,
                "train_loss": train_metrics["loss"],
                "train_top1": train_metrics["top1"],
                "train_top5": train_metrics["top5"],
                "val_loss": val_metrics["loss"],
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
                "epoch_seconds": epoch_time,
            }
            history.append(row)

            mlflow.log_metrics(
                {
                    "train_loss": train_metrics["loss"],
                    "train_top1": train_metrics["top1"],
                    "train_top5": train_metrics["top5"],
                    "val_loss": val_metrics["loss"],
                    "val_top1": val_metrics["top1"],
                    "val_top5": val_metrics["top5"],
                    "lr": current_lr,
                    "epoch_seconds": epoch_time,
                },
                step=epoch + 1,
            )

            print(
                f"epoch {epoch + 1:02d}/{cfg.epochs:02d} | "
                f"lr={current_lr:.6f} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"train_top1={train_metrics['top1']:.2f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_top1={val_metrics['top1']:.2f} | "
                f"time={epoch_time:.1f}s"
            )

            if val_metrics["top1"] > best_val_top1:
                best_val_top1 = val_metrics["top1"]
                save_checkpoint(
                    best_ckpt_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch + 1,
                    cfg,
                    metrics={"best_val_top1": best_val_top1},
                )

            if (epoch + 1) % cfg.save_every == 0:
                save_checkpoint(
                    checkpoint_dir / f"epoch_{epoch + 1:03d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch + 1,
                    cfg,
                    metrics={"val_top1": val_metrics["top1"]},
                )

        total_train_seconds = time.time() - total_start

        history_csv_path = artifact_dir / "history.csv"
        history_plot_path = artifact_dir / "learning_curves.png"
        save_history_csv(history, history_csv_path)
        plot_history(history, history_plot_path)

        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion_eval,
            device=device,
            use_amp=use_amp,
            channels_last=cfg.channels_last,
            collect_predictions=True,
        )

        report = classification_report(
            test_metrics["targets"],
            test_metrics["preds"],
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        final_metrics = {
            "best_val_top1": best_val_top1,
            "test_loss": float(test_metrics["loss"]),
            "test_top1": float(test_metrics["top1"]),
            "test_top5": float(test_metrics["top5"]),
            "trainable_params": int(trainable_params),
            "total_train_seconds": float(total_train_seconds),
            "best_checkpoint": str(best_ckpt_path),
        }

        final_metrics_path = artifact_dir / "final_metrics.json"
        classification_report_path = artifact_dir / "classification_report.json"

        save_json(final_metrics, final_metrics_path)
        save_json(report, classification_report_path)

        mlflow.log_metrics(
            {
                "best_val_top1": best_val_top1,
                "test_loss": test_metrics["loss"],
                "test_top1": test_metrics["top1"],
                "test_top5": test_metrics["top5"],
                "total_train_seconds": total_train_seconds,
            }
        )
        mlflow.log_artifact(str(history_csv_path))
        mlflow.log_artifact(str(history_plot_path))
        mlflow.log_artifact(str(final_metrics_path))
        mlflow.log_artifact(str(classification_report_path))
        mlflow.log_artifact(str(best_ckpt_path))

        print("\nTraining finished.")
        print(f"Best val top1: {best_val_top1:.2f}")
        print(f"Test top1:     {test_metrics['top1']:.2f}")
        print(f"Test top5:     {test_metrics['top5']:.2f}")
        print(f"Run dir:       {run_dir}")


if __name__ == "__main__":
    main()