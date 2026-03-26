from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report

from common import (
    ExperimentConfig,
    autocast_context,
    build_dataloaders,
    build_model,
    get_device,
    save_json,
)
from train import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional override for dataset directory",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    cfg = ExperimentConfig(**ckpt["config"])
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir

    device = get_device(cfg)
    use_amp = bool(cfg.amp and device.type == "cuda")

    _, _, test_loader, _, class_names = build_dataloaders(cfg)

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = torch.nn.CrossEntropyLoss()

    metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
        channels_last=cfg.channels_last,
        collect_predictions=True,
    )

    report = classification_report(
        metrics["targets"],
        metrics["preds"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    out_dir = checkpoint_path.parent.parent / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "test_loss": float(metrics["loss"]),
        "test_top1": float(metrics["top1"]),
        "test_top5": float(metrics["top5"]),
        "checkpoint": str(checkpoint_path),
    }

    save_json(result, out_dir / "evaluate_metrics.json")
    save_json(report, out_dir / "evaluate_classification_report.json")

    print("Evaluation finished.")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Test loss:  {metrics['loss']:.4f}")
    print(f"Test top1:  {metrics['top1']:.2f}")
    print(f"Test top5:  {metrics['top5']:.2f}")


if __name__ == "__main__":
    main()