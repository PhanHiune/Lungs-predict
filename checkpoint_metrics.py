"""Measure a StageAdaptive ConvNeXtV2 LG checkpoint and evaluate labeled validation data."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from thop import profile
from torch.utils.data import DataLoader, Dataset


NIH_LABEL_COLS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class LGTokenMixer(nn.Module):
    def __init__(
        self,
        dim: int,
        local_ratio: float = 0.9,
        dilation: int = 2,
        has_global: bool = True,
    ) -> None:
        super().__init__()
        if not 0.0 < local_ratio <= 1.0:
            raise ValueError(f"LOCAL_RATIO must be in (0, 1], got {local_ratio}")

        self.dim = dim
        self.local_ratio = float(local_ratio)
        self.dilation = int(dilation)
        if has_global and self.local_ratio < 1.0:
            self.c_local = max(1, int(dim * self.local_ratio))
            self.c_global = dim - self.c_local
            self.has_global = self.c_global > 0
        else:
            self.c_local = dim
            self.c_global = 0
            self.has_global = False

        self.conv_local = nn.Conv2d(
            self.c_local,
            self.c_local,
            kernel_size=7,
            padding=3,
            groups=self.c_local,
            bias=True,
        )
        self.conv_global = (
            nn.Conv2d(
                self.c_global,
                self.c_global,
                kernel_size=7,
                padding=3 * self.dilation,
                dilation=self.dilation,
                groups=self.c_global,
                bias=True,
            )
            if self.has_global
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.has_global or self.conv_global is None:
            return self.conv_local(x)
        x_local, x_global = torch.split(x, [self.c_local, self.c_global], dim=1)
        return torch.cat(
            [self.conv_local(x_local), self.conv_global(x_global)], dim=1
        )


def _parse_stage_placement(stage_placement: Any) -> list[dict[str, bool]]:
    if stage_placement == "late_s34":
        return [
            {"global": False},
            {"global": False},
            {"global": True},
            {"global": True},
        ]
    if stage_placement == "all_stages":
        return [{"global": True} for _ in range(4)]
    if isinstance(stage_placement, (list, tuple)) and len(stage_placement) == 4:
        return [
            {
                "global": bool(
                    item.get("global", True) if isinstance(item, dict) else item
                )
            }
            for item in stage_placement
        ]
    raise ValueError(f"Unsupported STAGE_PLACEMENT: {stage_placement!r}")


class StageAdaptiveConvNeXtV2(nn.Module):
    """ConvNeXtV2 LG architecture used by the training notebook."""

    def __init__(self, config: dict[str, Any], num_classes: int) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            config.get("BACKBONE", "convnextv2_tiny.fcmae_ft_in22k_in1k_384"),
            pretrained=False,
            num_classes=0,
            drop_path_rate=float(config.get("DROP_PATH_RATE", 0.3)),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.backbone.num_features),
            nn.Dropout(float(config.get("DROP_RATE", 0.2))),
            nn.Linear(self.backbone.num_features, num_classes),
        )

        placement = _parse_stage_placement(
            config.get("STAGE_PLACEMENT", "late_s34")
        )
        local_ratio = float(config.get("LOCAL_RATIO", 0.9))
        dilation = int(config.get("DILATION", 2))
        if len(self.backbone.stages) != len(placement):
            raise ValueError(
                f"Expected 4 backbone stages, found {len(self.backbone.stages)}"
            )
        for stage, stage_config in zip(self.backbone.stages, placement):
            for block in stage.blocks:
                block.conv_dw = LGTokenMixer(
                    dim=block.conv_dw.in_channels,
                    local_ratio=local_ratio,
                    dilation=dilation,
                    has_global=stage_config["global"],
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint dictionary.")
    return checkpoint


def _select_state_dict(
    checkpoint: dict[str, Any], weights: str
) -> dict[str, torch.Tensor]:
    preference = (
        ("ema_state_dict", "ema_state", "model_state_dict", "model_state", "state_dict")
        if weights == "ema"
        else ("model_state_dict", "model_state", "state_dict", "ema_state_dict", "ema_state")
    )
    for key in preference:
        state = checkpoint.get(key)
        if isinstance(state, dict) and state and all(
            isinstance(value, torch.Tensor) for value in state.values()
        ):
            if all(name.startswith("module.") for name in state):
                return {name.removeprefix("module."): value for name, value in state.items()}
            return state
    if checkpoint and all(
        isinstance(value, torch.Tensor) for value in checkpoint.values()
    ):
        return checkpoint
    raise ValueError(
        "No model weights found. Expected model_state_dict/ema_state_dict "
        "or a raw state_dict."
    )


def _normalize_name(value: str) -> str:
    return "".join(char.lower() for char in value if char.isalnum())


def _resolve_image_path(value: str, image_root: Path) -> Path:
    path = Path(value.strip())
    candidates = [path] if path.is_absolute() else [image_root / path, image_root / path.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Image {value!r} was not found. Check --image-root and the CSV image-path column."
    )


def _labels_from_row(
    row: dict[str, str], normalized_columns: dict[str, str]
) -> np.ndarray:
    normalized_labels = {_normalize_name(label): label for label in NIH_LABEL_COLS}
    if all(name in normalized_columns for name in normalized_labels):
        try:
            return np.asarray(
                [
                    float(row[normalized_columns[_normalize_name(label)]])
                    for label in NIH_LABEL_COLS
                ],
                dtype=np.float32,
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Label columns must contain numeric 0/1 values.") from error

    finding_column = normalized_columns.get("findinglabels")
    if finding_column:
        findings = {
            _normalize_name(item)
            for item in (row.get(finding_column) or "").split("|")
            if item.strip()
        }
        return np.asarray(
            [float(_normalize_name(label) in findings) for label in NIH_LABEL_COLS],
            dtype=np.float32,
        )
    raise ValueError(
        "Validation CSV must contain the 14 NIH label columns or a "
        "'Finding Labels' column with pipe-separated findings."
    )


class ValidationDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        image_root: Path,
        image_column: str | None,
        image_size: int,
    ) -> None:
        self.image_size = image_size
        self.images: list[Path] = []
        labels: list[np.ndarray] = []

        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError(f"No header row found in {csv_path}")
            normalized_columns = {
                _normalize_name(name): name for name in reader.fieldnames
            }
            if image_column:
                actual_image_column = normalized_columns.get(
                    _normalize_name(image_column)
                )
                if actual_image_column is None:
                    raise ValueError(
                        f"Image column {image_column!r} not found in CSV headers."
                    )
            else:
                actual_image_column = next(
                    (
                        normalized_columns[name]
                        for name in (
                            "imagepath",
                            "filepath",
                            "path",
                            "imageindex",
                            "filename",
                            "imagename",
                            "image",
                        )
                        if name in normalized_columns
                    ),
                    None,
                )
                if actual_image_column is None:
                    raise ValueError(
                        "Could not infer image column. Pass --image-column explicitly."
                    )

            for line_number, row in enumerate(reader, start=2):
                raw_path = (row.get(actual_image_column) or "").strip()
                if not raw_path:
                    raise ValueError(f"Missing image path on CSV line {line_number}.")
                try:
                    self.images.append(_resolve_image_path(raw_path, image_root))
                    labels.append(_labels_from_row(row, normalized_columns))
                except (ValueError, FileNotFoundError) as error:
                    raise type(error)(f"CSV line {line_number}: {error}") from error

        if not labels:
            raise ValueError(f"No validation rows found in {csv_path}")
        self.labels = np.stack(labels)
        if not np.isin(self.labels, [0.0, 1.0]).all():
            raise ValueError("Validation labels must be binary 0/1 values.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.images[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not decode image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        image = image.astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        return torch.from_numpy(image), torch.from_numpy(self.labels[index])


def _calculate_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    valid_class_aucs = [
        roc_auc_score(targets[:, index], probabilities[:, index])
        for index in range(targets.shape[1])
        if np.unique(targets[:, index]).size == 2
    ]
    if not valid_class_aucs:
        raise ValueError("Validation labels contain no class with both positive and negative samples.")
    if np.unique(targets.reshape(-1)).size != 2:
        raise ValueError("Micro AUROC requires both positive and negative labels.")

    predictions = probabilities >= threshold
    optimal_class_f1: list[float] = []
    thresholds = np.arange(0.05, 0.951, 0.02)
    for index in range(targets.shape[1]):
        scores = [
            f1_score(
                targets[:, index],
                probabilities[:, index] >= candidate,
                zero_division=0,
            )
            for candidate in thresholds
        ]
        optimal_class_f1.append(max(scores))

    return {
        "macro_auroc": float(np.mean(valid_class_aucs)),
        "micro_auroc": float(
            roc_auc_score(targets.reshape(-1), probabilities.reshape(-1))
        ),
        "macro_f1": float(
            f1_score(targets, predictions, average="macro", zero_division=0)
        ),
        "macro_f1_optimal_thresholds": float(np.mean(optimal_class_f1)),
        "f1_threshold": threshold,
        "num_validation_images": int(targets.shape[0]),
    }


def _benchmark_latency(
    model: nn.Module,
    device: torch.device,
    image_size: int,
    warmup: int,
    runs: int,
) -> float:
    sample = torch.zeros((1, 3, image_size, image_size), device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(runs):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    return (time.perf_counter() - started) * 1000.0 / runs


def _evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    probability_batches: list[np.ndarray] = []
    target_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            probability_batches.append(torch.sigmoid(logits).cpu().numpy())
            target_batches.append(targets.numpy())
    return np.concatenate(probability_batches), np.concatenate(target_batches)


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = _load_checkpoint(checkpoint_path)
    config = checkpoint.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dictionary.")

    state_dict = _select_state_dict(checkpoint, args.weights)
    head_weight = state_dict.get("head.2.weight")
    num_classes = int(head_weight.shape[0]) if head_weight is not None else int(
        config.get("NUM_CLASSES", len(NIH_LABEL_COLS))
    )
    if num_classes != len(NIH_LABEL_COLS):
        raise ValueError(
            f"This script expects the 14 NIH labels; checkpoint has {num_classes} outputs."
        )

    model = StageAdaptiveConvNeXtV2(config, num_classes)
    model.load_state_dict(state_dict, strict=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    model.to(device).eval()
    image_size = args.image_size or int(config.get("IMAGE_SIZE", 512))

    params = sum(parameter.numel() for parameter in model.parameters())
    sample = torch.zeros((1, 3, image_size, image_size), device=device)
    try:
        macs, _ = profile(model, inputs=(sample,), verbose=False)
    finally:
        for module in model.modules():
            for buffer_name in ("total_ops", "total_params"):
                if buffer_name in module._buffers:
                    del module._buffers[buffer_name]
    latency_ms = _benchmark_latency(
        model, device, image_size, args.warmup, args.latency_runs
    )

    dataset = ValidationDataset(
        args.val_csv.resolve(),
        args.image_root.resolve(),
        args.image_column,
        image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    probabilities, targets = _evaluate(model, loader, device)
    metrics = _calculate_metrics(probabilities, targets, args.threshold)

    return {
        "model": config.get("EXP_NAME", checkpoint_path.stem),
        "checkpoint": str(checkpoint_path),
        "weights_used": args.weights,
        "epoch": (
            int(checkpoint["epoch"]) + 1
            if isinstance(checkpoint.get("epoch"), int)
            else checkpoint.get("epoch")
        ),
        "image_size": image_size,
        "device": str(device),
        "params_M": params / 1_000_000,
        "flops_G": macs / 1_000_000_000,
        "flops_convention": "raw THOP count (1 MAC reported as 1 op)",
        "latency_ms_batch1": latency_ms,
        "validation_csv": str(args.val_csv.resolve()),
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure Params/FLOPs/latency and validation AUROC/F1 for a "
            "StageAdaptive ConvNeXtV2 LG checkpoint."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--val-csv", type=Path, required=True, help="Labeled validation CSV")
    parser.add_argument("--image-root", type=Path, required=True, help="Root directory for validation images")
    parser.add_argument("--image-column", help="CSV image-path column; inferred if omitted")
    parser.add_argument("--weights", choices=("ema", "model"), default="ema")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device such as cuda:0")
    parser.add_argument("--image-size", type=int, help="Override image size saved in the checkpoint")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for validation inference")
    parser.add_argument("--workers", type=int, default=0, help="Validation DataLoader workers")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for reported Macro F1")
    parser.add_argument("--warmup", type=int, default=10, help="Latency benchmark warmup runs")
    parser.add_argument("--latency-runs", type=int, default=50, help="Latency benchmark iterations")
    parser.add_argument("--output", type=Path, help="JSON output path (default: <checkpoint>.metrics.json)")
    args = parser.parse_args()

    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers cannot be negative.")
    if args.latency_runs < 1 or args.warmup < 0:
        parser.error("--latency-runs must be positive and --warmup cannot be negative.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    if args.device != "auto" and args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")

    results = run(args)
    output_path = args.output or args.checkpoint.with_suffix(".metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Model: {results['model']} | Params: {results['params_M']:.2f} M | "
        f"FLOPs: {results['flops_G']:.2f} G | "
        f"Latency: {results['latency_ms_batch1']:.2f} ms/image"
    )
    print(
        f"Macro AUROC: {results['macro_auroc']:.4f} | "
        f"Micro AUROC: {results['micro_auroc']:.4f} | "
        f"Macro F1 @ {results['f1_threshold']:.2f}: {results['macro_f1']:.4f} | "
        f"Macro F1 (per-class optimal): "
        f"{results['macro_f1_optimal_thresholds']:.4f}"
    )
    print(f"Saved results to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
