from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.landmark_gru import LandmarkGRUClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class TrainConfig:
    dataset_root: str
    output_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    hidden_size: int
    num_layers: int
    dropout: float
    patience: int
    seed: int
    num_workers: int
    train_sequence_length: int
    train_min_active_length: int
    eval_sequence_length: int
    eval_num_crops: int


def crop_or_pad_sequence(
    sequence: torch.Tensor,
    target_length: int,
    start_idx: int,
    active_length: int | None = None,
) -> torch.Tensor:
    """
    sequence: [T, F]
    Returns: [target_length, F]
    """
    total_length = int(sequence.shape[0])

    if active_length is None:
        active_length = target_length

    active_length = max(1, min(active_length, target_length, total_length))
    max_start = max(total_length - active_length, 0)
    start_idx = max(0, min(start_idx, max_start))

    cropped = sequence[start_idx:start_idx + active_length]

    if cropped.shape[0] == target_length:
        return cropped

    if cropped.shape[0] > target_length:
        return cropped[:target_length]

    pad_count = target_length - int(cropped.shape[0])
    pad_frame = cropped[-1:].repeat(pad_count, 1)
    return torch.cat([cropped, pad_frame], dim=0)


def compute_uniform_crop_starts(
    total_length: int,
    active_length: int,
    num_crops: int,
) -> list[int]:
    max_start = max(total_length - active_length, 0)
    if num_crops <= 1 or max_start == 0:
        return [max_start // 2]

    starts = np.linspace(0, max_start, num=num_crops)
    starts = np.round(starts).astype(int).tolist()

    unique_starts: list[int] = []
    for value in starts:
        if value not in unique_starts:
            unique_starts.append(value)

    while len(unique_starts) < num_crops:
        unique_starts.append(unique_starts[-1])

    return unique_starts[:num_crops]


class TemporalCropTrainDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        target_length: int,
        min_active_length: int,
    ) -> None:
        self.X = torch.tensor(X[indices], dtype=torch.float32)
        self.y = torch.tensor(y[indices], dtype=torch.long)

        source_length = int(self.X.shape[1])
        self.target_length = max(1, min(target_length, source_length))
        self.min_active_length = max(1, min(min_active_length, self.target_length))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.X[idx]
        label = self.y[idx]

        total_length = int(sequence.shape[0])
        active_length = random.randint(self.min_active_length, self.target_length)
        max_start = max(total_length - active_length, 0)
        start_idx = random.randint(0, max_start) if max_start > 0 else 0

        cropped = crop_or_pad_sequence(
            sequence=sequence,
            target_length=self.target_length,
            start_idx=start_idx,
            active_length=active_length,
        )
        return cropped, label


class TemporalCropEvalDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        target_length: int,
        num_crops: int,
    ) -> None:
        self.X = torch.tensor(X[indices], dtype=torch.float32)
        self.y = torch.tensor(y[indices], dtype=torch.long)

        source_length = int(self.X.shape[1])
        self.target_length = max(1, min(target_length, source_length))
        self.num_crops = max(1, num_crops)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.X[idx]
        label = self.y[idx]

        total_length = int(sequence.shape[0])
        starts = compute_uniform_crop_starts(
            total_length=total_length,
            active_length=self.target_length,
            num_crops=self.num_crops,
        )

        views = [
            crop_or_pad_sequence(
                sequence=sequence,
                target_length=self.target_length,
                start_idx=start_idx,
                active_length=self.target_length,
            )
            for start_idx in starts
        ]
        stacked_views = torch.stack(views, dim=0)  # [V, T, F]
        return stacked_views, label


def build_argparser() -> argparse.ArgumentParser:
    default_dataset_root = PROJECT_ROOT / "data" / "processed" / "landmark_dataset"
    default_output_dir = (
        PROJECT_ROOT
        / "models"
        / "checkpoints"
        / f"landmark_gru_lowlat_{time.strftime('%Y%m%d_%H%M%S')}"
    )

    parser = argparse.ArgumentParser(
        description="Train a low-latency PyTorch GRU classifier on prepared landmark sequences."
    )
    parser.add_argument("--dataset-root", default=str(default_dataset_root))
    parser.add_argument("--output-dir", default=str(default_output_dir))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--train-sequence-length",
        type=int,
        default=16,
        help="Target sequence length used during training",
    )
    parser.add_argument(
        "--train-min-active-length",
        type=int,
        default=12,
        help="Minimum active temporal crop length during training before padding to target length",
    )
    parser.add_argument(
        "--eval-sequence-length",
        type=int,
        default=16,
        help="Target sequence length used during validation/test",
    )
    parser.add_argument(
        "--eval-num-crops",
        type=int,
        default=3,
        help="Number of deterministic temporal crops per sample during validation/test",
    )
    return parser


def load_prepared_dataset(
    dataset_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    X = np.load(dataset_root / "X.npy")
    y = np.load(dataset_root / "y.npy")
    train_idx = np.load(dataset_root / "train_idx.npy")
    val_idx = np.load(dataset_root / "val_idx.npy")
    test_idx = np.load(dataset_root / "test_idx.npy")
    label_map = load_json(dataset_root / "label_map.json")

    return X, y, train_idx, val_idx, test_idx, label_map


def invert_label_map(label_map: dict[str, Any]) -> dict[int, dict[str, Any]]:
    inverse: dict[int, dict[str, Any]] = {}
    for label_id, meta in label_map.items():
        class_index = int(meta["class_index"])
        inverse[class_index] = {
            "label_id": label_id,
            "display_name": meta.get("display_name", label_id),
            "count": int(meta.get("count", 0)),
        }
    return inverse


def make_dataloaders(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    train_sequence_length: int,
    train_min_active_length: int,
    eval_sequence_length: int,
    eval_num_crops: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = TemporalCropTrainDataset(
        X=X,
        y=y,
        indices=train_idx,
        target_length=train_sequence_length,
        min_active_length=train_min_active_length,
    )
    val_ds = TemporalCropEvalDataset(
        X=X,
        y=y,
        indices=val_idx,
        target_length=eval_sequence_length,
        num_crops=eval_num_crops,
    )
    test_ds = TemporalCropEvalDataset(
        X=X,
        y=y,
        indices=test_idx,
        target_length=eval_sequence_length,
        num_crops=eval_num_crops,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def compute_class_weights(y: np.ndarray, train_idx: np.ndarray, num_classes: int) -> torch.Tensor:
    train_labels = y[train_idx]
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)

    counts[counts == 0] = 1.0
    weights = 1.0 / counts
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float32)


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train(True)

    all_targets: list[int] = []
    all_preds: list[int] = []
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        preds = torch.argmax(logits, dim=1)

        batch_size = batch_x.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        all_targets.extend(batch_y.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = float(np.mean(np.asarray(all_preds) == np.asarray(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


@torch.inference_mode()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()

    all_targets: list[int] = []
    all_preds: list[int] = []
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in loader:
        # batch_x: [B, V, T, F]
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        batch_size, num_views, seq_len, feat_dim = batch_x.shape
        flat_x = batch_x.view(batch_size * num_views, seq_len, feat_dim)

        flat_logits = model(flat_x)
        logits = flat_logits.view(batch_size, num_views, -1).mean(dim=1)

        loss = criterion(logits, batch_y)
        preds = torch.argmax(logits, dim=1)

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        all_targets.extend(batch_y.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = float(np.mean(np.asarray(all_preds) == np.asarray(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


@torch.inference_mode()
def predict_all(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    model.eval()

    all_targets: list[int] = []
    all_preds: list[int] = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_size, num_views, seq_len, feat_dim = batch_x.shape

        flat_x = batch_x.view(batch_size * num_views, seq_len, feat_dim)
        flat_logits = model(flat_x)
        logits = flat_logits.view(batch_size, num_views, -1).mean(dim=1)
        preds = torch.argmax(logits, dim=1)

        all_targets.extend(batch_y.numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    return all_targets, all_preds


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    config = TrainConfig(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        train_sequence_length=args.train_sequence_length,
        train_min_active_length=args.train_min_active_length,
        eval_sequence_length=args.eval_sequence_length,
        eval_num_crops=args.eval_num_crops,
    )

    set_seed(config.seed)

    dataset_root = Path(config.dataset_root)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y, train_idx, val_idx, test_idx, label_map = load_prepared_dataset(dataset_root)
    inverse_label_map = invert_label_map(label_map)

    num_classes = len(label_map)
    source_sequence_length = int(X.shape[1])
    feature_dim = int(X.shape[2])

    train_sequence_length = min(max(1, config.train_sequence_length), source_sequence_length)
    eval_sequence_length = min(max(1, config.eval_sequence_length), source_sequence_length)
    train_min_active_length = min(max(1, config.train_min_active_length), train_sequence_length)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_loader, val_loader, test_loader = make_dataloaders(
        X=X,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=pin_memory,
        train_sequence_length=train_sequence_length,
        train_min_active_length=train_min_active_length,
        eval_sequence_length=eval_sequence_length,
        eval_num_crops=config.eval_num_crops,
    )

    class_weights = compute_class_weights(
        y=y,
        train_idx=train_idx,
        num_classes=num_classes,
    ).to(device)

    model = LandmarkGRUClassifier(
        input_size=feature_dim,
        num_classes=num_classes,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    writer = SummaryWriter(log_dir=str(output_dir / "tensorboard"))

    train_config_payload = asdict(config) | {
        "resolved_train_sequence_length": train_sequence_length,
        "resolved_train_min_active_length": train_min_active_length,
        "resolved_eval_sequence_length": eval_sequence_length,
        "source_sequence_length": source_sequence_length,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "device": str(device),
    }

    save_json(output_dir / "train_config.json", train_config_payload)
    save_json(output_dir / "label_map.json", label_map)

    print("=" * 100)
    print("Training low-latency landmark classifier")
    print("=" * 100)
    print(f"Dataset root              : {dataset_root}")
    print(f"Output dir                : {output_dir}")
    print(f"Device                    : {device}")
    print(f"Dataset shape             : {X.shape}")
    print(f"Classes                   : {num_classes}")
    print(f"Train / Val / Test        : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    print(f"Source sequence length    : {source_sequence_length}")
    print(f"Train sequence length     : {train_sequence_length}")
    print(f"Train min active length   : {train_min_active_length}")
    print(f"Eval sequence length      : {eval_sequence_length}")
    print(f"Eval num crops            : {config.eval_num_crops}")
    print(f"Feature dim               : {feature_dim}")
    print("=" * 100)

    history: list[dict[str, float | int]] = []

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    checkpoint_path = output_dir / "best_model.pt"

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_metrics = run_eval_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(val_metrics["macro_f1"])

        current_lr = float(optimizer.param_groups[0]["lr"])

        writer.add_scalar("loss/train", train_metrics["loss"], epoch)
        writer.add_scalar("loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("accuracy/train", train_metrics["accuracy"], epoch)
        writer.add_scalar("accuracy/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("macro_f1/train", train_metrics["macro_f1"], epoch)
        writer.add_scalar("macro_f1/val", val_metrics["macro_f1"], epoch)
        writer.add_scalar("lr", current_lr, epoch)

        epoch_row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": current_lr,
        }
        history.append(epoch_row)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} "
            f"train_f1={train_metrics['macro_f1']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} | "
            f"lr={current_lr:.6f}"
        )

        improved = False
        if val_metrics["macro_f1"] > best_val_macro_f1:
            improved = True
        elif val_metrics["macro_f1"] == best_val_macro_f1 and val_metrics["loss"] < best_val_loss:
            improved = True

        if improved:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": feature_dim,
                    "num_classes": num_classes,
                    "hidden_size": config.hidden_size,
                    "num_layers": config.num_layers,
                    "dropout": config.dropout,
                    "sequence_length": train_sequence_length,
                    "source_sequence_length": source_sequence_length,
                    "train_min_active_length": train_min_active_length,
                    "eval_sequence_length": eval_sequence_length,
                    "eval_num_crops": config.eval_num_crops,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_val_loss": best_val_loss,
                    "label_map": label_map,
                },
                checkpoint_path,
            )
            print(f"[BEST] Saved checkpoint -> {checkpoint_path}")
        else:
            patience_counter += 1

        if patience_counter >= config.patience:
            print(f"[EARLY STOP] No improvement for {config.patience} epochs.")
            break

    save_json(output_dir / "history.json", history)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = run_eval_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    test_targets, test_preds = predict_all(model=model, loader=test_loader, device=device)

    labels = list(range(num_classes))
    target_names = [inverse_label_map[idx]["label_id"] for idx in labels]

    report = classification_report(
        test_targets,
        test_preds,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )

    test_summary = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_loss": best_val_loss,
        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "source_sequence_length": source_sequence_length,
        "train_sequence_length": train_sequence_length,
        "train_min_active_length": train_min_active_length,
        "eval_sequence_length": eval_sequence_length,
        "eval_num_crops": config.eval_num_crops,
    }

    save_json(output_dir / "test_metrics.json", test_summary)
    save_json(output_dir / "classification_report.json", report)

    print("=" * 100)
    print("Training completed")
    print("=" * 100)
    print(f"Best epoch               : {best_epoch}")
    print(f"Best val macro F1        : {best_val_macro_f1:.4f}")
    print(f"Best val loss            : {best_val_loss:.4f}")
    print(f"Test loss                : {test_metrics['loss']:.4f}")
    print(f"Test accuracy            : {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1            : {test_metrics['macro_f1']:.4f}")
    print(f"Best checkpoint          : {checkpoint_path}")
    print(f"TensorBoard logs         : {output_dir / 'tensorboard'}")
    print("=" * 100)

    writer.close()


if __name__ == "__main__":
    main()
