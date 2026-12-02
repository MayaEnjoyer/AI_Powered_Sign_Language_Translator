from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.labels import display_label
from src.inference.landmarks import EXPECTED_FEATURE_DIM, normalize_sequence


@dataclass
class PreparedSample:
    sample_id: str
    label_id: str
    display_name: str
    source_path: str
    frames: int
    feature_dim: int
    detected_frame_ratio: float
    class_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, normalize, and split landmark dataset for model training."
    )
    parser.add_argument(
        "--input-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "landmarks"),
        help="Root directory with raw .npz landmark samples",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "data" / "processed" / "landmark_dataset"),
        help="Directory where prepared dataset will be saved",
    )
    parser.add_argument(
        "--expected-frames",
        type=int,
        default=40,
        help="Target number of frames per sample after temporal resampling",
    )
    parser.add_argument(
        "--min-detected-ratio",
        type=float,
        default=0.60,
        help="Minimum fraction of frames where at least one hand must be detected",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction of full dataset reserved for test split",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
        help="Fraction of full dataset reserved for validation split",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible splits",
    )
    return parser.parse_args()


def _read_metadata_json(npz_obj: Any) -> dict[str, Any]:
    if "metadata_json" not in npz_obj:
        return {}

    raw = npz_obj["metadata_json"]

    if isinstance(raw, np.ndarray):
        if raw.shape == ():
            raw = raw.item()
        else:
            raw = raw.tolist()

    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")

    if not isinstance(raw, str):
        return {}

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def validate_sample(
    frames: np.ndarray,
    hands_per_frame: np.ndarray | None,
    expected_frames: int,
    min_detected_ratio: float,
    source_path: Path,
) -> tuple[bool, str, float]:
    if frames.ndim != 2:
        return False, f"{source_path}: frames must be 2D, got shape={frames.shape}", 0.0

    if frames.shape[0] < 2:
        return (
            False,
            f"{source_path}: sequence is too short, got {frames.shape[0]} frames",
            0.0,
        )

    if frames.shape[1] != EXPECTED_FEATURE_DIM:
        return (
            False,
            f"{source_path}: expected feature_dim={EXPECTED_FEATURE_DIM}, got {frames.shape[1]}",
            0.0,
        )

    if not np.isfinite(frames).all():
        return False, f"{source_path}: frames contain NaN or Inf", 0.0

    detected_ratio = 0.0
    if hands_per_frame is not None and len(hands_per_frame) == frames.shape[0]:
        detected_ratio = float(np.mean(hands_per_frame > 0))
    else:
        frame_has_any_hand = np.any(np.abs(frames) > 1e-8, axis=1)
        detected_ratio = float(np.mean(frame_has_any_hand))

    if detected_ratio < min_detected_ratio:
        return (
            False,
            f"{source_path}: detected_frame_ratio={detected_ratio:.3f} is below threshold {min_detected_ratio:.3f}",
            detected_ratio,
        )

    return True, "ok", detected_ratio


def resample_sequence(frames: np.ndarray, target_frames: int) -> np.ndarray:
    if frames.ndim != 2:
        raise ValueError(f"Expected 2D frames array, got shape={frames.shape}")

    source_frames, feature_dim = frames.shape
    if source_frames == target_frames:
        return np.asarray(frames, dtype=np.float32)

    source_positions = np.arange(source_frames, dtype=np.float32)
    target_positions = np.linspace(0, source_frames - 1, num=target_frames, dtype=np.float32)

    resampled = np.empty((target_frames, feature_dim), dtype=np.float32)
    for feature_idx in range(feature_dim):
        resampled[:, feature_idx] = np.interp(
            target_positions,
            source_positions,
            frames[:, feature_idx],
        )

    return resampled


def discover_samples(input_root: Path) -> list[Path]:
    return sorted(input_root.glob("*/*.npz"))


def build_label_mapping(sample_paths: list[Path]) -> dict[str, int]:
    label_ids = sorted({path.parent.name for path in sample_paths})
    return {label_id: idx for idx, label_id in enumerate(label_ids)}


def ensure_split_sizes_are_valid(class_counts: dict[str, int], test_size: float, val_size: float) -> None:
    min_required = 3
    too_small = {label: count for label, count in class_counts.items() if count < min_required}

    if too_small:
        details = ", ".join(f"{label}={count}" for label, count in sorted(too_small.items()))
        raise ValueError(
            "Each class must contain at least 3 valid samples for train/val/test split. "
            f"Too small classes: {details}"
        )

    if test_size <= 0 or val_size <= 0 or (test_size + val_size) >= 0.8:
        raise ValueError("Choose reasonable split sizes, e.g. test=0.15 and val=0.15")


def stratified_split(
    y: np.ndarray,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for class_index in np.unique(y):
        class_indices = np.flatnonzero(y == class_index).astype(np.int64)
        rng.shuffle(class_indices)

        num_samples = int(len(class_indices))
        proposed_val = max(1, int(round(num_samples * val_size)))
        proposed_test = max(1, int(round(num_samples * test_size)))

        while proposed_val + proposed_test >= num_samples:
            if proposed_val >= proposed_test and proposed_val > 1:
                proposed_val -= 1
            elif proposed_test > 1:
                proposed_test -= 1
            else:
                break

        if proposed_val + proposed_test >= num_samples:
            raise ValueError(
                f"Unable to allocate train/val/test for class_index={int(class_index)} "
                f"with {num_samples} samples"
            )

        val_split = class_indices[:proposed_val]
        test_split = class_indices[proposed_val:proposed_val + proposed_test]
        train_split = class_indices[proposed_val + proposed_test:]

        train_idx.extend(train_split.tolist())
        val_idx.extend(val_split.tolist())
        test_idx.extend(test_split.tolist())

    return (
        np.asarray(sorted(train_idx), dtype=np.int64),
        np.asarray(sorted(val_idx), dtype=np.int64),
        np.asarray(sorted(test_idx), dtype=np.int64),
    )


def save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if not input_root.exists():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    sample_paths = discover_samples(input_root)
    if not sample_paths:
        raise FileNotFoundError(f"No .npz samples found under: {input_root}")

    label_to_index = build_label_mapping(sample_paths)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    prepared_samples: list[PreparedSample] = []
    rejected_samples: list[dict[str, str]] = []

    display_name_by_label: dict[str, str] = {}
    class_counts: dict[str, int] = {label_id: 0 for label_id in label_to_index}

    print("=" * 90)
    print("Preparing landmark dataset")
    print("=" * 90)
    print(f"Input root           : {input_root}")
    print(f"Output root          : {output_root}")
    print(f"Expected frames      : {args.expected_frames}")
    print(f"Min detected ratio   : {args.min_detected_ratio:.2f}")
    print("=" * 90)

    for sample_path in sample_paths:
        label_id = sample_path.parent.name
        class_index = label_to_index[label_id]

        try:
            npz = np.load(sample_path, allow_pickle=True)
            frames = np.asarray(npz["frames"], dtype=np.float32)

            hands_per_frame = None
            if "hands_per_frame" in npz:
                hands_per_frame = np.asarray(npz["hands_per_frame"], dtype=np.int32)

            metadata = _read_metadata_json(npz)
            sample_id = str(metadata.get("sample_id", sample_path.stem))
            raw_display_name = str(metadata.get("display_name", "")).strip()
            display_name = display_label(label_id, raw_display_name or None)
            display_name_by_label[label_id] = display_name

            is_valid, reason, detected_ratio = validate_sample(
                frames=frames,
                hands_per_frame=hands_per_frame,
                expected_frames=args.expected_frames,
                min_detected_ratio=args.min_detected_ratio,
                source_path=sample_path,
            )

            if not is_valid:
                rejected_samples.append(
                    {
                        "sample_path": str(sample_path),
                        "reason": reason,
                    }
                )
                print(f"[REJECT] {reason}")
                continue

            resized_frames = resample_sequence(frames, args.expected_frames)
            normalized_frames = normalize_sequence(resized_frames)

            X_list.append(normalized_frames)
            y_list.append(class_index)
            class_counts[label_id] += 1

            prepared_samples.append(
                PreparedSample(
                    sample_id=sample_id,
                    label_id=label_id,
                    display_name=display_name,
                    source_path=str(sample_path),
                    frames=int(normalized_frames.shape[0]),
                    feature_dim=int(normalized_frames.shape[1]),
                    detected_frame_ratio=float(detected_ratio),
                    class_index=class_index,
                )
            )
            print(
                f"[OK] {sample_path.name} | label={label_id} | "
                f"frames={normalized_frames.shape[0]} | detected_ratio={detected_ratio:.3f}"
            )

        except Exception as exc:
            rejected_samples.append(
                {
                    "sample_path": str(sample_path),
                    "reason": f"Exception while processing sample: {exc}",
                }
            )
            print(f"[REJECT] {sample_path}: {exc}")

    if not X_list:
        raise RuntimeError("No valid samples were found after validation.")

    ensure_split_sizes_are_valid(class_counts, args.test_size, args.val_size)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.int64)

    train_idx, val_idx, test_idx = stratified_split(
        y=y,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
    )

    np.save(output_root / "X.npy", X)
    np.save(output_root / "y.npy", y)
    np.save(output_root / "train_idx.npy", train_idx)
    np.save(output_root / "val_idx.npy", val_idx)
    np.save(output_root / "test_idx.npy", test_idx)

    label_map = {
        label_id: {
            "class_index": class_index,
            "display_name": display_name_by_label.get(label_id, label_id),
            "count": class_counts[label_id],
        }
        for label_id, class_index in label_to_index.items()
    }
    save_json(output_root / "label_map.json", label_map)

    samples_payload = [asdict(sample) for sample in prepared_samples]
    save_json(output_root / "samples.json", samples_payload)
    save_json(output_root / "rejected_samples.json", rejected_samples)

    report = {
        "num_valid_samples": int(len(X)),
        "num_rejected_samples": int(len(rejected_samples)),
        "sequence_length": int(X.shape[1]),
        "feature_dim": int(X.shape[2]),
        "num_classes": int(len(label_map)),
        "class_distribution": {
            label_id: int(count) for label_id, count in sorted(class_counts.items())
        },
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "paths": {
            "X": str(output_root / "X.npy"),
            "y": str(output_root / "y.npy"),
            "train_idx": str(output_root / "train_idx.npy"),
            "val_idx": str(output_root / "val_idx.npy"),
            "test_idx": str(output_root / "test_idx.npy"),
            "label_map": str(output_root / "label_map.json"),
            "samples": str(output_root / "samples.json"),
            "rejected_samples": str(output_root / "rejected_samples.json"),
        },
    }
    save_json(output_root / "dataset_report.json", report)

    csv_path = output_root / "prepared_samples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "label_id",
                "display_name",
                "source_path",
                "frames",
                "feature_dim",
                "detected_frame_ratio",
                "class_index",
            ],
        )
        writer.writeheader()
        for sample in prepared_samples:
            writer.writerow(asdict(sample))

    print("=" * 90)
    print("Dataset preparation completed successfully")
    print("=" * 90)
    print(f"Valid samples        : {len(X)}")
    print(f"Rejected samples     : {len(rejected_samples)}")
    print(f"Dataset shape        : {X.shape}")
    print(f"Number of classes    : {len(label_map)}")
    print(f"Train / Val / Test   : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    print(f"Saved report         : {output_root / 'dataset_report.json'}")
    print("=" * 90)


if __name__ == "__main__":
    main()
