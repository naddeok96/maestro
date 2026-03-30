#!/usr/bin/env python3
import argparse
import ast
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2


@dataclass
class Annotation:
    frame: int
    label: str
    coords: Tuple[float, float, float, float]


def parse_csv(csv_path: Path, target_label: str) -> List[Annotation]:
    anns: List[Annotation] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get("label") or "").strip()
            if label.upper() != target_label.upper():
                continue

            frame_raw = row.get("Frame")
            coords_raw = row.get("coords")
            if frame_raw is None or coords_raw is None:
                continue

            try:
                frame = int(float(frame_raw))
            except ValueError:
                continue

            try:
                coords_obj = ast.literal_eval(coords_raw)
            except (SyntaxError, ValueError):
                continue

            if not isinstance(coords_obj, (list, tuple)) or len(coords_obj) < 4:
                continue

            try:
                x1 = float(coords_obj[0])
                y1 = float(coords_obj[1])
                x2 = float(coords_obj[2])
                y2 = float(coords_obj[3])
            except (TypeError, ValueError):
                continue

            anns.append(Annotation(frame=frame, label=label, coords=(x1, y1, x2, y2)))

    anns.sort(key=lambda a: a.frame)
    return anns


def infer_bbox_format(anns: Sequence[Annotation], width: int, height: int) -> str:
    if not anns:
        return "xywh"

    sample = anns[: min(len(anns), 1000)]

    def score_xywh_tl(a: Annotation) -> int:
        x, y, w, h = a.coords
        if w <= 0 or h <= 0:
            return 0
        x2 = x + w
        y2 = y + h
        if x2 <= x or y2 <= y:
            return 0
        if x > width * 2 or y > height * 2:
            return 0
        return 1

    def score_cxcywh(a: Annotation) -> int:
        cx, cy, w, h = a.coords
        if w <= 0 or h <= 0:
            return 0
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        if x2 <= x1 or y2 <= y1:
            return 0
        if cx > width * 2 or cy > height * 2:
            return 0
        return 1

    def score_xyxy(a: Annotation) -> int:
        x1, y1, x2, y2 = a.coords
        if x2 <= x1 or y2 <= y1:
            return 0
        if x1 > width * 2 or y1 > height * 2:
            return 0
        return 1

    xywh_tl_score = sum(score_xywh_tl(a) for a in sample)
    cxcywh_score = sum(score_cxcywh(a) for a in sample)
    xyxy_score = sum(score_xyxy(a) for a in sample)

    # Tie-break with least clipping against frame bounds.
    def avg_clip(mode: str) -> float:
        clip = 0.0
        for ann in sample:
            x1, y1, x2, y2 = to_xyxy(ann.coords, mode)
            cx1, cy1, cx2, cy2 = clamp_box(x1, y1, x2, y2, width, height)
            clip += abs(x1 - cx1) + abs(y1 - cy1) + abs(x2 - cx2) + abs(y2 - cy2)
        return clip / max(1, len(sample))

    scores = {
        "xywh": xywh_tl_score,
        "cxcywh": cxcywh_score,
        "xyxy": xyxy_score,
    }
    best_score = max(scores.values())
    candidates = [k for k, v in scores.items() if v == best_score]
    if len(candidates) == 1:
        return candidates[0]
    return min(candidates, key=avg_clip)


def to_xyxy(coords: Tuple[float, float, float, float], fmt: str) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = coords
    if fmt == "xywh":
        return x1, y1, x1 + x2, y1 + y2
    if fmt == "cxcywh":
        return x1 - x2 / 2.0, y1 - y2 / 2.0, x1 + x2 / 2.0, y1 + y2 / 2.0
    return x1, y1, x2, y2


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Tuple[float, float, float, float]:
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(0.0, min(float(width - 1), x2))
    y2 = max(0.0, min(float(height - 1), y2))
    return x1, y1, x2, y2


def flip_y_xyxy(x1: float, y1: float, x2: float, y2: float, height: int) -> Tuple[float, float, float, float]:
    # Convert from bottom-origin y to top-origin y while preserving box height.
    return x1, float(height) - y2, x2, float(height) - y1


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> Tuple[float, float, float, float]:
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / width, cy / height, bw / width, bh / height


def split_frames(frames: Sequence[int], seed: int) -> Dict[int, str]:
    uniq = sorted(set(frames))
    rng = random.Random(seed)
    rng.shuffle(uniq)

    n = len(uniq)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    n_test = n - n_train - n_val

    train_frames = uniq[:n_train]
    val_frames = uniq[n_train : n_train + n_val]
    test_frames = uniq[n_train + n_val : n_train + n_val + n_test]

    split_map: Dict[int, str] = {}
    for f in train_frames:
        split_map[f] = "train"
    for f in val_frames:
        split_map[f] = "val"
    for f in test_frames:
        split_map[f] = "test"
    return split_map


def ensure_structure(out_root: Path) -> None:
    for split in ("train", "val", "test"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)
        (out_root / split / "labels").mkdir(parents=True, exist_ok=True)
    (out_root / "examples").mkdir(parents=True, exist_ok=True)


def write_data_yaml(out_root: Path) -> None:
    yaml_text = (
        f"path: {out_root}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "names:\n"
        "  0: drone\n"
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")


def render_examples(example_items: List[Tuple[Path, List[Tuple[int, int, int, int]]]], out_dir: Path) -> None:
    for idx, (img_path, boxes) in enumerate(example_items[:5], start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                img,
                "drone",
                (x1, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(out_dir / f"example_{idx:02d}.jpg"), img)


def convert(
    input_dir: Path,
    output_dir: Path,
    seed: int,
    label_name: str,
    bbox_format: str,
    flip_y: bool,
) -> None:
    csv_files = sorted(input_dir.glob("*.csv"))
    mp4_files = sorted(input_dir.glob("*.mp4"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in {input_dir}")
    if not mp4_files:
        raise FileNotFoundError(f"No MP4 found in {input_dir}")

    csv_path = csv_files[0]
    mp4_path = mp4_files[0]

    anns = parse_csv(csv_path, label_name)
    if not anns:
        raise ValueError(f"No rows with label '{label_name}' found in {csv_path}")

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fmt = bbox_format
    if fmt == "auto":
        fmt = infer_bbox_format(anns, width, height)

    frame_to_anns: Dict[int, List[Annotation]] = {}
    for ann in anns:
        frame_to_anns.setdefault(ann.frame, []).append(ann)

    split_map = split_frames(list(frame_to_anns.keys()), seed)

    ensure_structure(output_dir)
    write_data_yaml(output_dir)

    needed_frames = set(split_map.keys())
    frame_idx = 0
    written = {"train": 0, "val": 0, "test": 0}
    sorted_frames = sorted(needed_frames)
    if not sorted_frames:
        raise ValueError("No frames selected for conversion.")
    if len(sorted_frames) <= 5:
        example_target_frames = set(sorted_frames)
    else:
        picks = [int(round(i * (len(sorted_frames) - 1) / 4.0)) for i in range(5)]
        example_target_frames = {sorted_frames[i] for i in picks}
    examples: List[Tuple[Path, List[Tuple[int, int, int, int]]]] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx in needed_frames:
            split = split_map[frame_idx]
            stem = f"frame_{frame_idx:06d}"
            img_out = output_dir / split / "images" / f"{stem}.jpg"
            lbl_out = output_dir / split / "labels" / f"{stem}.txt"

            anns_for_frame = frame_to_anns.get(frame_idx, [])
            yolo_lines: List[str] = []
            example_boxes: List[Tuple[int, int, int, int]] = []

            for ann in anns_for_frame:
                x1, y1, x2, y2 = to_xyxy(ann.coords, fmt)
                if flip_y:
                    x1, y1, x2, y2 = flip_y_xyxy(x1, y1, x2, y2, height)
                x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, width, height)
                if x2 <= x1 or y2 <= y1:
                    continue

                cx, cy, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, width, height)
                if bw <= 0 or bh <= 0:
                    continue

                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                example_boxes.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))))

            if yolo_lines:
                cv2.imwrite(str(img_out), frame)
                lbl_out.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
                written[split] += 1
                if frame_idx in example_target_frames:
                    examples.append((img_out, example_boxes))

        frame_idx += 1

    cap.release()

    render_examples(examples, output_dir / "examples")

    print(f"Input CSV: {csv_path}")
    print(f"Input MP4: {mp4_path}")
    print(f"Video size: {width}x{height}")
    print(f"Detected bbox format: {fmt}")
    print(f"Y-axis flipped: {flip_y}")
    print(f"Written train/val/test images: {written['train']}/{written['val']}/{written['test']}")
    print(f"Output: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SimData CSV+MP4 to YOLO format with 80/10/10 split.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/data/TGSSE/IJCNN 2023/1 Drone"),
        help="Folder containing one CSV and one MP4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/data/TGSSE/IJCNN 2023/1 Drone/yolo_format"),
        help="Output folder for YOLO dataset.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument("--label", type=str, default="DRONE", help="CSV label value to keep.")
    parser.add_argument(
        "--bbox-format",
        type=str,
        choices=["auto", "xywh", "cxcywh", "xyxy"],
        default="auto",
        help="Interpretation of coord tuple; auto infers from data.",
    )
    parser.add_argument(
        "--flip-y",
        action="store_true",
        help="Flip labels vertically (use when source y-origin is bottom of screen).",
    )

    args = parser.parse_args()
    convert(args.input_dir, args.output_dir, args.seed, args.label, args.bbox_format, args.flip_y)


if __name__ == "__main__":
    main()
