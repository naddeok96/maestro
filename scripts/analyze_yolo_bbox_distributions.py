#!/usr/bin/env python3
"""Analyze YOLO bbox size distributions and generate plots + LaTeX summary."""

from __future__ import annotations

import argparse
import math
import random
import struct
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze YOLO bbox distributions for train/val/test splits."
    )
    parser.add_argument(
        "--splits-root",
        type=Path,
        default=Path("/data/TGSSE/droneVbirds/splits/"),
        help="Root directory containing train/val/test with images/ and labels/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/yolo_bbox_distribution_report"),
        help="Directory to save CSVs, plots, and LaTeX summary.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Split names to analyze (default: train val test).",
    )
    parser.add_argument(
        "--examples-per-split",
        type=int,
        default=6,
        help="Deprecated total examples hint; used only if --examples-per-size is not set.",
    )
    parser.add_argument(
        "--examples-per-size",
        type=int,
        default=3,
        help="Number of examples per size bucket (small/medium/large) for each split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed used for example selection.",
    )
    return parser.parse_args()


def safe_latex(text: str) -> str:
    return text.replace("_", "\\_")


def find_image_for_label(labels_dir: Path, images_dir: Path, label_path: Path) -> Optional[Path]:
    stem = label_path.stem
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def read_image_size(path: Path) -> tuple[Optional[int], Optional[int]]:
    """Return (width, height) using light header parsing with fallback."""
    try:
        with path.open("rb") as f:
            head = f.read(26)
        if len(head) >= 24 and head.startswith(b"\x89PNG\r\n\x1a\n"):
            width, height = struct.unpack(">II", head[16:24])
            return int(width), int(height)
        if len(head) >= 2 and head[0:2] == b"\xff\xd8":
            return read_jpeg_size(path)
    except OSError:
        return None, None

    try:
        img = plt.imread(path)
        h, w = img.shape[:2]
        return int(w), int(h)
    except Exception:
        return None, None


def read_jpeg_size(path: Path) -> tuple[Optional[int], Optional[int]]:
    try:
        with path.open("rb") as f:
            f.read(2)  # SOI
            while True:
                marker_prefix = f.read(1)
                if not marker_prefix:
                    break
                if marker_prefix != b"\xff":
                    continue
                marker = f.read(1)
                while marker == b"\xff":
                    marker = f.read(1)
                if marker in {b"\xd8", b"\xd9"}:
                    continue
                if marker == b"\xda":
                    break
                seg_len_bytes = f.read(2)
                if len(seg_len_bytes) != 2:
                    break
                seg_len = struct.unpack(">H", seg_len_bytes)[0]
                if seg_len < 2:
                    break
                if marker in {
                    b"\xc0",
                    b"\xc1",
                    b"\xc2",
                    b"\xc3",
                    b"\xc5",
                    b"\xc6",
                    b"\xc7",
                    b"\xc9",
                    b"\xca",
                    b"\xcb",
                    b"\xcd",
                    b"\xce",
                    b"\xcf",
                }:
                    data = f.read(seg_len - 2)
                    if len(data) >= 5:
                        height = struct.unpack(">H", data[1:3])[0]
                        width = struct.unpack(">H", data[3:5])[0]
                        return int(width), int(height)
                    break
                f.seek(seg_len - 2, 1)
    except OSError:
        return None, None
    return None, None


def collect_records(splits_root: Path, splits: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    meta_rows: list[dict] = []

    for split in splits:
        split_dir = splits_root / split
        labels_dir = split_dir / "labels"
        images_dir = split_dir / "images"
        if not labels_dir.exists():
            raise FileNotFoundError(f"Missing labels dir for split '{split}': {labels_dir}")
        if not images_dir.exists():
            raise FileNotFoundError(f"Missing images dir for split '{split}': {images_dir}")

        label_files = sorted(labels_dir.glob("*.txt"))
        size_cache: dict[Path, tuple[Optional[int], Optional[int]]] = {}
        for label_path in label_files:
            image_path = find_image_for_label(labels_dir, images_dir, label_path)
            image_w, image_h = None, None
            if image_path is not None:
                if image_path not in size_cache:
                    size_cache[image_path] = read_image_size(image_path)
                image_w, image_h = size_cache[image_path]

            parsed_count = 0
            with label_path.open("r", encoding="utf-8") as f:
                for line_idx, raw in enumerate(f, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        class_id = int(float(parts[0]))
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w_rel = float(parts[3])
                        h_rel = float(parts[4])
                    except ValueError:
                        continue
                    if w_rel <= 0 or h_rel <= 0:
                        continue
                    parsed_count += 1
                    area_rel = w_rel * h_rel
                    aspect = w_rel / h_rel if h_rel > 0 else math.nan
                    w_px = (image_w * w_rel) if image_w else math.nan
                    h_px = (image_h * h_rel) if image_h else math.nan
                    area_px = (w_px * h_px) if not (math.isnan(w_px) or math.isnan(h_px)) else math.nan

                    rows.append(
                        {
                            "split": split,
                            "label_file": str(label_path),
                            "image_file": str(image_path) if image_path else "",
                            "class_id": class_id,
                            "x_center_rel": xc,
                            "y_center_rel": yc,
                            "width_rel": w_rel,
                            "height_rel": h_rel,
                            "area_rel": area_rel,
                            "aspect_ratio": aspect,
                            "image_width_px": image_w if image_w else math.nan,
                            "image_height_px": image_h if image_h else math.nan,
                            "width_px": w_px,
                            "height_px": h_px,
                            "area_px": area_px,
                            "line_idx": line_idx,
                        }
                    )

            meta_rows.append(
                {
                    "split": split,
                    "label_file": str(label_path),
                    "image_file": str(image_path) if image_path else "",
                    "has_image": image_path is not None,
                    "bbox_count": parsed_count,
                    "is_empty": parsed_count == 0,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def quantiles_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    q_vals = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    out = []
    for split, grp in df.groupby("split"):
        values = grp[column].dropna()
        if values.empty:
            continue
        rec = {"split": split, "metric": column}
        for q in q_vals:
            rec[f"q{int(q*100):02d}"] = float(np.quantile(values, q))
        out.append(rec)
    return pd.DataFrame(out)


def summary_table(bbox_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in sorted(meta_df["split"].unique()):
        meta = meta_df[meta_df["split"] == split]
        box = bbox_df[bbox_df["split"] == split]
        row = {
            "split": split,
            "num_label_files": int(len(meta)),
            "num_images_found": int(meta["has_image"].sum()),
            "num_empty_labels": int(meta["is_empty"].sum()),
            "num_bboxes": int(len(box)),
            "num_classes": int(box["class_id"].nunique()) if not box.empty else 0,
        }
        for col in ["width_rel", "height_rel", "area_rel", "aspect_ratio"]:
            vals = box[col].dropna()
            row[f"{col}_mean"] = float(vals.mean()) if not vals.empty else math.nan
            row[f"{col}_median"] = float(vals.median()) if not vals.empty else math.nan
            row[f"{col}_q05"] = float(vals.quantile(0.05)) if not vals.empty else math.nan
            row[f"{col}_q95"] = float(vals.quantile(0.95)) if not vals.empty else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def save_histograms(bbox_df: pd.DataFrame, output_dir: Path) -> list[Path]:
    plots = []
    settings = [
        ("width_rel", "Normalized BBox Width", False),
        ("height_rel", "Normalized BBox Height", False),
        ("area_rel", "Normalized BBox Area", True),
        ("aspect_ratio", "BBox Aspect Ratio (w/h)", True),
    ]
    splits = sorted(bbox_df["split"].unique())
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

    for col, title, logx in settings:
        plt.figure(figsize=(8, 5))
        for split in splits:
            vals = bbox_df.loc[bbox_df["split"] == split, col].dropna().values
            if len(vals) == 0:
                continue
            if logx:
                vals = vals[vals > 0]
            if len(vals) == 0:
                continue
            bins = np.logspace(np.log10(vals.min()), np.log10(vals.max()), 50) if logx else 50
            plt.hist(
                vals,
                bins=bins,
                alpha=0.45,
                density=True,
                label=f"{split} (n={len(vals)})",
                color=colors.get(split),
            )
        if logx:
            plt.xscale("log")
        plt.title(f"{title} Distribution by Split")
        plt.xlabel(title)
        plt.ylabel("Density")
        plt.legend()
        plt.tight_layout()
        out = output_dir / f"hist_{col}.png"
        plt.savefig(out, dpi=200)
        plt.close()
        plots.append(out)
    return plots


def save_quantile_plot(bbox_df: pd.DataFrame, output_dir: Path) -> Path:
    q = np.linspace(0.01, 0.99, 99)
    metrics = ["width_rel", "height_rel", "area_rel"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    splits = sorted(bbox_df["split"].unique())
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}

    for ax, metric in zip(axes, metrics):
        for split in splits:
            vals = bbox_df.loc[bbox_df["split"] == split, metric].dropna().values
            if len(vals) == 0:
                continue
            quant = np.quantile(vals, q)
            ax.plot(q, quant, label=split, color=colors.get(split), linewidth=2)
        ax.set_title(f"Quantiles: {metric}")
        ax.set_xlabel("Quantile")
        ax.set_ylabel(metric)
        if metric == "area_rel":
            ax.set_yscale("log")
    axes[0].legend()
    fig.tight_layout()
    out = output_dir / "quantiles_plot.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def save_scatter_plot(bbox_df: pd.DataFrame, output_dir: Path) -> Path:
    plt.figure(figsize=(7, 6))
    splits = sorted(bbox_df["split"].unique())
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c"}
    for split in splits:
        grp = bbox_df[bbox_df["split"] == split]
        if grp.empty:
            continue
        # Keep scatter readable for large datasets.
        sample = grp.sample(min(8000, len(grp)), random_state=7)
        plt.scatter(
            sample["width_rel"],
            sample["height_rel"],
            s=8,
            alpha=0.25,
            label=f"{split} (sample={len(sample)})",
            color=colors.get(split),
        )
    plt.xlabel("width_rel")
    plt.ylabel("height_rel")
    plt.title("BBox Width vs Height (normalized)")
    plt.legend()
    plt.tight_layout()
    out = output_dir / "scatter_width_vs_height.png"
    plt.savefig(out, dpi=220)
    plt.close()
    return out


def draw_examples_for_split(
    split: str,
    split_df: pd.DataFrame,
    examples_per_size: int,
    output_dir: Path,
    seed: int,
) -> Optional[Path]:
    candidates = split_df[(split_df["image_file"].str.len() > 0) & split_df["area_rel"].notna()]
    if candidates.empty:
        return None

    q1 = float(candidates["area_rel"].quantile(0.25))
    q3 = float(candidates["area_rel"].quantile(0.75))
    buckets = [
        ("small", candidates["area_rel"] <= q1),
        ("medium", (candidates["area_rel"] > q1) & (candidates["area_rel"] < q3)),
        ("large", candidates["area_rel"] >= q3),
    ]

    rng = random.Random(seed + sum(ord(c) for c in split))
    image_to_rows = {img: grp for img, grp in candidates.groupby("image_file")}
    chosen: list[tuple[str, Optional[pd.Series], str]] = []
    for bucket_name, mask in buckets:
        bucket_df = candidates[mask].copy()
        if bucket_df.empty:
            chosen.extend([(bucket_name, None, bucket_name)] * examples_per_size)
            continue
        rows = list(bucket_df.itertuples(index=False))
        rng.shuffle(rows)
        used_images = set()
        picked_rows: list[pd.Series] = []
        for row in rows:
            row_dict = pd.Series(row._asdict())
            img = str(row_dict["image_file"])
            if img in used_images:
                continue
            picked_rows.append(row_dict)
            used_images.add(img)
            if len(picked_rows) >= examples_per_size:
                break
        if len(picked_rows) < examples_per_size:
            for row in rows:
                row_dict = pd.Series(row._asdict())
                picked_rows.append(row_dict)
                if len(picked_rows) >= examples_per_size:
                    break
        for r in picked_rows[:examples_per_size]:
            chosen.append((bucket_name, r, bucket_name))
        while len([x for x in chosen if x[0] == bucket_name]) < examples_per_size:
            chosen.append((bucket_name, None, bucket_name))

    if not chosen:
        return None

    cols = examples_per_size
    rows = 3
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).reshape(rows, cols)
    bucket_order = {"small": 0, "medium": 1, "large": 2}
    bucket_counts = {"small": 0, "medium": 0, "large": 0}

    for bucket_name, row_data, _ in chosen:
        r = bucket_order[bucket_name]
        c = bucket_counts[bucket_name]
        if c >= cols:
            continue
        ax = axes[r, c]
        bucket_counts[bucket_name] += 1
        if row_data is None:
            ax.set_title(f"{bucket_name}: unavailable")
            ax.axis("off")
            continue

        img_path = Path(str(row_data["image_file"]))
        try:
            img = plt.imread(img_path)
            ax.imshow(img)
            h, w = img.shape[:2]
        except Exception:
            ax.set_title(f"Failed to read\n{img_path.name}")
            ax.axis("off")
            continue

        all_rows = image_to_rows[str(row_data["image_file"])]
        selected_idx = int(row_data["line_idx"])
        for _, box_row in all_rows.iterrows():
            bw = float(box_row["width_rel"]) * w
            bh = float(box_row["height_rel"]) * h
            x0 = float(box_row["x_center_rel"]) * w - bw / 2.0
            y0 = float(box_row["y_center_rel"]) * h - bh / 2.0
            is_selected = int(box_row["line_idx"]) == selected_idx
            rect = Rectangle(
                (x0, y0),
                bw,
                bh,
                fill=False,
                edgecolor="red" if is_selected else "lime",
                linewidth=2.3 if is_selected else 1.2,
            )
            ax.add_patch(rect)
        ax.set_title(
            f"{bucket_name}: {img_path.name}\n"
            f"area={float(row_data['area_rel']):.5f} (Q1={q1:.5f}, Q3={q3:.5f})"
        )
        ax.axis("off")

    for bucket_name, row_idx in bucket_order.items():
        while bucket_counts[bucket_name] < cols:
            axes[row_idx, bucket_counts[bucket_name]].axis("off")
            bucket_counts[bucket_name] += 1

    fig.suptitle(
        f"{split} examples by bbox size quartiles (small<=Q1, medium in (Q1,Q3), large>=Q3)",
        fontsize=13,
    )
    fig.tight_layout()
    out = output_dir / f"examples_{split}_by_size.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_latex_summary(
    out_tex: Path,
    splits_root: Path,
    summary_df: pd.DataFrame,
    quant_df: pd.DataFrame,
    generated_plots: list[Path],
    example_plots: list[Path],
) -> None:
    lines = []
    lines.append(r"\documentclass[11pt]{article}")
    lines.append(r"\usepackage[margin=1in]{geometry}")
    lines.append(r"\usepackage{booktabs}")
    lines.append(r"\usepackage{graphicx}")
    lines.append(r"\usepackage{float}")
    lines.append(r"\usepackage{longtable}")
    lines.append(r"\usepackage{siunitx}")
    lines.append(r"\title{YOLO Bounding Box Distribution Report}")
    lines.append(r"\date{}")
    lines.append(r"\begin{document}")
    lines.append(r"\maketitle")
    lines.append(
        rf"\noindent Dataset root: \texttt{{{safe_latex(str(splits_root))}}}\\"
    )
    lines.append(r"\section*{Split Summary}")
    lines.append(r"\begin{longtable}{lrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Split & Labels & Images Found & Empty Labels & BBoxes & Classes \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, r in summary_df.iterrows():
        lines.append(
            f"{safe_latex(str(r['split']))} & {int(r['num_label_files'])} & {int(r['num_images_found'])} & "
            f"{int(r['num_empty_labels'])} & {int(r['num_bboxes'])} & {int(r['num_classes'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")

    lines.append(r"\section*{Distribution Statistics}")
    lines.append(r"\begin{longtable}{llrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Split & Metric & Mean & Median & q05 & q95 \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    metrics = ["width_rel", "height_rel", "area_rel", "aspect_ratio"]
    for _, r in summary_df.iterrows():
        split = safe_latex(str(r["split"]))
        for m in metrics:
            lines.append(
                f"{split} & {m} & "
                f"{r[f'{m}_mean']:.6f} & {r[f'{m}_median']:.6f} & {r[f'{m}_q05']:.6f} & {r[f'{m}_q95']:.6f} \\\\"
            )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")

    lines.append(r"\section*{Quantiles}")
    lines.append(r"\begin{longtable}{llrrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Split & Metric & q01 & q05 & q10 & q25 & q50 & q75 & q90 & q95 & q99 \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, r in quant_df.iterrows():
        lines.append(
            f"{safe_latex(str(r['split']))} & {r['metric']} & "
            f"{r['q01']:.6f} & {r['q05']:.6f} & {r['q10']:.6f} & {r['q25']:.6f} & {r['q50']:.6f} & "
            f"{r['q75']:.6f} & {r['q90']:.6f} & {r['q95']:.6f} & {r['q99']:.6f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")

    lines.append(r"\section*{Figures}")
    for plot_path in generated_plots + example_plots:
        rel = plot_path.name
        cap = safe_latex(plot_path.stem.replace("_", " "))
        lines.append(r"\begin{figure}[H]")
        lines.append(r"\centering")
        lines.append(rf"\includegraphics[width=0.9\linewidth]{{{safe_latex(rel)}}}")
        lines.append(rf"\caption{{{cap}}}")
        lines.append(r"\end{figure}")

    lines.append(r"\end{document}")
    out_tex.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    splits_root = args.splits_root.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bbox_df, meta_df = collect_records(splits_root, args.splits)
    if bbox_df.empty:
        raise RuntimeError("No valid YOLO boxes were found. Nothing to analyze.")

    bbox_csv = out_dir / "bbox_records.csv"
    meta_csv = out_dir / "label_file_metadata.csv"
    bbox_df.to_csv(bbox_csv, index=False)
    meta_df.to_csv(meta_csv, index=False)

    summary_df = summary_table(bbox_df, meta_df)
    quant_df = pd.concat(
        [quantiles_table(bbox_df, m) for m in ["width_rel", "height_rel", "area_rel", "aspect_ratio"]],
        ignore_index=True,
    )
    summary_csv = out_dir / "split_summary.csv"
    quant_csv = out_dir / "split_quantiles.csv"
    summary_df.to_csv(summary_csv, index=False)
    quant_df.to_csv(quant_csv, index=False)

    plots = []
    plots.extend(save_histograms(bbox_df, out_dir))
    plots.append(save_quantile_plot(bbox_df, out_dir))
    plots.append(save_scatter_plot(bbox_df, out_dir))

    example_plots: list[Path] = []
    examples_per_size = args.examples_per_size
    if examples_per_size <= 0:
        examples_per_size = max(1, args.examples_per_split // 3)

    for split in args.splits:
        split_df = bbox_df[bbox_df["split"] == split]
        out = draw_examples_for_split(
            split=split,
            split_df=split_df,
            examples_per_size=examples_per_size,
            output_dir=out_dir,
            seed=args.seed,
        )
        if out is not None:
            example_plots.append(out)

    tex_path = out_dir / "bbox_distribution_report.tex"
    write_latex_summary(
        out_tex=tex_path,
        splits_root=splits_root,
        summary_df=summary_df,
        quant_df=quant_df,
        generated_plots=plots,
        example_plots=example_plots,
    )

    print("Analysis complete.")
    print(f"Output directory: {out_dir}")
    print(f"Records CSV: {bbox_csv.name}")
    print(f"Split summary CSV: {summary_csv.name}")
    print(f"Quantiles CSV: {quant_csv.name}")
    print(f"LaTeX report: {tex_path.name}")
    print("Generated plots:")
    for p in plots + example_plots:
        print(f" - {p.name}")


if __name__ == "__main__":
    main()
