"""Audit the archived multi-task ESP32-S3 results and render their summary.

This reads saved measurements; it does not run inference or measure hardware.
The SVG and JSON can be regenerated with only the Python standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "benchmarks/multitask_esp32s3_2026-12-24.csv"
METADATA = ROOT / "benchmarks/multitask_board_metadata.json"
SVG = ROOT / "docs/assets/multitask-results.svg"
DATASETS = {"har": "UCI HAR", "digits": "Digits", "fashion": "Fashion-MNIST"}
MODELS = {
    "pair": ("SeedNet Pair", "#37d5a5"),
    "espnn32": ("ESP-NN dense32", "#82adf5"),
    "espnnnear": ("ESP-NN near-budget", "#f7b76b"),
}
COLUMNS = (
    "index", "model", "param_bytes", "activation_bytes", "tile_array_bytes",
    "route_scalar_bytes", "correct", "exact", "samples", "median_ns", "min_ns",
    "max_ns", "task_stack_before_free", "task_stack_after_free",
)


def load_measurements(csv_path: Path, metadata_path: Path) -> list[dict]:
    """Fail closed on missing/duplicate rows, shape mismatches or failed parity."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    seeds = metadata["seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("expected at least two unique seeds")
    expected_names = {
        f"{dataset}_{seed}_{model}"
        for dataset in DATASETS for seed in seeds for model in MODELS
    }
    meta = {}
    for model in metadata["models"]:
        name = model["name"]
        if name in meta:
            raise ValueError(f"{name}: duplicate metadata name")
        meta[name] = model
    if set(meta) != expected_names:
        raise ValueError("metadata does not contain a complete dataset/seed/model grid")

    rows = []
    seen = set()
    indices = set()
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("unexpected CSV schema")
        for raw in reader:
            name = raw["model"]
            if name in seen:
                raise ValueError(f"{name}: duplicate CSV model")
            if name not in meta:
                raise ValueError(f"{name}: unknown CSV model")
            if None in raw or any(raw[k] is None for k in COLUMNS):
                raise ValueError(f"{name}: malformed CSV row")
            row = {key: int(raw[key]) for key in COLUMNS if key != "model"}
            if row["index"] in indices or min(row.values()) < 0:
                raise ValueError(f"{name}: invalid index or negative value")
            if not 0 <= row["correct"] <= row["samples"] == row["exact"] or not row["samples"]:
                raise ValueError(f"{name}: failed exact parity or invalid sample counts")
            if not 0 < row["min_ns"] <= row["median_ns"] <= row["max_ns"]:
                raise ValueError(f"{name}: invalid timing order")
            if not row["task_stack_after_free"] <= row["task_stack_before_free"]:
                raise ValueError(f"{name}: invalid stack high-water values")
            m = meta[name]
            dataset, seed, variant = name.split("_")
            if m["dataset"] != dataset or m["seed"] != int(seed):
                raise ValueError(f"{name}: metadata dataset or seed mismatch")
            if (m["subset_samples"], m["params"]) != (row["samples"], row["param_bytes"]):
                raise ValueError(f"{name}: metadata sample or parameter count mismatch")
            full_accuracy = float(m["full_holdout_accuracy_pct"])
            if not 0 <= full_accuracy <= 100 or not m["full_holdout_samples"]:
                raise ValueError(f"{name}: invalid full holdout metadata")
            if not math.isclose(
                100 * row["correct"] / row["samples"],
                float(m["subset_accuracy_pct"]), rel_tol=0.0, abs_tol=1e-8,
            ):
                raise ValueError(f"{name}: metadata subset accuracy mismatch")
            rows.append(dict(row, model=name, dataset=dataset, seed=int(seed),
                             variant=variant, full_accuracy=full_accuracy))
            seen.add(name)
            indices.add(row["index"])
    if seen != expected_names or indices != set(range(len(expected_names))):
        raise ValueError("CSV does not contain a complete numbered model grid")
    return rows


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}


def summarize(rows: list[dict]) -> dict:
    report = {
        "profiles": len(rows),
        "exact": sum(row["exact"] for row in rows),
        "samples": sum(row["samples"] for row in rows),
        "seeds": sorted({row["seed"] for row in rows}),
        "datasets": {},
    }
    for dataset in DATASETS:
        groups = {}
        by_variant = {}
        for variant in MODELS:
            group = sorted((r for r in rows if r["dataset"] == dataset and r["variant"] == variant),
                           key=lambda r: r["seed"])
            by_variant[variant] = group
            groups[variant] = {
                "model_bytes": mean_sd([r["param_bytes"] for r in group]),
                "full_host_accuracy_pct": mean_sd([r["full_accuracy"] for r in group]),
                "board_subset_accuracy_pct": mean_sd([100 * r["correct"] / r["samples"] for r in group]),
                "board_latency_us": mean_sd([r["median_ns"] / 1000 for r in group]),
            }
        comparison = {}
        for baseline in ("espnn32", "espnnnear"):
            pairs = list(zip(by_variant["pair"], by_variant[baseline]))
            comparison[baseline] = {
                "model_data_reduction_pct": mean_sd([
                    100 * (1 - pair["param_bytes"] / control["param_bytes"])
                    for pair, control in pairs
                ]),
                "latency_change_pct": mean_sd([
                    100 * (pair["median_ns"] / control["median_ns"] - 1)
                    for pair, control in pairs
                ]),
                "full_host_accuracy_change_pp": mean_sd([
                    pair["full_accuracy"] - control["full_accuracy"]
                    for pair, control in pairs
                ]),
            }
        report["datasets"][dataset] = {"models": groups, "pair_vs": comparison}
    return report


def render_svg(report: dict) -> str:
    """A fixed-size, accessible vector chart using absolute, common-scale bars."""
    width, height = 1000, 528
    color = "#f3f7fd"
    muted = "#b5c5d6"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">SeedNet multi-task ESP32-S3 comparison</title>',
        '<desc id="desc">All 27 physical profiles matched reference logits. SeedNet Pair reduces storage '
        'compared with dense32, but not every baseline is slower. Human activity recognition has a strong '
        'accuracy advantage over its near-budget dense INT8 control. See the accompanying table '
        'for exact measurements and definitions.</desc>',
        '<rect width="1000" height="528" rx="18" fill="#101825"/>',
        '<g font-family="system-ui,Arial,sans-serif">',
    ]

    def label(x: float, y: float, value: str, size=14, fill=color, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>')

    def bar(x, y, value, maximum, fill):
        length = value / maximum * 180
        out.append(f'<rect x="{x}" y="{y}" width="180" height="12" rx="3" fill="#25364b"/>')
        out.append(f'<rect x="{x}" y="{y}" width="{length:.2f}" height="12" rx="3" fill="{fill}"/>')

    label(27, 38, "Tiny on storage. Measured on silicon.", 24, weight=700)
    label(27, 64, f"ESP32-S3 · 240 MHz · {report['profiles']} profiles · {len(report['seeds'])} seeds · "
                  f"{report['exact']:,}/{report['samples']:,} exact board sample outputs", 14, muted)
    for x, (name, shade) in zip((28, 230, 438), MODELS.values()):
        out.append(f'<rect x="{x}" y="83" width="12" height="12" rx="3" fill="{shade}"/>')
        label(x + 19, 94, name, 13, muted)
    all_groups = [group for dataset in report["datasets"].values() for group in dataset["models"].values()]
    max_bytes = max(g["model_bytes"]["mean"] for g in all_groups)
    max_latency = max(g["board_latency_us"]["mean"] for g in all_groups)
    label(268, 125, "Model data (bytes) ↓", 15, weight=650)
    label(555, 125, "Board latency (µs) ↓", 15, weight=650)
    label(976, 125, "Host accuracy (%) ↑", 15, weight=650, anchor="end")

    for i, (dataset, title) in enumerate(DATASETS.items()):
        y = 148 + i * 112
        out.append(f'<rect x="18" y="{y}" width="964" height="100" rx="9" fill="#182538"/>')
        label(31, y + 22, title, 15, weight=700)
        for j, (variant, (name, shade)) in enumerate(MODELS.items()):
            row = y + 29 + j * 23
            group = report["datasets"][dataset]["models"][variant]
            size = group["model_bytes"]["mean"]
            latency = group["board_latency_us"]["mean"]
            accuracy = group["full_host_accuracy_pct"]["mean"]
            label(31, row + 12, name, 12, shade)
            bar(268, row + 1, size, max_bytes, shade)
            label(456, row + 12, f"{size:,.0f}", 13)
            bar(555, row + 1, latency, max_latency, shade)
            label(743, row + 12, f"{latency:.2f}", 13)
            label(968, row + 12, f"{accuracy:.2f}", 13, anchor="end")
    label(27, 504, "Means by model, not an overall winner. Full holdout accuracy on host; latency on one physical board.", 13, muted)
    out.extend(["</g>", "</svg>"])
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--svg", type=Path, help="write the reconstructed SVG")
    targets.add_argument("--check", action="store_true", help="verify the committed SVG is current")
    args = parser.parse_args(argv)
    try:
        report = summarize(load_measurements(args.csv, args.metadata))
        rendered = render_svg(report)
        if args.svg:
            args.svg.write_text(rendered, encoding="utf-8")
        elif args.check and SVG.read_text(encoding="utf-8") != rendered:
            raise ValueError("committed benchmark chart is stale; regenerate with --svg")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
