"""Command-line runner: inspect one or more real images against a CAD/mask/JSON set.

Example:
    python run_batch.py --dataset data/sample --out outputs
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from config import DetectionConfig
from src import data_loader, pipeline, report_generator, result_visualization as viz


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="folder with CAD, mask, JSON and real image(s)")
    parser.add_argument("--out", default="outputs", help="output folder")
    parser.add_argument("--real", nargs="*", help="real image file names to process (default: all)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        files = data_loader.discover_dataset(args.dataset)
        cad = data_loader.load_image_bgr(files.cad, "CAD image")
        labels = data_loader.load_label_map(files.mask, "mask")
        mapping = data_loader.load_part_mapping(files.mapping)
    except data_loader.DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    selected = [p for p in files.real_images if not args.real or p.name in args.real]
    out = Path(args.out)
    cfg = DetectionConfig()
    first = True
    for path in selected:
        try:
            real = data_loader.load_image_bgr(path, "real image")
            res = pipeline.run_inspection(cad, labels, mapping, real, cfg)
        except data_loader.DatasetError as exc:
            print(f"ERROR processing {path.name}: {exc}", file=sys.stderr)
            continue
        stem = path.stem
        report_generator.save_reports(res, out / "reports", stem, path.name, files.cad.name)
        vis = out / "visualizations"
        vis.mkdir(parents=True, exist_ok=True)
        figs = {f"{stem}_3_real_detection": viz.fig_real_detection(res, f"Real image ({path.name}) - detection"),
                f"{stem}_4_comparison": viz.fig_comparison(res, f"Real image ({path.name}) - detection"),
                f"{stem}_5_summary": viz.fig_summary(res, f"Inspection summary - {path.name}")}
        if first:
            figs["1_original_images"] = viz.fig_originals(res)
            figs["2_cad_parts_highlighted"] = viz.fig_cad_highlight(res)
            first = False
        for name, fig in figs.items():
            (vis / f"{name}.png").write_bytes(viz.figure_to_png_bytes(fig))
            viz.plt.close(fig)
        print(f"{path.name}: {res.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
