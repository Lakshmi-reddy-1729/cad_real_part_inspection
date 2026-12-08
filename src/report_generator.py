"""Tabular / JSON inspection reports."""
from __future__ import annotations

import datetime as _dt
import io
import json
from pathlib import Path

import pandas as pd

from src.pipeline import InspectionResult

COLUMNS = ["part_name", "mask_pixel_value", "status_binary", "status_extended", "assessable",
           "match_score", "p_value", "z_score", "structure_z", "displacement_px",
           "n_regions", "visible_area_px", "reason"]


def results_dataframe(res: InspectionResult) -> pd.DataFrame:
    """One row per JSON part, in JSON order."""
    rows = []
    for r in res.results:
        rows.append({
            "part_name": r.name,
            "mask_pixel_value": r.value,
            "status_binary": r.status,
            "status_extended": r.status_extended,
            "assessable": r.assessable,
            "match_score": None if r.match_score is None else round(r.match_score, 3),
            "p_value": None if r.p_value is None else round(r.p_value, 4),
            "z_score": None if r.z_score is None else round(r.z_score, 2),
            "structure_z": None if r.energy_z is None else round(r.energy_z, 2),
            "displacement_px": None if r.displacement_px is None else round(r.displacement_px, 1),
            "n_regions": r.n_instances,
            "visible_area_px": r.visible_area_px,
            "reason": r.reason,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def metadata(res: InspectionResult, real_name: str = "", cad_name: str = "") -> dict:
    return {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "real_image": real_name,
        "cad_image": cad_name,
        "image_size_px": {"width": int(res.cad_bgr.shape[1]), "height": int(res.cad_bgr.shape[0])},
        "registration": {
            "method": res.registration.method,
            "gradient_correlation": None if res.registration.score != res.registration.score
            else round(float(res.registration.score), 4),
            "candidates": [{"name": c.name, "accepted": c.accepted, "note": c.note,
                            "gradient_correlation": None if c.score != c.score else round(float(c.score), 4),
                            "mean_part_support": None if c.part_support != c.part_support
                            else round(float(c.part_support), 4)}
                           for c in res.registration.candidates],
        },
        "summary": res.summary,
        "thresholds": res.config.to_dict(),
        "warnings": res.warnings,
        "notes": ("status_binary is the mandatory PRESENT/ABSENT output; for parts with "
                  "status_extended=NOT_VISIBLE it is a default (not detected) and carries no evidence. "
                  "match_score is the fraction of the CAD outline supported by oriented image edges; "
                  "it is not a calibrated probability. No ground-truth labels were available, so no "
                  "accuracy figures are reported."),
    }


def to_csv_bytes(res: InspectionResult) -> bytes:
    buffer = io.StringIO()
    results_dataframe(res).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def to_json_bytes(res: InspectionResult, real_name: str = "", cad_name: str = "") -> bytes:
    document = {"metadata": metadata(res, real_name, cad_name),
                "parts": json.loads(results_dataframe(res).to_json(orient="records"))}
    return json.dumps(document, indent=2).encode("utf-8")


def save_reports(res: InspectionResult, out_dir: str | Path, stem: str,
                 real_name: str = "", cad_name: str = "") -> dict[str, Path]:
    """Write ``<stem>.csv`` and ``<stem>.json``; returns the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out / f"{stem}.csv", out / f"{stem}.json"
    csv_path.write_bytes(to_csv_bytes(res))
    json_path.write_bytes(to_json_bytes(res, real_name, cad_name))
    return {"csv": csv_path, "json": json_path}
