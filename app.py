"""Streamlit user interface for the CAD-vs-real part inspection."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import DetectionConfig
from src import data_loader as dl
from src import pipeline, report_generator, result_visualization as viz

SAMPLE_DIR = Path(__file__).parent / "data" / "sample"
logging.basicConfig(level=logging.INFO)

st.set_page_config(page_title="CAD vs Real Part Inspection", page_icon="🔩", layout="wide")


# ---------------------------------------------------------------- cached work
@st.cache_resource(show_spinner=False, max_entries=2)
def _inspect(cad_bytes: bytes, mask_bytes: bytes, json_bytes: bytes, real_bytes: bytes,
             cfg_items: tuple) -> pipeline.InspectionResult:
    cfg = DetectionConfig(**dict(cfg_items))
    cad = dl.load_image_bgr(cad_bytes, "CAD image")
    labels = dl.load_label_map(mask_bytes, "segmentation mask")
    mapping = dl.load_part_mapping(json_bytes, "part-mapping JSON")
    real = dl.load_image_bgr(real_bytes, "real image")
    return pipeline.run_inspection(cad, labels, mapping, real, cfg)


def _show(fig) -> None:
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)


def _read(path: Path) -> bytes:
    return path.read_bytes()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔩 Part inspection")
source = st.sidebar.radio("Dataset source", ["Dataset folder", "Upload files"], index=0)

cad_bytes = mask_bytes = json_bytes = real_bytes = None
cad_name = real_name = ""
error: str | None = None

if source == "Dataset folder":
    folder = st.sidebar.text_input("Folder path", value=str(SAMPLE_DIR))
    try:
        files = dl.discover_dataset(folder)
        real_choice = st.sidebar.selectbox("Real image", [p.name for p in files.real_images])
        real_path = next(p for p in files.real_images if p.name == real_choice)
        cad_bytes, mask_bytes, json_bytes = _read(files.cad), _read(files.mask), _read(files.mapping)
        real_bytes, cad_name, real_name = _read(real_path), files.cad.name, real_path.name
        st.sidebar.caption(f"CAD: {files.cad.name}  \nMask: {files.mask.name}  \nJSON: {files.mapping.name}")
    except dl.DatasetError as exc:
        error = str(exc)
else:
    up_cad = st.sidebar.file_uploader("CAD image", type=["png", "jpg", "jpeg", "bmp"])
    up_mask = st.sidebar.file_uploader("Segmentation mask", type=["bmp", "png", "tif", "tiff"])
    up_json = st.sidebar.file_uploader("Part-mapping JSON", type=["json"])
    up_real = st.sidebar.file_uploader("Real image", type=["png", "jpg", "jpeg", "bmp"])
    uploads = {"CAD image": up_cad, "mask": up_mask, "JSON": up_json, "real image": up_real}
    missing = [k for k, v in uploads.items() if v is None]
    if missing:
        error = "Upload still needed: " + ", ".join(missing)
    else:
        cad_bytes, mask_bytes, json_bytes, real_bytes = (up_cad.getvalue(), up_mask.getvalue(),
                                                         up_json.getvalue(), up_real.getvalue())
        cad_name, real_name = up_cad.name, up_real.name

with st.sidebar.expander("Detection settings"):
    defaults = DetectionConfig()
    alpha = st.slider("Significance level for PRESENT (p)", 0.007, 0.10, defaults.alpha_present, 0.001,
                      help="Empirical p-value against random placements of the same outline.")
    min_support = st.slider("Minimum outline support", 0.30, 0.90, defaults.min_support_present, 0.01,
                            help="Fraction of the CAD outline that must be backed by image edges.")
    min_area = st.number_input("Minimum visible area (px, full resolution)", 200, 20000,
                               defaults.min_visible_area, 100,
                               help="Parts with a smaller visible mask region are 'not visible'.")
    n_null = st.select_slider("Null samples", [75, 150, 300], value=defaults.null_samples)
cfg_items = tuple(sorted({"alpha_present": float(alpha), "min_support_present": float(min_support),
                          "min_visible_area": int(min_area), "null_samples": int(n_null)}.items()))

run = st.sidebar.button("▶ Run inspection", type="primary", width="stretch",
                        disabled=error is not None)

# --------------------------------------------------------------------- main
st.title("CAD vs real image part inspection")
st.caption("Is every part of the CAD model physically present in the photograph? "
           "Classical computer vision: CAD-mask outlines are matched against oriented image edges "
           "and tested against a null distribution.")

if error:
    st.warning(error)
    st.stop()

if run:
    st.session_state["job"] = (cad_bytes, mask_bytes, json_bytes, real_bytes, cfg_items, cad_name, real_name)

job = st.session_state.get("job")
if job is None:
    st.info("Choose a dataset and a real image in the sidebar, then press **Run inspection**.")
    st.stop()

try:
    with st.spinner("Registering CAD to the photograph and testing every part (about 10 s)..."):
        res = _inspect(*job[:5])
except dl.DatasetError as exc:
    st.error(f"Could not process the inputs: {exc}")
    st.stop()
except Exception as exc:   # noqa: BLE001 - keep the UI alive, show the cause
    logging.exception("inspection failed")
    st.error(f"Unexpected processing error: {type(exc).__name__}: {exc}")
    st.stop()

job_cad_name, job_real_name = job[5], job[6]
for message in res.warnings:
    st.warning(message)

s = res.summary
cols = st.columns(6)
cols[0].metric("CAD parts", s["total_parts"])
cols[1].metric("Present", s["present"])
cols[2].metric("Absent", s["absent"])
cols[3].metric("Uncertain", s["uncertain"])
cols[4].metric("Not visible in CAD view", s["not_visible"])
rate = s["detection_rate_assessable"]
cols[5].metric("Detection rate", "n/a" if rate is None else f"{rate:.0%}",
               help="PRESENT / assessable parts. Parts hidden in the CAD view cannot be judged.")

tab_orig, tab_cad, tab_real, tab_cmp, tab_res, tab_diag = st.tabs(
    ["1 Originals", "2 CAD parts", "3 Real detection", "4 Comparison", "5 Results & export", "Diagnostics"])

with tab_orig:
    _show(viz.fig_originals(res))
with tab_cad:
    _show(viz.fig_cad_highlight(res))
with tab_real:
    _show(viz.fig_real_detection(res, f"Real image ({job_real_name}) - detection"))
with tab_cmp:
    _show(viz.fig_comparison(res, f"Real image ({job_real_name}) - detection"))
with tab_res:
    df = report_generator.results_dataframe(res)
    colour = {"PRESENT": "#d8f3d8", "ABSENT": "#f8d7d7", "UNCERTAIN": "#fff0c2", "NOT_VISIBLE": "#e8e8e8"}
    styled = df.style.apply(lambda row: [f"background-color: {colour[row['status_extended']]}; color: #111"] * len(row), axis=1)
    st.dataframe(styled, width="stretch", height=560)
    st.caption("`status_binary` is the mandatory PRESENT/ABSENT output. For NOT_VISIBLE parts it is only a "
               "default (the part is hidden or too small in this CAD view); `status_extended` shows the "
               "reliable state, including UNCERTAIN.")
    stem = Path(job_real_name).stem or "inspection"
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Results (CSV)", report_generator.to_csv_bytes(res), f"{stem}_results.csv", "text/csv")
    d2.download_button("⬇ Report (JSON)", report_generator.to_json_bytes(res, job_real_name, job_cad_name),
                       f"{stem}_report.json", "application/json")
    fig_sum = viz.fig_summary(res, f"Inspection summary - {job_real_name}")
    d3.download_button("⬇ Summary (PNG)", viz.figure_to_png_bytes(fig_sum), f"{stem}_summary.png", "image/png")
    _show(fig_sum)
with tab_diag:
    st.subheader("Registration")
    st.write(f"Selected transform: **{res.registration.method}**")
    reg_rows = [{"candidate": c.name, "accepted": c.accepted,
                 "gradient correlation": None if c.score != c.score else round(c.score, 3),
                 "mean part support": None if c.part_support != c.part_support else round(c.part_support, 3),
                 "note": c.note} for c in res.registration.candidates]
    st.dataframe(pd.DataFrame(reg_rows), width="stretch")
    st.subheader("Timings (s)")
    st.json({k: round(v, 2) for k, v in res.timings.items()})
    st.subheader("Thresholds in use")
    st.json(res.config.to_dict())
