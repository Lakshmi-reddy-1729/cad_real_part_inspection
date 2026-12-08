"""Visualisations: original images, CAD highlighting, real-image detection,
side-by-side comparison and results summary."""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import config  # noqa: E402
from src.image_preprocessing import resize_to  # noqa: E402
from src.mask_processor import filled_footprint, part_colors  # noqa: E402
from src.part_detection import ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN, PartResult  # noqa: E402
from src.pipeline import InspectionResult  # noqa: E402

STATUS_BGR = {PRESENT: config.COLOR_PRESENT, ABSENT: config.COLOR_ABSENT,
              UNCERTAIN: config.COLOR_UNCERTAIN, NOT_VISIBLE: config.COLOR_NOT_ASSESSABLE}


def _rgb(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    return bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0


def object_crop(label_map: np.ndarray, margin_frac: float = 0.05) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the labelled object plus a margin."""
    ys, xs = np.nonzero(label_map)
    h, w = label_map.shape
    if len(xs) == 0:
        return 0, 0, w, h
    mx, my = int(margin_frac * (xs.max() - xs.min())), int(margin_frac * (ys.max() - ys.min()))
    return (max(int(xs.min()) - mx, 0), max(int(ys.min()) - my, 0),
            min(int(xs.max()) + mx, w), min(int(ys.max()) + my, h))


def _put_label(img: np.ndarray, text: str, center: tuple[float, float], color, scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(int(round(scale * 2)), 1)
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    org = (int(center[0] - tw / 2), int(center[1] + th / 2))
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thick, cv2.LINE_AA)


def _dashed_polyline(img, pts: np.ndarray, color, thickness: int, dash: int = 3) -> None:
    n = len(pts)
    for i in range(0, n, 2 * dash):
        seg = pts[i:i + dash + 1]
        if len(seg) >= 2:
            cv2.polylines(img, [seg.astype(np.int32)], False, color, thickness, cv2.LINE_AA)


# --------------------------------------------------------------------------
# Visualisation 1: original images
# --------------------------------------------------------------------------
def colorize_mask(label_map: np.ndarray, values: list[int]) -> np.ndarray:
    """RGB image of the label map with one colour per pixel value."""
    colors = part_colors(values)
    out = np.zeros(label_map.shape + (3,), np.uint8)
    for value, bgr in colors.items():
        out[label_map == value] = bgr[::-1]
    return out


def fig_originals(res: InspectionResult) -> Figure:
    """CAD image, real image and segmentation mask side by side."""
    x0, y0, x1, y1 = object_crop(res.label_map, 0.12)
    values = [p.value for p in res.mapping.parts]
    mask_rgb = colorize_mask(res.label_map, values)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    panels = [("Original CAD image", cv2.cvtColor(res.cad_bgr, cv2.COLOR_BGR2RGB)),
              ("Original real image", cv2.cvtColor(res.real_bgr, cv2.COLOR_BGR2RGB)),
              ("Segmentation mask (colour = pixel value)", mask_rgb)]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img[y0:y1, x0:x1])
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Visualisation 2: CAD parts highlighted
# --------------------------------------------------------------------------
def _instance_canvas_mask(inst, filled: bool, scale: float, origin: tuple[int, int],
                          shape: tuple[int, int]) -> np.ndarray:
    """Boolean display-space mask of one part instance."""
    comp = filled_footprint(inst.mask) if filled else inst.mask
    bx, by, bw, bh = inst.bbox
    tw, th = max(int(round(bw * scale)), 1), max(int(round(bh * scale)), 1)
    small = cv2.resize(comp, (tw, th), interpolation=cv2.INTER_NEAREST)
    ox, oy = int(round((bx - origin[0]) * scale)), int(round((by - origin[1]) * scale))
    canvas = np.zeros(shape, dtype=bool)
    ys0, xs0 = max(oy, 0), max(ox, 0)
    ys1, xs1 = min(oy + th, shape[0]), min(ox + tw, shape[1])
    if ys1 > ys0 and xs1 > xs0:
        canvas[ys0:ys1, xs0:xs1] = small[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox] > 0
    return canvas


def render_cad_highlight(res: InspectionResult, max_width: int = 1400) -> tuple[np.ndarray, dict[int, tuple]]:
    """CAD image with every assessable part tinted in its own colour and numbered.

    Washers are shown as filled discs (the part hidden behind the bolt head
    is included), the large substrate part (the box) gets only a light tint.
    """
    x0, y0, x1, y1 = object_crop(res.label_map)
    crop = res.cad_bgr[y0:y1, x0:x1]
    scale = min(max_width / crop.shape[1], 1.0)
    base = resize_to(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)))
    base = np.clip(base.astype(np.float32) * 1.6 + 25, 0, 255).astype(np.uint8)  # brighten dark render
    visible = [r for r in res.regions if r.assessable]
    colors = part_colors([r.value for r in visible])
    object_area = float(np.count_nonzero(res.label_map)) or 1.0
    out = base.copy()
    # large "substrate" parts first (light tint), small parts on top (stronger tint)
    ordered = sorted(visible, key=lambda r: -r.largest_area)
    for region in ordered:
        is_substrate = region.largest_area > res.config.substrate_area_frac * object_area
        alpha = 0.25 if is_substrate else 0.55
        layer = np.zeros(base.shape[:2], dtype=bool)
        for inst in region.instances:
            layer |= _instance_canvas_mask(inst, not is_substrate, scale, (x0, y0), base.shape[:2])
        tint = out.copy()
        tint[layer] = colors[region.value]
        out = cv2.addWeighted(tint, alpha, out, 1 - alpha, 0)
        if not is_substrate:
            contours, _ = cv2.findContours(layer.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, contours, -1, colors[region.value], 2, cv2.LINE_AA)
    font_scale = max(out.shape[1] / 1250, 0.6)
    for region in visible:
        if region.largest_area > res.config.substrate_area_frac * object_area:
            continue
        inst = region.instances[0]
        _put_label(out, f"{region.value}", ((inst.centroid[0] - x0) * scale,
                                            (inst.centroid[1] - y0) * scale), (255, 255, 255), font_scale)
    return out, colors


def fig_cad_highlight(res: InspectionResult) -> Figure:
    """CAD highlight image with a legend of visible parts (and a note on hidden ones)."""
    img, colors = render_cad_highlight(res)
    fig, (ax, ax_leg) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [3, 1.4]})
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title("CAD image - individual parts highlighted", fontsize=12)
    ax.axis("off")
    visible = [r for r in res.regions if r.assessable]
    handles = [Patch(facecolor=_rgb(colors[r.value]), edgecolor="k",
                     label=f"{r.value}: {r.name}") for r in visible]
    ax_leg.legend(handles=handles, loc="upper left", fontsize=8, frameon=False,
                  title="Visible parts (number = mask pixel value)")
    hidden = [r for r in res.regions if not r.assessable]
    ax_leg.text(0.0, 0.0, f"{len(hidden)} further parts are hidden or too small in\n"
                          "this CAD view (see results table).", fontsize=8, va="bottom", color="dimgray",
                transform=ax_leg.transAxes)
    ax_leg.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Visualisation 3: real image with detections
# --------------------------------------------------------------------------
def render_real_detection(res: InspectionResult, max_width: int = 1400) -> np.ndarray:
    """Real image: GREEN = detected part, RED = expected but not found, AMBER = uncertain.

    Present parts are outlined where the best oriented-edge match was found
    (the CAD outline shifted by the matched offset) and the matched outline
    points are marked.  Absent / uncertain parts are outlined where the CAD
    says they should be (dashed), because there is no reliable detection to draw.
    """
    x0, y0, x1, y1 = object_crop(res.label_map)
    crop = res.real_bgr[y0:y1, x0:x1]
    scale = min(max_width / crop.shape[1], 1.0)
    img = resize_to(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale))).copy()
    work = res.config.work_scale
    thick = max(int(round(img.shape[1] / 600)), 2)
    font_scale = max(img.shape[1] / 1250, 0.6)

    def to_display(poly: np.ndarray) -> np.ndarray:
        return ((poly / work) - np.array([x0, y0])) * scale

    drawable = [r for r in res.results if r.assessable and r.evidence is not None
                and r.evidence.polygon_expected is not None
                and r.value != _substrate_value(res)]
    # translucent fill for detected parts
    fill = img.copy()
    for r in drawable:
        if r.status_extended == PRESENT:
            cv2.fillPoly(fill, [to_display(r.evidence.polygon_detected).astype(np.int32)],
                         STATUS_BGR[PRESENT])
    img = cv2.addWeighted(fill, 0.22, img, 0.78, 0)
    for r in drawable:
        color = STATUS_BGR[r.status_extended]
        ev = r.evidence
        if r.status_extended == PRESENT:
            poly = to_display(ev.polygon_detected)
            cv2.polylines(img, [poly.astype(np.int32)], True, color, thick, cv2.LINE_AA)
            for pt, ok in zip(poly, ev.matched):
                if ok:
                    cv2.circle(img, (int(pt[0]), int(pt[1])), max(thick - 1, 2), (255, 255, 255), -1, cv2.LINE_AA)
        else:
            poly = to_display(ev.polygon_expected)
            _dashed_polyline(img, np.vstack([poly, poly[:1]]), color, thick)
        center = poly.mean(axis=0)
        _put_label(img, f"{r.value}", (center[0], center[1]), color, font_scale)
    return img


def _substrate_value(res: InspectionResult) -> int | None:
    """Pixel value of the largest part if it covers most of the object (the box)."""
    object_area = float(np.count_nonzero(res.label_map)) or 1.0
    big = [r for r in res.regions if r.assessable
           and r.largest_area > res.config.substrate_area_frac * object_area]
    return max(big, key=lambda r: r.largest_area).value if big else None


def _status_legend_handles() -> list[Patch]:
    return [Patch(facecolor=_rgb(config.COLOR_PRESENT), label="PRESENT (detected, solid outline)"),
            Patch(facecolor=_rgb(config.COLOR_ABSENT), label="ABSENT (not found, dashed = expected place)"),
            Patch(facecolor=_rgb(config.COLOR_UNCERTAIN), label="UNCERTAIN (mixed evidence)")]


def fig_real_detection(res: InspectionResult, title: str = "Real image - detection result") -> Figure:
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.imshow(cv2.cvtColor(render_real_detection(res), cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=12)
    ax.legend(handles=_status_legend_handles(), loc="lower center", bbox_to_anchor=(0.5, -0.1),
              ncol=3, fontsize=8, frameon=False)
    ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Visualisation 4: side-by-side comparison
# --------------------------------------------------------------------------
def fig_comparison(res: InspectionResult, real_title: str = "Real image - detection") -> Figure:
    cad_img, colors = render_cad_highlight(res)
    real_img = render_real_detection(res)
    fig = plt.figure(figsize=(17, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[12, 1.6])
    ax1, ax2 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax1.imshow(cv2.cvtColor(cad_img, cv2.COLOR_BGR2RGB))
    ax1.set_title("CAD - parts highlighted (numbers = mask pixel value)", fontsize=12)
    ax2.imshow(cv2.cvtColor(real_img, cv2.COLOR_BGR2RGB))
    ax2.set_title(real_title, fontsize=12)
    for ax in (ax1, ax2):
        ax.axis("off")
    axl = fig.add_subplot(grid[1, :])
    axl.axis("off")
    s = res.summary
    axl.legend(handles=_status_legend_handles(), loc="center left", ncol=3, fontsize=9, frameon=False)
    axl.text(1.0, 0.5, f"{s['present']} present | {s['absent']} absent | {s['uncertain']} uncertain "
                       f"| {s['not_visible']} not visible in CAD view  (of {s['total_parts']} parts)",
             ha="right", va="center", fontsize=10, transform=axl.transAxes)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Visualisation 5: results summary
# --------------------------------------------------------------------------
def fig_summary(res: InspectionResult, title: str = "Inspection summary") -> Figure:
    s = res.summary
    fig = plt.figure(figsize=(15, 9.5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 2.4])
    ax = fig.add_subplot(grid[0, 0])
    labels = ["Present", "Absent", "Uncertain", "Not visible"]
    values = [s["present"], s["absent"], s["uncertain"], s["not_visible"]]
    cols = [_rgb(config.COLOR_PRESENT), _rgb(config.COLOR_ABSENT), _rgb(config.COLOR_UNCERTAIN),
            _rgb(config.COLOR_NOT_ASSESSABLE)]
    bars = ax.barh(labels[::-1], values[::-1], color=cols[::-1])
    for bar, v in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2, str(v), va="center")
    ax.set_xlim(0, max(values + [1]) * 1.2)
    ax.set_title(f"{title}\n{s['total_parts']} CAD parts, {s['assessable_parts']} assessable", fontsize=11)
    rate = s["detection_rate_assessable"]
    ax.set_xlabel("number of parts\n"
                  + (f"Detection percentage: {rate:.0%} of assessable parts "
                     f"({s['detection_rate_total']:.0%} of all parts)" if rate is not None else ""))
    ax.spines[["top", "right"]].set_visible(False)

    ax_t = fig.add_subplot(grid[0, 1])
    ax_t.axis("off")
    rows, row_colors = [], []
    pal = {PRESENT: "#d8f3d8", ABSENT: "#f8d7d7", UNCERTAIN: "#fff0c2", NOT_VISIBLE: "#e8e8e8"}
    for r in res.results:
        score = "-" if r.match_score is None else f"{r.match_score:.2f}"
        pval = "-" if r.p_value is None else f"{r.p_value:.3f}"
        name = r.name if len(r.name) <= 34 else "..." + r.name[-31:]      # keep the distinguishing suffix
        rows.append([str(r.value), name, r.status, r.status_extended, score, pval])
        row_colors.append([pal[r.status_extended]] * 6)
    table = ax_t.table(cellText=rows, colLabels=["px", "part", "binary", "extended", "score", "p"],
                       cellColours=row_colors, loc="upper center", cellLoc="left",
                       colWidths=[0.06, 0.46, 0.11, 0.17, 0.08, 0.08])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.18)
    n_null = res.config.null_samples
    fig.text(0.99, 0.01, f"p = empirical p-value against {n_null} random comparison placements "
                         f"(smallest resolvable value {1 / (n_null + 1):.3f}).  'binary' for NOT_VISIBLE parts "
                         "is a default, not evidence.", ha="right", fontsize=7.5, color="dimgray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return fig


def figure_to_png_bytes(fig: Figure, dpi: int = 110) -> bytes:
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()
