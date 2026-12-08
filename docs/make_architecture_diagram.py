"""Generates the Problem-Statement-2 architecture diagram (matplotlib, no external tools)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

OUT = Path(__file__).resolve().parents[1] / "outputs" / "visualizations" / "problem2_architecture.png"

C2D, CCAL, C3D = "#2f6fd6", "#e8851a", "#8a3fc0"        # capability colours
BG = "#f6f8fb"

STAGES = [
    # key, title, technologies, capability
    ("acq", "1  Image acquisition", "Fixed industrial camera + telecentric/\nfixed-focal lens, controlled diffuse\nlighting, trigger/encoder sync.\n(optional: stereo pair, depth camera,\nlaser line / structured-light scanner)", "2D"),
    ("cal", "2  Camera calibration", "OpenCV checkerboard / ChArUco:\nintrinsics K, distortion, extrinsics.\nHand-eye / plane-to-world homography.\nGives pixel -> mm scale on a known plane", "CAL"),
    ("pre", "3  Image preprocessing", "Undistort, perspective rectification,\nCLAHE / flat-field illumination\ncorrection, denoise, colour\nnormalisation, ROI masking", "2D"),
    ("cad", "4  CAD data extraction", "STEP/B-Rep (OpenCascade) -> per-part\nmeshes, nominal dimensions, GD&T\nannotations, part IDs; render masks\n(as in the supplied stencil images)", "2D"),
    ("align", "5  Coordinate-system alignment", "Define world / fixture / CAD datums.\nRigid transform CAD <-> camera via\nPnP (solvePnP) on known fiducials or\nICP against the 3D scan", "CAL"),
    ("feat", "6  Feature extraction", "SIFT / ORB / AKAZE keypoints, oriented\nedge maps, contours, circles & lines\n(Hough), ArUco fiducials; 3D: FPFH,\nnormals, curvature", "2D"),
    ("det", "7  Part detection & segmentation", "Classical: edge-chamfer / template\nmatching with null calibration (this\nproject). Learned: YOLO / Mask R-CNN /\nSAM when labelled data exist", "2D"),
    ("reg", "8  CAD-to-real registration", "2D: homography (RANSAC) / ECC for\nplanar scenes.  Full pose: PnP.\n3D: global (RANSAC+FPFH) then ICP /\ncolored-ICP on point cloud vs CAD mesh", "3D"),
    ("pos", "9  Position comparison", "Compare detected pose vs nominal pose\nper part: dx, dy (mm) and rotation;\n3D: dx, dy, dz, roll/pitch/yaw.\nNeeds calibration for mm", "CAL"),
    ("dim", "10  Dimension measurement", "Sub-pixel edge fitting (ellipse / line /\ncircle), calibrated scale -> mm.  Height /\nflatness / depth need stereo, ToF or\nlaser profile; CAD-scan deviation map", "3D"),
    ("tol", "11  Tolerance verification", "Nominal +/- tolerance per feature\n(from GD&T), measurement-uncertainty\nbudget, Cp/Cpk, pass/fail decision\nwith guard bands", "CAL"),
    ("def", "12  Defect identification", "Missing / extra / swapped part, wrong\nsize, misalignment, damage (scratch,\ndent via anomaly detection / PatchCore\nor deviation heat-map in 3D)", "3D"),
    ("rep", "13  Final inspection report", "Per-part PASS / FAIL / UNCERTAIN, overlays,\nmeasured vs nominal table, traceability\n(serial, timestamp, calibration id),\nJSON/CSV/PDF, MES / QMS integration", "2D"),
]
COLOR = {"2D": C2D, "CAL": CCAL, "3D": C3D}
TAG = {"2D": "2D image only", "CAL": "needs calibration / known scale", "3D": "needs depth or 3D scan"}

fig, ax = plt.subplots(figsize=(22, 14.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

ax.text(50, 97.2, "Industrial CAD-vs-Real Inspection - High-Level System Architecture", ha="center",
        fontsize=22, fontweight="bold", color="#1b2a41")
ax.text(50, 94.4, "Present / absent  -  correct position  -  correct dimensions  -  alignment with CAD",
        ha="center", fontsize=13, color="#4a5a70")

# layout: 4 rows x up to 4 columns (snake), input and output nodes
BOX_W, BOX_H = 21.0, 17.0
xs = [4.0, 27.5, 51.0, 74.5]
rows_y = [70.0, 49.0, 28.0, 7.0]
positions = {}
order = [s[0] for s in STAGES]
grid = [order[0:4], order[4:8], order[8:12], order[12:13]]      # every row reads left -> right
for r, keys in enumerate(grid):
    for c, key in enumerate(keys):
        positions[key] = (xs[c] if r < 3 else xs[3], rows_y[r])
by_key = {s[0]: s for s in STAGES}

for key, (x, y) in positions.items():
    _, title, tech, cap = by_key[key]
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0.25,rounding_size=1.1",
                                fc="white", ec=COLOR[cap], lw=2.6))
    ax.add_patch(FancyBboxPatch((x, y + BOX_H - 4.2), BOX_W, 4.2, boxstyle="round,pad=0.25,rounding_size=1.1",
                                fc=COLOR[cap], ec=COLOR[cap], lw=2.6))
    ax.text(x + 1.0, y + BOX_H - 2.1, title, color="white", fontsize=12.5, fontweight="bold", va="center")
    ax.text(x + 1.0, y + BOX_H - 5.0, tech, fontsize=9.6, va="top", color="#222", linespacing=1.35)


def arrow(p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=22, lw=2.4, color="#33475b",
                                 connectionstyle=f"arc3,rad={rad}", zorder=5))


def mid_right(key):
    x, y = positions[key]
    return (x + BOX_W + 0.3, y + BOX_H / 2 - 2)


def mid_left(key):
    x, y = positions[key]
    return (x - 0.3, y + BOX_H / 2 - 2)


def mid_bottom(key):
    x, y = positions[key]
    return (x + BOX_W / 2, y - 0.3)


def mid_top(key):
    x, y = positions[key]
    return (x + BOX_W / 2, y + BOX_H + 0.3)


def elbow(src_key, dst_key):
    """Down from the bottom of src, along the channel between rows, down into the top of dst."""
    sx, sy = mid_bottom(src_key)
    dx, dy = mid_top(dst_key)
    channel = (sy + dy) / 2
    ax.plot([sx, sx, dx], [sy, channel, channel], color="#33475b", lw=2.4, solid_capstyle="round", zorder=5)
    arrow((dx, channel), (dx, dy))


for row in grid[:3]:
    for a_key, b_key in zip(row[:-1], row[1:]):
        arrow(mid_right(a_key), mid_left(b_key))
elbow(grid[0][-1], grid[1][0])          # 4 -> 5
elbow(grid[1][-1], grid[2][0])          # 8 -> 9
arrow(mid_bottom(grid[2][-1]), mid_top(grid[3][0]))          # 12 -> 13

# side panel (bottom-left, row 4 free area)
ax.add_patch(FancyBboxPatch((4.0, 7.0), 66.5, 17.0, boxstyle="round,pad=0.25,rounding_size=1.1",
                            fc="#ffffff", ec="#9aa7b8", lw=1.6, ls="--"))
ax.text(5.2, 22.4, "Tolerance definition and checking", fontsize=12.5, fontweight="bold", color="#1b2a41")
ax.text(5.2, 20.4,
        "- Source of truth: CAD nominal + GD&T (size +/- t, position, flatness, perpendicularity, true position, datums A|B|C).\n"
        "- Measured value = calibrated measurement (mm) with expected uncertainty U (calibration error, pixel size, edge-fit noise).\n"
        "- Rule: PASS if |measured - nominal| <= t - U ;  FAIL if > t + U ;  otherwise UNCERTAIN -> re-measure / human review\n"
        "  (guard-banded decision, ISO 14253-1 style).  Process capability tracked with Cp / Cpk over lots.\n"
        "- Position tolerances are evaluated in the CAD datum frame (after alignment), not in image pixels.\n"
        "- Validation: gauge R&R with certified artefacts; thresholds are set from measured repeatability, never guessed.",
        fontsize=9.6, va="top", color="#222", linespacing=1.45)

# legend
ax.legend(handles=[Patch(fc=C2D, label=TAG["2D"]), Patch(fc=CCAL, label=TAG["CAL"]), Patch(fc=C3D, label=TAG["3D"])],
          loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, fontsize=12, frameon=True, title=
          "Capability needed for the stage (colour of the box)", title_fontsize=11)

# input / output chips
ax.text(4.0, 90.3, "INPUT: camera images, CAD model (STEP) + masks, calibration target", fontsize=11.5,
        color="#1b2a41", fontweight="bold")
ax.text(96.0, 90.3, "OUTPUT: per-part status, measured vs nominal, report", fontsize=11.5, color="#1b2a41",
        fontweight="bold", ha="right")
ax.text(74.5, 3.2, "What the supplied sample implements: stages 3, 4, 6, 7, 8 (2D homography/ECC), 13.\n"
                   "Dimension / tolerance stages need calibration or 3D data that the sample does not contain.",
        fontsize=10, color="#7a1f1f", va="top")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=110, bbox_inches="tight", facecolor=BG)
print("saved", OUT)
