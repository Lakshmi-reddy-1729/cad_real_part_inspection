# CAD-vs-Real Part Inspection

Decides, for every part of a CAD model, whether it is physically present in a photograph of the
assembled object, using classical computer vision (no training data, no paid APIs, runs locally).
Built for the VizExperts Applied *AI Developer Intern* assignment (Problem 1: working
implementation, Problem 2: high-level architecture).

> **Read this first - what the results do and do not mean.**
> The sample data has **no ground-truth presence/absence labels**, so **no accuracy, precision,
> recall or F1 is reported** - any such number would be invented. The "regression tests" below only
> check that the detector reacts to the edits that are *visible* in the three test photos.
> Of the 32 JSON parts, only **14 have a solid, visible region in this CAD view**; the other 18 are
> reported as `NOT_VISIBLE` (cannot be judged), not as missing.

---------------------------------------------------------------------------------------------------

## 1. Project overview

| Input | Role |
|---|---|
| `FG_00.png` | CAD render (4032x3024), dark synthetic shading |
| `Mask_00_00.bmp` | Stencil mask rendered from the CAD view (pixel value = part id) |
| `0000.json` | Part name -> stencil value (32 parts) |
| `BG_00*.png` | Real photographs (4032x3024) |

Output: per-part status (mandatory binary PRESENT/ABSENT plus an extended PRESENT / ABSENT /
UNCERTAIN / NOT_VISIBLE), a match score and p-value, five visualisations, CSV/JSON reports and a
Streamlit app.

## 2. Problem statement

*Problem 1* - for each CAD part decide PRESENT or ABSENT in the real image, robustly (lighting,
background, pose differences, similar parts, multiple instances), with visual evidence.
*Problem 2* - a scalable architecture for presence, position, dimension and alignment inspection
(see section 8).

## 3. Dataset structure (inspected, not assumed)

* All images are 4032x3024. The mask is stored as an **RGB BMP; only channel 0 carries the stencil
  value** (channels G, B are zero), so the loader selects the informative channel automatically.
* The mask contains **29 distinct labels (1-28, 32)**; values 29, 30, 31 are listed in the JSON but
  never appear in the mask (parts hidden in this view).
* Many parts exist only as **1-pixel rendering slivers** along borders (anti-aliasing). Counting
  raw pixels would be misleading, so regions must be both large *and* thick to count.
* Resulting visibility: **14 assessable parts** = box, 5 large washers, 5 front bolt heads
  (`hex nut style 1 ... 1.017-1.021`), the inside bolt thread (`M8_nuts_3`), the inside bolt head
  (`...1.028`) and a small left-edge nut (`...1.003`). The other **18 are `NOT_VISIBLE`**.
* The CAD view was rendered close to the photographed pose: with identity alignment, CAD outlines
  already land within ~10-30 px (full-res) of the real washers and bolts.
* The four photos share one camera pose. By comparing them I read the edits as (my visual
  interpretation, **not provided labels**):
  `BG_00` complete reference; `TestImage` top-right washer+bolt erased with a grey patch;
  `TestImage2` top-right washer+bolt present but shifted/rotated inside a grey patch;
  `TestImage3` top-left bolt head scribbled over (its washer still visible).

## 4. Proposed approach and why

| Alternative | Verdict for this dataset |
|---|---|
| Pixel-wise CAD/real difference | Rejected (forbidden; appearances differ completely) |
| SIFT/ORB + homography CAD->real | **Tried, fails**: the dark render yields ~340 keypoints; best run had 5 RANSAC inliers (< 15 needed). Kept as a validated candidate in the registration step so it is used when it works |
| Template matching of CAD appearance | Rejected: CAD shading/texture does not resemble the photo |
| Deep detection / segmentation | Rejected: **no labelled real images**; I will not pretend a trained model exists |
| **Outline matching of CAD-mask contours against oriented real-image edges, calibrated with a null distribution** | **Chosen**: uses only *geometry* (CAD silhouette), is invariant to colour/lighting, is explainable and gives a defensible significance test |

## 5. Computer-vision methodology

1. **Mask processing** - per stencil value: connected components; drop components `< 400 px` or
   thinner than 8 px (rendering slivers); a part is *assessable* if one region has >= 2000 px.
   Washers are filled to their disc (the bolt head hides the centre). Multiple disconnected regions
   are kept as separate instances (a part counts as detected if any instance is).
2. **Preprocessing** - CLAHE contrast normalisation for registration; plain grey + Gaussian
   (sigma 1.8) for edges. CLAHE is *not* used for edges (it amplifies paint/JPEG grain).
3. **Registration (CAD -> real)** - candidates: identity, SIFT+RANSAC (rejected here), ECC on gradient
   maps (translation / affine / homography, coarse-to-fine). Each candidate must move the object's
   corners by <= 3 % of the image diagonal. Selection is by what the task needs - the **mean outline
   support of the parts** under the transform - with a +0.01 gain required to prefer a more complex
   model. (Selecting by whole-image gradient correlation preferred a homography that was *worse* for
   the small parts: 0.58 vs 0.64 mean support - the reason for this design.) On this data identity wins.
4. **Edge map** - Canny with threshold = 6 x *median* gradient inside the object (robust noise
   estimate; unaffected by removing a bolt), fragments < 30 px discarded, plus 8 distance transforms,
   one per gradient orientation bin.
5. **Oriented chamfer support** - the part's outline (CAD contour mapped into the photo) is
   resampled to 160 points; a point is *supported* if an edge of compatible orientation (+-34 deg)
   lies within 2.5 px. The outline is shifted over a local window (radius = 20 % of the part
   diameter, 10-30 px at working scale) and the best position gives `match_score` = supported
   fraction and the displacement. Small radius -> a part cannot "borrow" its identical neighbour.
6. **Null distribution** - the *same outline and the same local search* are placed at up to 150
   random positions on the object that do not contain the part (fallback ladder: object -> image ->
   image-near, for huge parts like the box). `p` = (1 + #null >= observed) / (1 + N). A second,
   independent cue - **structure z-score** (gradient energy inside the footprint vs the null) -
   corroborates presence.
7. **Decision** (`config.DetectionConfig`):
   * **PRESENT**: support >= 0.55 **and** p <= 0.01 **and** structure z >= 2
   * **ABSENT**: (support < 0.40 **or** p > 0.05) **and** structure z < 2
   * **UNCERTAIN**: everything else, plus "chance support >= 0.85" (clutter) or too few null positions
   * p-value levels are clamped to the null's resolution `1/(N+1)` (otherwise PRESENT would be
     unattainable with small N - a bug found by a unit test).
   * Binary output: PRESENT / ABSENT equals the extended label; for UNCERTAIN it is PRESENT only if
     support >= 0.55 and p <= 0.05; for `NOT_VISIBLE` it is the default `ABSENT` (**no evidence**).
   * `match_score` is a fraction of supported outline, **not a calibrated probability**.

**How thresholds were selected - honestly:** significance levels (0.01/0.05) are conventional; the
0.55 "more than half the outline" support and 2.0 structure z were fixed a priori but *with
knowledge of the score ranges on the reference photo* (present parts scored 0.47-0.78, erased parts
0.17-0.26). With no labelled set they are **not validated for other scenes**. Several parts sit close
to the line (e.g. support 0.550 for washer 8 and bolt 25 on the reference), so small image changes can
flip them to UNCERTAIN.

## 6. System architecture (Problem 1 implementation)

```
inputs -> data_loader (validate) -> mask_processor (regions) ----------------------+
                       |                                                           |
                       +-> image_preprocessing -> image_registration (CAD->real)   |
                                                  |                                |
real image -> feature_extraction (oriented edges) -> part_detection (support, null, decision)
                                                  |
        report_generator (CSV/JSON)  <-  pipeline.InspectionResult  ->  result_visualization -> Streamlit app.py
```

## 7. Results on the supplied photos

Detector output (regenerate with `python run_batch.py --dataset data/sample`); parts changed
versus the complete reference are the ones listed:

| Photo | Present | Absent | Uncertain | Not visible | Change vs reference |
|---|---|---|---|---|---|
| `BG_00` (reference) | 13 | 0 | 1 | 18 | - (UNCERTAIN: bolt head `...1.019`, support 0.475) |
| `BG_00_TestImage` | 11 | 2 | 1 | 18 | `large_washer_1` and bolt `...1.021` -> **ABSENT** (support 0.17 / 0.26): matches the erased region |
| `BG_00_TestImage2` | 12 | 0 | 2 | 18 | `large_washer_1` -> UNCERTAIN (0.49); bolt `...1.021` still PRESENT (found displaced) |
| `BG_00_TestImage3` | 12 | 0 | 2 | 18 | bolt `...1.017` -> UNCERTAIN (0.53); its washer stays PRESENT |

The scribbled bolt head is **not** flagged ABSENT: scribbles create strong edges, so the structure
cue cannot separate drawn ink from real features. UNCERTAIN is the honest outcome.

Saved in `outputs/`: `visualizations/1_original_images.png`, `2_cad_parts_highlighted.png`,
`<photo>_3_real_detection.png`, `<photo>_4_comparison.png`, `<photo>_5_summary.png`,
`problem2_architecture.png`; `reports/<photo>.csv|json`, `reports/pytest_results.txt`;
`screenshots/01-07*.png` (live app).

**Reading the images:** GREEN = detected (solid outline at the matched position; white dots = outline
points backed by image edges), RED dashed = expected location where nothing was found,
AMBER dashed = uncertain. Numbers are mask pixel values. NOT_VISIBLE parts are deliberately not drawn
red - they are not known to be missing.

## 8. Problem Statement 2 - industrial architecture

Diagram: `outputs/visualizations/problem2_architecture.png` (regenerate with
`python docs/make_architecture_diagram.py`). Stages 1-13: acquisition, calibration, preprocessing,
CAD data extraction, coordinate alignment, feature extraction, detection/segmentation,
CAD-to-real registration, position comparison, dimension measurement, tolerance verification,
defect identification, report. Each box lists the technology and is colour-coded:

| Capability | What it enables | Needs |
|---|---|---|
| 2D image only (blue) | presence/absence, coarse relative position in pixels, visual alignment, defects visible in 2D | one image per view |
| Calibration / known scale (orange) | millimetre positions and dimensions *on a known plane*, PnP pose | checkerboard/ChArUco calibration, fixed camera, plane or fiducials, telecentric lens for best accuracy |
| Depth / 3D (purple) | height, flatness, depth, full 6-DoF pose, CAD-vs-scan deviation maps | stereo / ToF / structured light / laser scanner, point-cloud registration (RANSAC+FPFH then ICP) |

**Tolerances**: nominal and tolerance come from CAD/GD&T. A measurement carries an uncertainty U
(calibration, pixel size, edge-fit noise, from gauge R&R). Decision: PASS if |m - nominal| <= t - U,
FAIL if > t + U, otherwise UNCERTAIN (guard-banded, ISO 14253-1 style). Position tolerances are
checked in the CAD datum frame after alignment; Cp/Cpk tracks process capability. **The supplied
sample supports only stages 3, 4, 6, 7, 8 (2D) and 13** - it has no calibration or depth data, so no
millimetre claim is made anywhere in this project (displacements are in image pixels only).

## 9. Folder structure

```
cad_real_part_inspection/
  app.py                  Streamlit UI            run_batch.py   CLI (all photos -> outputs/)
  config.py               every threshold         requirements.txt
  src/data_loader.py      load/validate/discover  src/mask_processor.py   regions, slivers, footprints
  src/image_preprocessing.py  src/feature_extraction.py (oriented edges, SIFT)
  src/image_registration.py   src/part_detection.py (support, null, decision)
  src/pipeline.py         src/result_visualization.py   src/report_generator.py
  tests/                  65 tests (synthetic + sample-data regression)
  docs/make_architecture_diagram.py   data/sample/ (the 7 supplied files)   outputs/
```

## 10. Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 11. Run

```bash
streamlit run app.py                                   # UI at http://localhost:8501
python run_batch.py --dataset data/sample --out outputs   # all photos, ~10 s each
python docs/make_architecture_diagram.py
```
In the app: choose *Dataset folder* (default `data/sample`) or *Upload files* (CAD, mask, JSON, real),
pick the real image, press **Run inspection**. Tabs: Originals, CAD parts, Real detection, Comparison,
Results & export (CSV / JSON / PNG), Diagnostics (registration candidates, timings, thresholds).
Missing/corrupt files, bad JSON and size mismatches are shown as messages and never crash the app.
Other datasets: file names are discovered by pattern (`FG*`/`*_CAD*`, `*Mask*`, `*.json`, `BG*`/`*_Real*`).

## 12. Interpreting results

* `status_extended` is the reliable column. `status_binary` is the mandatory PRESENT/ABSENT view
  (default ABSENT for `NOT_VISIBLE`).
* `match_score` 0-1 = fraction of the CAD outline backed by edges; `p_value` = chance of that much
  support at random placements (floor 0.0066 with 150 samples); `structure_z` = interior structure
  vs chance; `displacement_px` = shift (full-res px) of the best match from the registered position.
* Detection rate = PRESENT / assessable parts (also reported over all 32).

## 13. Testing

```bash
python -m pytest tests -v        # last run: 65 passed in 45 s  (outputs/reports/pytest_results.txt)
```
Covers: missing/empty/corrupt files, invalid JSON and values, RGB-channel mask, size mismatch, empty
mask, unknown pixel values, slivers, multiple regions, completely missing parts, translation,
lighting change + noise, determinism, registration (translation recovery, SIFT rejection), CSV/JSON
export, rendering colours, the decision rule, and 6 regression tests on the real sample photos.
Also executed: the app via Streamlit's `AppTest` (including bad-folder and empty-folder cases) and in a
real headless Chromium (`outputs/screenshots`). Not tested: other datasets, other cameras, GPUs.

## 14. Limitations

* **No ground truth -> no accuracy figures.** Thresholds are unvalidated beyond this scene.
* 18/32 parts cannot be judged from this view; a second CAD/camera view would be needed.
* Assumes the CAD view is rendered near the photographed pose (registration is capped at 3 % of the
  diagonal). Large rotation/scale/perspective differences are not handled; failures are *reported*
  (weak-alignment warning) rather than hidden.
* **Identical parts cannot be told apart**: five identical washers/bolts - a swapped identical part
  is invisible to this method; only presence at the expected location is tested.
* Cannot separate drawn/painted marks from real structure (TestImage3 -> UNCERTAIN).
* Occlusion is only handled via the UNCERTAIN state; no explicit occlusion model.
* The box's null positions are weaker (image-near fallback); its PRESENT is less informative.
* 2D only: no dimensions, no depth, no millimetres.

## 15. Future improvements

Multi-view CAD renders to cover hidden parts; learn thresholds from a labelled set and report real
precision/recall; instance-identity check (markings, orientation) for identical parts; edge-based
robust registration with multi-start; calibrated mm measurements and the tolerance logic of section 8;
fine-tuned segmentation (SAM/Mask R-CNN) once labelled photos exist.
