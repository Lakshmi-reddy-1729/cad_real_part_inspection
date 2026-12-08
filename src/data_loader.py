"""Loading and validation of the CAD / real / mask / JSON dataset files."""
from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

import config

LOGGER = logging.getLogger(__name__)
Source = Union[str, Path, bytes, bytearray, BinaryIO]


class DatasetError(Exception):
    """Raised when a dataset file is missing, unreadable or inconsistent."""


@dataclass(frozen=True)
class PartInfo:
    """One entry of the JSON part-name -> pixel-value mapping."""

    name: str
    value: int


@dataclass
class PartMapping:
    """Parsed JSON mapping."""

    parts: list[PartInfo]
    mask_name: str | None = None
    warnings: list[str] = field(default_factory=list)

    def value_to_name(self) -> dict[int, str]:
        return {p.value: p.name for p in self.parts}


@dataclass
class DatasetFiles:
    """Files discovered in a dataset folder."""

    cad: Path
    mask: Path
    mapping: Path
    real_images: list[Path]


# --------------------------------------------------------------------------
# low level readers
# --------------------------------------------------------------------------
def _read_bytes(source: Source, label: str) -> bytes:
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise DatasetError(f"{label}: file not found: {path}")
            return path.read_bytes()
        if isinstance(source, (bytes, bytearray)):
            return bytes(source)
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return data
    except OSError as exc:
        raise DatasetError(f"{label}: cannot read file ({exc})") from exc


def _open_image(source: Source, label: str) -> Image.Image:
    data = _read_bytes(source, label)
    if not data:
        raise DatasetError(f"{label}: file is empty")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError) as exc:
        raise DatasetError(f"{label}: cannot decode image ({exc})") from exc
    if image.width < 2 or image.height < 2:
        raise DatasetError(f"{label}: image is too small ({image.size})")
    return image


def load_image_bgr(source: Source, label: str = "image") -> np.ndarray:
    """Load an image as a uint8 BGR array (alpha is composited over black)."""
    image = _open_image(source, label)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (0, 0, 0))
        canvas.paste(rgba, mask=rgba.split()[-1])
        rgb = canvas
    else:
        rgb = image.convert("RGB")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def load_label_map(source: Source, label: str = "mask") -> np.ndarray:
    """Load a segmentation mask and return a 2-D integer label map.

    Masks may be stored as grayscale, palette or RGB images.  For RGB files
    the channel that carries the stencil values is selected automatically
    (the one with the most non-zero pixels); a warning is logged when more
    than one channel carries different information.
    """
    image = _open_image(source, label)
    array = np.asarray(image)
    if array.ndim == 2:
        return np.ascontiguousarray(array)
    channels = [array[..., c] for c in range(min(array.shape[2], 3))]
    counts = [int(np.count_nonzero(c)) for c in channels]
    best = int(np.argmax(counts))
    others_differ = any(
        counts[i] > 0 and not np.array_equal(channels[i], channels[best])
        for i in range(len(channels)) if i != best
    )
    if others_differ:
        LOGGER.warning("%s: several RGB channels carry different values; "
                       "using channel %d", label, best)
    return np.ascontiguousarray(channels[best])


# --------------------------------------------------------------------------
# JSON mapping
# --------------------------------------------------------------------------
_NAME_KEYS = ("Name", "name", "PartName", "part_name", "part")
_VALUE_KEYS = ("StencilValue", "stencil_value", "value", "Value", "PixelValue", "pixel_value")


def _first_key(entry: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in entry:
            return entry[key]
    return None


def load_part_mapping(source: Source, label: str = "part mapping") -> PartMapping:
    """Parse the JSON file that maps part names to mask pixel values.

    Supported layouts::

        {"Mask.bmp": [{"Name": "box", "StencilValue": 2}, ...]}
        [{"Name": "box", "StencilValue": 2}, ...]
        {"box": 2, "washer": 3}
    """
    raw = _read_bytes(source, label)
    try:
        document = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"{label}: invalid JSON ({exc})") from exc

    mask_name: str | None = None
    entries: list[tuple[object, object]] = []
    if isinstance(document, dict) and document and all(
            isinstance(v, list) for v in document.values()):
        mask_name = next(iter(document))
        for item in document[mask_name]:
            if not isinstance(item, dict):
                raise DatasetError(f"{label}: list entries must be objects")
            entries.append((_first_key(item, _NAME_KEYS), _first_key(item, _VALUE_KEYS)))
    elif isinstance(document, list):
        for item in document:
            if not isinstance(item, dict):
                raise DatasetError(f"{label}: list entries must be objects")
            entries.append((_first_key(item, _NAME_KEYS), _first_key(item, _VALUE_KEYS)))
    elif isinstance(document, dict) and document and all(
            isinstance(v, (int, float)) for v in document.values()):
        entries = list(document.items())
    else:
        raise DatasetError(f"{label}: unrecognised JSON structure")

    warnings: list[str] = []
    parts: list[PartInfo] = []
    seen: dict[int, str] = {}
    for name, value in entries:
        if not isinstance(name, str) or not name.strip():
            raise DatasetError(f"{label}: entry without a part name: {name!r}")
        try:
            value_int = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise DatasetError(f"{label}: part {name!r} has a non-integer pixel value") from exc
        if value_int != value or not 0 < value_int <= 65535:
            raise DatasetError(
                f"{label}: part {name!r} has an invalid pixel value {value!r} "
                "(must be an integer in 1..65535; 0 is the background)")
        if value_int in seen:
            warnings.append(f"pixel value {value_int} is shared by {seen[value_int]!r} "
                            f"and {name!r}; both parts share the same mask region")
        seen[value_int] = name
        parts.append(PartInfo(name=name, value=value_int))
    if not parts:
        raise DatasetError(f"{label}: no parts found")
    return PartMapping(parts=parts, mask_name=mask_name, warnings=warnings)


# --------------------------------------------------------------------------
# dataset discovery and consistency checks
# --------------------------------------------------------------------------
def _matches(name: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(p, name, re.IGNORECASE) for p in patterns)


def discover_dataset(folder: Union[str, Path]) -> DatasetFiles:
    """Locate the CAD image, mask, JSON and real image(s) inside ``folder``."""
    root = Path(folder)
    if not root.is_dir():
        raise DatasetError(f"dataset folder not found: {root}")
    files = sorted(p for p in root.iterdir() if p.is_file())
    jsons = [p for p in files if p.suffix.lower() == ".json"]
    masks = [p for p in files if p.suffix.lower() in config.MASK_EXTENSIONS
             and _matches(p.stem, config.MASK_PATTERNS)]
    images = [p for p in files if p.suffix.lower() in config.IMAGE_EXTENSIONS
              and p not in masks]
    cads = [p for p in images if _matches(p.stem, config.CAD_PATTERNS)]
    reals = [p for p in images if _matches(p.stem, config.REAL_PATTERNS)]

    missing = [label for label, found in
               (("CAD image (FG_*/ *_CAD.*)", cads), ("mask (Mask_*)", masks),
                ("part-mapping JSON (*.json)", jsons),
                ("real image (BG_*/ *_Real.*)", reals)) if not found]
    if missing:
        raise DatasetError("missing required files in "
                           f"{root}: " + ", ".join(missing))
    return DatasetFiles(cad=cads[0], mask=masks[0], mapping=jsons[0], real_images=reals)


def validate_consistency(cad_bgr: np.ndarray, label_map: np.ndarray,
                         real_bgr: np.ndarray) -> list[str]:
    """Check that the images are compatible; returns human-readable warnings.

    The mask must share the CAD pixel grid (it was rendered from it), so a
    mismatch is fatal.  A real image of another size is tolerated: the
    pipeline resizes it to the CAD frame, which is only meaningful when the
    aspect ratios agree, hence the warning.
    """
    warnings: list[str] = []
    if cad_bgr.shape[:2] != label_map.shape[:2]:
        raise DatasetError(
            f"CAD image {cad_bgr.shape[1]}x{cad_bgr.shape[0]} and mask "
            f"{label_map.shape[1]}x{label_map.shape[0]} have different sizes")
    if real_bgr.shape[:2] != cad_bgr.shape[:2]:
        cad_ar = cad_bgr.shape[1] / cad_bgr.shape[0]
        real_ar = real_bgr.shape[1] / real_bgr.shape[0]
        msg = (f"real image is {real_bgr.shape[1]}x{real_bgr.shape[0]} but the CAD image is "
               f"{cad_bgr.shape[1]}x{cad_bgr.shape[0]}; it will be resized to the CAD frame")
        if abs(cad_ar - real_ar) / cad_ar > 0.02:
            msg += " (aspect ratios differ, so geometry will be distorted)"
        warnings.append(msg)
    if not np.any(label_map):
        warnings.append("the segmentation mask contains no labelled pixels")
    return warnings
