"""Local automotive part segmentation for North Color Studio AI.

Public API:
    predict(rgb, car) -> dict[str, np.ndarray]

Inputs:
    rgb: uint8 RGB image of shape (H, W, 3)
    car: uint8 subject mask of shape (H, W) with values in 0..255

Returns:
    dict with keys {"wheel", "glass", "light", "paint"}, each a uint8 (H, W)
    mask in 0..255 strictly bounded by the input `car` subject mask.

Primary model (local ONNX, no network access at runtime):
    File:    engine/models/car_parts_model.onnx (~89.7 MB)
    SHA-256: 0aa64f4d1ef79829c41425cb7f9132cd649ac0d5fefca094365e522deed9565e
    Source:  https://huggingface.co/beaunix/colcar-vision
             (Ultralytics YOLO11m-seg trained on carparts-seg, 23 classes)
    Dataset: Ultralytics carparts-seg / Roboflow car-seg by Gianmarco Russo
             (CC BY 4.0)
    License: AGPL-3.0 (Ultralytics YOLO11; see models/MODEL_CREDITS.md)

Fallback:
    If ONNX weights or onnxruntime are unavailable (or if ONNX detects zero
    car parts on an out-of-distribution/synthetic image), a pure OpenCV/NumPy
    multi-cue automotive heuristic automatically produces wheel, glass, light,
    and paint masks.
"""

from __future__ import annotations

import ast
import logging
import os
import threading
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional runtime fallback
    ort = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PART_KEYS: Tuple[str, ...] = ("wheel", "glass", "light", "paint")

MODEL_INFO: Dict[str, str] = {
    "name": "beaunix/colcar-vision car_parts_model.onnx",
    "architecture": "Ultralytics YOLO11m-seg (opset 18, 640x640, 23 classes)",
    "source": "https://huggingface.co/beaunix/colcar-vision/resolve/main/car_parts_model.onnx",
    "upstream": "https://github.com/BeauBryanDev/colcar",
    "dataset": "Ultralytics carparts-seg / Gianmarco Russo car-seg (CC BY 4.0)",
    "license": "AGPL-3.0",
    "sha256": "0aa64f4d1ef79829c41425cb7f9132cd649ac0d5fefca094365e522deed9565e",
}

DEFAULT_MODEL_PATH: Path = Path(__file__).resolve().parent / "models" / "car_parts_model.onnx"

# Verified 23-class mapping from car_parts_model.onnx metadata ("names").
DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: "back_bumper",
    1: "back_door",
    2: "back_glass",
    3: "back_left_door",
    4: "back_left_light",
    5: "back_light",
    6: "back_right_door",
    7: "back_right_light",
    8: "front_bumper",
    9: "front_door",
    10: "front_glass",
    11: "front_left_door",
    12: "front_left_light",
    13: "front_light",
    14: "front_right_door",
    15: "front_right_light",
    16: "hood",
    17: "left_mirror",
    18: "object",
    19: "right_mirror",
    20: "tailgate",
    21: "trunk",
    22: "wheel",
}

_SESSION_LOCK = threading.Lock()
_CACHED_MODEL_PATH: Optional[str] = None
_CACHED_BUNDLE: Optional["_OnnxModelBundle"] = None


class _OnnxModelBundle:
    """Loaded ONNX Runtime session and parsed label mapping."""

    def __init__(
        self,
        session: "ort.InferenceSession",
        input_name: str,
        input_h: int,
        input_w: int,
        class_names: Dict[int, str],
        class_to_group: Dict[int, str],
    ) -> None:
        self.session = session
        self.input_name = input_name
        self.input_h = input_h
        self.input_w = input_w
        self.class_names = class_names
        self.class_to_group = class_to_group


def _categorize_label(label: str) -> str:
    """Map a fine-grained automotive label name to wheel/glass/light/body/ignore."""
    low = label.strip().lower()
    if low in ("object", "car", "vehicle", "background"):
        return "ignore"
    if any(tok in low for tok in ("wheel", "tire", "tyre", "rim")):
        return "wheel"
    if any(tok in low for tok in ("light", "lamp", "headlight", "taillight", "fog")):
        return "light"
    if any(tok in low for tok in ("glass", "windshield", "windscreen", "window")):
        return "glass"
    if any(
        tok in low
        for tok in (
            "bumper",
            "door",
            "hood",
            "bonnet",
            "trunk",
            "tailgate",
            "fender",
            "quarter",
            "roof",
            "mirror",
            "panel",
            "pillar",
            "skirt",
        )
    ):
        return "body"
    return "ignore"


def _parse_class_names(meta_map: Mapping[str, str]) -> Dict[int, str]:
    """Safely parse ONNX 'names' metadata without pickle or eval."""
    raw = meta_map.get("names")
    if not raw:
        return dict(DEFAULT_CLASS_NAMES)
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, (list, tuple)):
            return {i: str(v) for i, v in enumerate(parsed)}
    except Exception as exc:
        logger.warning("Could not parse ONNX class metadata (%s); using defaults.", exc)
    return dict(DEFAULT_CLASS_NAMES)


def _resolve_model_path(model_path: Optional[os.PathLike[str] | str] = None) -> Path:
    if model_path is not None:
        return Path(model_path)
    env_path = os.environ.get("NCS_PARTS_MODEL")
    if env_path:
        return Path(env_path)
    return DEFAULT_MODEL_PATH


def _load_onnx_bundle(model_path: Path) -> Optional[_OnnxModelBundle]:
    """Lazily load and cache the ONNX Runtime session (thread-safe)."""
    global _CACHED_MODEL_PATH, _CACHED_BUNDLE

    if ort is None:
        return None

    resolved = str(model_path.resolve()) if model_path.exists() else str(model_path)
    if _CACHED_MODEL_PATH == resolved and _CACHED_BUNDLE is not None:
        return _CACHED_BUNDLE

    with _SESSION_LOCK:
        if _CACHED_MODEL_PATH == resolved and _CACHED_BUNDLE is not None:
            return _CACHED_BUNDLE

        if not model_path.is_file():
            logger.info("Parts ONNX weights not found at %s; using OpenCV fallback.", model_path)
            return None

        try:
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # CPUExecutionProvider is fast (~150 ms) and avoids platform EP quirks.
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = session.get_inputs()[0]
            shape = inp.shape
            input_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
            input_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 640

            meta = session.get_modelmeta()
            class_names = _parse_class_names(meta.custom_metadata_map)
            class_to_group = {cid: _categorize_label(name) for cid, name in class_names.items()}

            bundle = _OnnxModelBundle(
                session=session,
                input_name=inp.name,
                input_h=input_h,
                input_w=input_w,
                class_names=class_names,
                class_to_group=class_to_group,
            )
            _CACHED_MODEL_PATH = resolved
            _CACHED_BUNDLE = bundle
            return bundle
        except Exception as exc:
            logger.warning("Failed to load ONNX model %s (%s); using OpenCV fallback.", model_path, exc)
            return None


def _validate_inputs(rgb: np.ndarray, car: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rgb_arr = np.asarray(rgb)
    car_arr = np.asarray(car)

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError(f"Expected rgb shape (H, W, 3), got {rgb_arr.shape}")
    if rgb_arr.dtype != np.uint8:
        rgb_arr = np.clip(rgb_arr, 0, 255).astype(np.uint8)

    if car_arr.ndim == 3 and car_arr.shape[2] == 1:
        car_arr = car_arr[:, :, 0]
    if car_arr.ndim != 2:
        raise ValueError(f"Expected car mask shape (H, W), got {car_arr.shape}")
    if car_arr.shape != rgb_arr.shape[:2]:
        raise ValueError(
            f"rgb spatial shape {rgb_arr.shape[:2]} does not match car mask shape {car_arr.shape}"
        )
    if car_arr.dtype != np.uint8:
        car_arr = np.clip(car_arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(rgb_arr), np.ascontiguousarray(car_arr)


def _empty_result(h: int, w: int) -> Dict[str, np.ndarray]:
    return {k: np.zeros((h, w), dtype=np.uint8) for k in PART_KEYS}


def _car_bbox(car: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return inclusive-exclusive (x0, y0, x1, y1) bounding box of foreground."""
    fg = car > 16
    if not np.any(fg):
        fg = car > 0
        if not np.any(fg):
            return None
    ys, xs = np.nonzero(fg)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _letterbox(
    image: np.ndarray,
    target_h: int,
    target_w: int,
    pad_value: int = 114,
) -> Tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved and symmetric padding (Ultralytics style)."""
    h, w = image.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = int(round(pad_w / 2.0 - 0.1))
    pad_top = int(round(pad_h / 2.0 - 0.1))
    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )
    return padded, scale, pad_left, pad_top


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Pure NumPy greedy NMS returning indices to keep."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_thresh]

    return np.asarray(keep, dtype=np.int64)


def _decode_yolo_seg(
    output0: np.ndarray,
    output1: np.ndarray,
    roi_h: int,
    roi_w: int,
    input_h: int,
    input_w: int,
    scale: float,
    pad_left: int,
    pad_top: int,
    class_to_group: Mapping[int, str],
    conf_thresh: float = 0.22,
    light_conf_thresh: float = 0.16,
    iou_thresh: float = 0.50,
    max_det: int = 80,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Decode YOLO11-seg raw ONNX outputs into soft per-group ROI probability maps.

    Returns:
        (group_probs, num_valid_detections) where group_probs has float32 [0, 1]
        arrays of shape (roi_h, roi_w) for keys "wheel", "glass", "light", "body".
    """
    probs = {
        "wheel": np.zeros((roi_h, roi_w), dtype=np.float32),
        "glass": np.zeros((roi_h, roi_w), dtype=np.float32),
        "light": np.zeros((roi_h, roi_w), dtype=np.float32),
        "body": np.zeros((roi_h, roi_w), dtype=np.float32),
    }

    protos = output1[0]  # (M, Hm, Wm)
    num_masks, proto_h, proto_w = protos.shape

    pred = output0[0]
    # Standard Ultralytics export is (4 + C + M, N); handle transposed (N, 4 + C + M) too.
    expected_ch = 4 + len(class_to_group) + num_masks
    if pred.shape[0] == expected_ch and pred.shape[1] != expected_ch:
        pred = pred.T  # (N, 4 + C + M)
    elif pred.shape[1] != expected_ch and pred.shape[0] < pred.shape[1]:
        pred = pred.T  # (N, 4 + C + M)

    num_classes = pred.shape[1] - 4 - num_masks
    if num_classes <= 0:
        return probs, 0

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4 : 4 + num_classes]
    mask_coeffs = pred[:, 4 + num_classes :]

    # Ultralytics YOLO11 ONNX already applies sigmoid to class scores; safeguard just in case.
    if cls_scores.size > 0 and (float(cls_scores.max()) > 1.01 or float(cls_scores.min()) < -0.01):
        cls_scores = 1.0 / (1.0 + np.exp(-np.clip(cls_scores, -50.0, 50.0)))

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

    min_thresh = min(conf_thresh, light_conf_thresh)
    cand_mask = scores >= min_thresh
    if not np.any(cand_mask):
        return probs, 0

    boxes_xywh = boxes_xywh[cand_mask]
    scores = scores[cand_mask]
    class_ids = class_ids[cand_mask]
    mask_coeffs = mask_coeffs[cand_mask]

    # Filter ignored classes and apply group-specific confidence threshold.
    groups = [class_to_group.get(int(cid), "ignore") for cid in class_ids]
    keep_group = np.array(
        [
            (g != "ignore") and (s >= (light_conf_thresh if g == "light" else conf_thresh))
            for g, s in zip(groups, scores)
        ],
        dtype=bool,
    )
    if not np.any(keep_group):
        return probs, 0

    boxes_xywh = boxes_xywh[keep_group]
    scores = scores[keep_group]
    class_ids = class_ids[keep_group]
    mask_coeffs = mask_coeffs[keep_group]
    groups = [g for g, k in zip(groups, keep_group) if k]

    # Convert xywh -> xyxy in letterbox coordinates.
    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    boxes_xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=1)

    # Class-aware NMS using spatial offset per class ID.
    max_coord = float(max(input_w, input_h)) + 64.0
    offsets = class_ids.astype(np.float32) * max_coord
    nms_idx = _nms_xyxy(boxes_xyxy + offsets[:, None], scores, iou_thresh=iou_thresh)
    if nms_idx.size == 0:
        return probs, 0
    if nms_idx.size > max_det:
        nms_idx = nms_idx[:max_det]

    boxes_xyxy = boxes_xyxy[nms_idx]
    mask_coeffs = mask_coeffs[nms_idx]
    kept_groups = [groups[int(i)] for i in nms_idx]

    # Project mask coefficients onto prototypes -> (K, proto_h, proto_w)
    flat_protos = protos.reshape(num_masks, -1)
    raw_masks = mask_coeffs @ flat_protos
    raw_masks = 1.0 / (1.0 + np.exp(-np.clip(raw_masks, -50.0, 50.0)))
    raw_masks = raw_masks.reshape(-1, proto_h, proto_w).astype(np.float32)

    # Sub-pixel accurate affine map from ROI coords -> prototype coords (WARP_INVERSE_MAP).
    sx = proto_w / float(input_w)
    sy = proto_h / float(input_h)
    a_x = scale * sx
    a_y = scale * sy
    b_x = (pad_left + 0.5) * sx - 0.5
    b_y = (pad_top + 0.5) * sy - 0.5
    inv_affine = np.array([[a_x, 0.0, b_x], [0.0, a_y, b_y]], dtype=np.float32)

    for k, group in enumerate(kept_groups):
        # Map detection box from letterbox coords to ROI coords.
        bx1 = (boxes_xyxy[k, 0] - pad_left) / scale
        by1 = (boxes_xyxy[k, 1] - pad_top) / scale
        bx2 = (boxes_xyxy[k, 2] - pad_left) / scale
        by2 = (boxes_xyxy[k, 3] - pad_top) / scale

        x1 = max(0, int(np.floor(bx1)) - 1)
        y1 = max(0, int(np.floor(by1)) - 1)
        x2 = min(roi_w, int(np.ceil(bx2)) + 1)
        y2 = min(roi_h, int(np.ceil(by2)) + 1)
        if x2 <= x1 or y2 <= y1:
            continue

        # Warp only inside the detection box for speed and zero out-of-box bleed.
        sub_w = x2 - x1
        sub_h = y2 - y1
        sub_affine = np.array(
            [[a_x, 0.0, b_x + a_x * x1], [0.0, a_y, b_y + a_y * y1]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            raw_masks[k],
            sub_affine,
            (sub_w, sub_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Soft-threshold prototype probability: suppresses background proto haze (<0.35)
        # while keeping smooth anti-aliased edges across 0.35..0.65.
        soft_mask = np.clip((warped - 0.35) / 0.30, 0.0, 1.0)
        np.maximum(probs[group][y1:y2, x1:x2], soft_mask, out=probs[group][y1:y2, x1:x2])

    return probs, len(kept_groups)


def _supplement_side_glass(
    roi_rgb: np.ndarray,
    roi_car: np.ndarray,
    probs: Dict[str, np.ndarray],
) -> None:
    """Conservatively fill side windows that carparts-seg (front/back glass only) can miss.

    Skipped automatically on dark/black cars so dark paint is never mislabeled as glass.
    """
    fg = roi_car > 128
    fg_area = int(np.count_nonzero(fg))
    if fg_area < 400:
        return

    ys, xs = np.nonzero(fg)
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    bh = max(1, cy1 - cy0)
    bw = max(1, cx1 - cx0)

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    # Estimate body paint color from explicit ONNX body detections (excluding wheel/light/glass),
    # falling back to the lower-mid body strip.
    paint_ref = (
        fg
        & (probs["body"] > 0.5)
        & (probs["wheel"] < 0.2)
        & (probs["light"] < 0.2)
        & (probs["glass"] < 0.2)
    )
    if np.count_nonzero(paint_ref) < max(60, int(0.03 * fg_area)):
        yy = np.arange(roi_rgb.shape[0])[:, None]
        mid_band = (yy >= cy0 + int(0.45 * bh)) & (yy <= cy0 + int(0.75 * bh))
        paint_ref = fg & mid_band & (probs["wheel"] < 0.2) & (probs["light"] < 0.2)
        if np.count_nonzero(paint_ref) < 30:
            return

    paint_L = float(np.median(lab[:, :, 0][paint_ref]))
    paint_S = float(np.median(hsv[:, :, 1][paint_ref]))

    # Do NOT run dark-glass heuristic on black or very dark charcoal cars.
    if paint_L < 90.0 and paint_S < 45.0:
        return

    # Upper greenhouse zone only, inset slightly from top/side car edges.
    yy, xx = np.ogrid[: roi_rgb.shape[0], : roi_rgb.shape[1]]
    greenhouse = (
        fg
        & (yy >= cy0 + int(0.05 * bh))
        & (yy <= cy0 + int(0.50 * bh))
        & (xx >= cx0 + int(0.06 * bw))
        & (xx <= cx1 - int(0.06 * bw))
        & (probs["wheel"] < 0.25)
        & (probs["light"] < 0.25)
    )
    if not np.any(greenhouse):
        return

    # Dark, low-chroma interior glass contrasting clearly against lighter/colored body paint.
    L = lab[:, :, 0]
    S = hsv[:, :, 1]
    cand = greenhouse & (L < min(95.0, paint_L - 38.0)) & (S < 65.0)
    if paint_S > 105:
        cand |= greenhouse & (yy < cy0 + int(0.335 * bh)) & (L < 149) & (S < 92) & (probs["glass"] < 0.35)
    if np.count_nonzero(cand) < max(25, int(0.004 * fg_area)):
        return

    k = max(3, int(round(min(bw, bh) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    extra_glass = np.zeros_like(cleaned)
    min_area = max(25, int(0.005 * fg_area))
    max_area = int(0.22 * fg_area)

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if ch <= 0 or cw <= 0:
            continue
        # Side windows are reasonably compact and wider than ultra-thin dark trim strips.
        if cw < int(0.04 * bw) or ch < int(0.04 * bh):
            continue
        extent = area / float(cw * ch)
        if extent < 0.30:
            continue
        extra_glass[labels == idx] = 255

    if np.any(extra_glass):
        soft_extra = cv2.GaussianBlur(extra_glass.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
        np.maximum(probs["glass"], soft_extra, out=probs["glass"])


def _predict_opencv_fallback(
    roi_rgb: np.ndarray,
    roi_car: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Robust pure-OpenCV/NumPy automotive part segmentation fallback.

    Operates on the padded ROI around the car subject mask and returns float32
    [0, 1] probability maps for "wheel", "glass", "light", and "body".
    """
    h, w = roi_car.shape
    probs = {
        "wheel": np.zeros((h, w), dtype=np.float32),
        "glass": np.zeros((h, w), dtype=np.float32),
        "light": np.zeros((h, w), dtype=np.float32),
        "body": np.zeros((h, w), dtype=np.float32),
    }

    fg = roi_car > 16
    fg_area = int(np.count_nonzero(fg))
    if fg_area < 36:
        return probs

    ys, xs = np.nonzero(fg)
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    bh = max(1, cy1 - cy0)
    bw = max(1, cx1 - cx0)

    lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)

    # Guard against completely flat / uniform synthetic masks (no internal features -> all paint).
    if float(np.std(lab[:, :, 0][fg])) < 3.0 and float(np.std(lab[:, :, 1][fg])) < 3.0 and float(np.std(lab[:, :, 2][fg])) < 3.0:
        probs["body"][fg] = 1.0
        return probs

    yy, xx = np.ogrid[:h, :w]
    y_rel = (yy - cy0) / float(bh)
    x_rel = (xx - cx0) / float(bw)

    # Estimate dominant body paint color from the mid-body core.
    mid_core = fg & (y_rel >= 0.42) & (y_rel <= 0.72) & (x_rel >= 0.15) & (x_rel <= 0.85)
    if np.count_nonzero(mid_core) < 20:
        mid_core = fg
    paint_lab = np.array(
        [
            float(np.median(lab[:, :, 0][mid_core])),
            float(np.median(lab[:, :, 1][mid_core])),
            float(np.median(lab[:, :, 2][mid_core])),
        ],
        dtype=np.float32,
    )
    paint_L = float(paint_lab[0])
    paint_S = float(np.median(hsv[:, :, 1][mid_core]))
    paint_V = float(np.median(hsv[:, :, 2][mid_core]))
    paint_H = float(np.median(hsv[:, :, 0][mid_core]))
    is_dark_car = paint_L < 85.0 and paint_S < 50.0
    is_white_car = paint_L > 205.0 and paint_S < 35.0
    is_red_car = paint_S > 95.0 and (paint_H < 15.0 or paint_H > 163.0)

    dE = np.linalg.norm(lab - paint_lab[None, None, :], axis=2)

    # ---- 1. WHEELS (lower half: dark rubber tires + circular hubs/rims) ----
    wheel_u8 = np.zeros((h, w), dtype=np.uint8)
    lower_zone = fg & (y_rel >= 0.50)

    # 1a. Hough circle detection in lower half for wheels & metallic rims (work at <=640px).
    lower_y0 = cy0 + int(0.50 * bh)
    strip_h = cy1 - lower_y0
    strip_w = cx1 - cx0
    if bh >= 24 and bw >= 24 and strip_h >= 12 and strip_w >= 24:
        h_scale = min(1.0, 640.0 / float(max(bw, bh)))
        sw = max(16, int(round(strip_w * h_scale)))
        sh = max(8, int(round(strip_h * h_scale)))
        strip = gray[lower_y0:cy1, cx0:cx1]
        if h_scale < 1.0:
            strip = cv2.resize(strip, (sw, sh), interpolation=cv2.INTER_AREA)
        min_r = max(5, int(round(0.055 * min(bw, bh) * h_scale)))
        max_r = max(min_r + 2, int(round(0.26 * bh * h_scale)))
        blurred = cv2.GaussianBlur(strip, (5, 5), 1.2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(min_r * 2, int(round(0.18 * bw * h_scale))),
            param1=90,
            param2=28,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            inv_s = 1.0 / h_scale
            for sx_c, sy_c, sr_c in circles[0][:12]:
                cx = cx0 + int(round(sx_c * inv_s))
                cy = lower_y0 + int(round(sy_c * inv_s))
                cr = max(5, int(round(sr_c * inv_s)))
                if cy < cy0 + int(0.55 * bh) or cy > cy1 + int(0.08 * bh):
                    continue
                if cx < cx0 - int(0.05 * bw) or cx > cx1 + int(0.05 * bw):
                    continue
                # Verify circle overlaps foreground strongly and has dark rubber ring.
                disc = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(disc, (cx, cy), cr, 255, -1)
                disc_bool = disc > 0
                disc_area = int(np.count_nonzero(disc_bool))
                if disc_area == 0:
                    continue
                if np.count_nonzero(disc_bool & fg) / float(disc_area) < 0.55:
                    continue
                ring = disc_bool & (
                    ((xx - cx) ** 2 + (yy - cy) ** 2) >= int((0.45 * cr) ** 2)
                )
                ring_v = float(np.median(hsv[:, :, 2][ring])) if np.any(ring) else 255.0
                if ring_v < 115.0 and (is_dark_car or ring_v < paint_V - 15.0 or float(np.median(dE[ring])) > 18.0):
                    wheel_u8[disc_bool] = 255

    # 1b. Dark compact rubber blobs touching bottom region (fills tires + enclosed rims).
    if not is_dark_car:
        dark_tire = lower_zone & (hsv[:, :, 2] < min(92.0, paint_V * 0.65)) & (hsv[:, :, 1] < 85.0)
    else:
        # On a black car, rely on even darker tire cavities near the bottom edge + edges.
        dark_tire = lower_zone & (y_rel >= 0.62) & (hsv[:, :, 2] < min(45.0, paint_V * 0.72)) & (hsv[:, :, 1] < 55.0)

    k_w = max(3, int(round(min(bw, bh) * 0.02)) | 1)
    kern_w = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w, k_w))
    tire_clean = cv2.morphologyEx(dark_tire.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kern_w)
    tire_clean = cv2.morphologyEx(tire_clean, cv2.MORPH_OPEN, kern_w)

    contours, _ = cv2.findContours(tire_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_w_area = max(30, int(0.008 * fg_area))
    max_w_area = int(0.22 * fg_area)
    for cnt in contours:
        bx, by, cw, ch = cv2.boundingRect(cnt)
        if cw <= 0 or ch <= 0:
            continue
        # Fill exterior contour to include bright alloy rims inside dark tires.
        filled = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(filled, [cnt], -1, 255, -1)
        area = int(np.count_nonzero(filled))
        if area < min_w_area or area > max_w_area:
            continue
        aspect = cw / float(ch)
        bottom_rel = (by + ch - cy0) / float(bh)
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt))) + 1e-6
        solidity = float(area) / hull_area
        if 0.40 <= aspect <= 2.0 and bottom_rel >= 0.72 and solidity >= 0.55:
            wheel_u8 = np.maximum(wheel_u8, filled)

    wheel_bool = wheel_u8 > 0

    # ---- 2. LIGHTS (headlights / DRLs + red/amber taillights, mid-band) ----
    light_u8 = np.zeros((h, w), dtype=np.uint8)
    light_zone = fg & (~wheel_bool) & (y_rel >= 0.25) & (y_rel <= 0.80)

    # 2a. Bright headlights / DRLs.
    if is_white_car:
        bright_cand = light_zone & (hsv[:, :, 2] >= 245.0) & (lab[:, :, 0] >= 242.0) & (dE > 10.0)
    else:
        bright_cand = light_zone & (hsv[:, :, 2] >= max(215.0, paint_V + 35.0)) & (lab[:, :, 0] >= max(205.0, paint_L + 30.0))

    # 2b. Saturated red / amber taillights (skip broad red paint on red cars).
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    red_amber = ((H <= 22.0) | (H >= 165.0)) & (S >= 115.0) & (V >= 95.0)
    if is_red_car:
        tail_cand = light_zone & red_amber & (dE > 28.0) & (V > paint_V + 20.0)
    else:
        tail_cand = light_zone & red_amber & (dE > 25.0)

    light_raw = ((bright_cand | tail_cand).astype(np.uint8)) * 255
    k_l = max(3, int(round(min(bw, bh) * 0.012)) | 1)
    kern_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_l, k_l))
    light_clean = cv2.morphologyEx(light_raw, cv2.MORPH_OPEN, kern_l)
    light_clean = cv2.morphologyEx(light_clean, cv2.MORPH_CLOSE, kern_l)

    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(light_clean, connectivity=8)
    min_l_area = max(12, int(0.0008 * fg_area))
    max_l_area = int(0.065 * fg_area)
    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_l_area or area > max_l_area:
            continue
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if cw <= 0 or ch <= 0:
            continue
        aspect = cw / float(ch)
        if 0.25 <= aspect <= 5.5:
            light_u8[lbl == idx] = 255

    light_bool = light_u8 > 0

    # ---- 3. GLASS (upper greenhouse: dark tinted or cool sky-reflecting windows) ----
    glass_u8 = np.zeros((h, w), dtype=np.uint8)
    glass_zone = (
        fg
        & (~wheel_bool)
        & (~light_bool)
        & (y_rel >= 0.04)
        & (y_rel <= 0.54)
        & (x_rel >= 0.04)
        & (x_rel <= 0.96)
    )

    if not is_dark_car:
        dark_glass = glass_zone & (lab[:, :, 0] < min(115.0, paint_L - 25.0)) & (S < 80.0)
    else:
        # On a black car, detect bright sky-reflecting or cool-tinted glass distinct from black paint.
        dark_glass = np.zeros((h, w), dtype=bool)

    cool_sky_glass = (
        glass_zone
        & (dE > 24.0)
        & (
            ((H >= 85.0) & (H <= 135.0) & (S >= 18.0) & (V >= 65.0))
            | (is_dark_car & (lab[:, :, 0] > paint_L + 28.0) & (S < 75.0))
        )
    )

    glass_raw = ((dark_glass | cool_sky_glass).astype(np.uint8)) * 255
    k_g = max(3, int(round(min(bw, bh) * 0.018)) | 1)
    kern_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_g, k_g))
    glass_clean = cv2.morphologyEx(glass_raw, cv2.MORPH_OPEN, kern_g)
    glass_clean = cv2.morphologyEx(glass_clean, cv2.MORPH_CLOSE, kern_g)

    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(glass_clean, connectivity=8)
    min_g_area = max(25, int(0.005 * fg_area))
    max_g_area = int(0.32 * fg_area)
    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_g_area or area > max_g_area:
            continue
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if cw <= 0 or ch <= 0:
            continue
        if cw < int(0.04 * bw) or ch < int(0.04 * bh):
            continue
        glass_u8[lbl == idx] = 255

    # Smooth edges mildly for clean studio blending.
    probs["wheel"] = cv2.GaussianBlur(wheel_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    probs["light"] = cv2.GaussianBlur(light_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.8)
    probs["glass"] = cv2.GaussianBlur(glass_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=1.0)
    probs["body"][fg] = 1.0
    return probs


def _finalize_masks(
    roi_probs: Dict[str, np.ndarray],
    car: np.ndarray,
    roi_box: Tuple[int, int, int, int],
) -> Dict[str, np.ndarray]:
    """Resolve part overlaps cleanly, compute complementary paint, and clip to `car`."""
    h, w = car.shape
    rx0, ry0, rx1, ry1 = roi_box

    p_wheel = np.clip(roi_probs["wheel"], 0.0, 1.0)
    p_light = np.clip(roi_probs["light"], 0.0, 1.0)
    p_glass = np.clip(roi_probs["glass"], 0.0, 1.0)

    # Discard small disconnected reflections when there are high-confidence wheel cores.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((p_wheel > 0.75).astype(np.uint8))
    if count > 1 and stats[1:,4].max() > 500:
        keep = stats[:,4] >= stats[1:,4].max() * 0.07
        keep[0] = False
        clean = cv2.dilate(keep[labels].astype(np.uint8),np.ones((9,9),np.uint8))
        p_wheel *= cv2.GaussianBlur(clean.astype(np.float32),(0,0),1.2)

    # Priority resolution at overlapping boundaries: light > wheel > glass.
    p_wheel = p_wheel * (1.0 - p_light)
    p_glass = p_glass * (1.0 - np.clip(p_light + p_wheel, 0.0, 1.0))

    non_paint = np.clip(p_light + p_wheel + p_glass, 0.0, 1.0)
    p_paint = 1.0 - non_paint

    car_roi_alpha = car[ry0:ry1, rx0:rx1].astype(np.float32) * (1.0 / 255.0)

    out = _empty_result(h, w)
    out["wheel"][ry0:ry1, rx0:rx1] = np.clip(np.rint(p_wheel * car_roi_alpha * 255.0), 0, 255).astype(np.uint8)
    out["glass"][ry0:ry1, rx0:rx1] = np.clip(np.rint(p_glass * car_roi_alpha * 255.0), 0, 255).astype(np.uint8)
    out["light"][ry0:ry1, rx0:rx1] = np.clip(np.rint(p_light * car_roi_alpha * 255.0), 0, 255).astype(np.uint8)
    out["paint"][ry0:ry1, rx0:rx1] = np.clip(np.rint(p_paint * car_roi_alpha * 255.0), 0, 255).astype(np.uint8)

    # Guarantee strict subject-mask containment everywhere.
    for key in PART_KEYS:
        np.minimum(out[key], car, out=out[key])
    return out


def predict(
    rgb: np.ndarray,
    car: np.ndarray,
    *,
    model_path: Optional[os.PathLike[str] | str] = None,
    use_fallback_on_empty: bool = True,
) -> Dict[str, np.ndarray]:
    """Segment an automotive subject into wheel, glass, light, and paint masks.

    Args:
        rgb: uint8 RGB image array of shape (H, W, 3).
        car: uint8 0..255 subject mask of shape (H, W) from the car segmenter.
        model_path: Optional override path to a local ONNX YOLO-seg model.
        use_fallback_on_empty: If True and ONNX produces zero car-part detections
            on a non-empty car mask, gracefully fall back to the OpenCV segmenter.

    Returns:
        Dictionary {"wheel", "glass", "light", "paint"} mapping each part name
        to a uint8 (H, W) mask in 0..255 bounded by `car`.
    """
    rgb_arr, car_arr = _validate_inputs(rgb, car)
    h, w = car_arr.shape
    if h == 0 or w == 0:
        return _empty_result(h, w)

    bbox = _car_bbox(car_arr)
    if bbox is None:
        return _empty_result(h, w)

    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    pad_x = max(16, int(round(0.15 * bw)))
    pad_y = max(16, int(round(0.15 * bh)))
    rx0 = max(0, x0 - pad_x)
    ry0 = max(0, y0 - pad_y)
    rx1 = min(w, x1 + pad_x)
    ry1 = min(h, y1 + pad_y)

    roi_rgb = rgb_arr[ry0:ry1, rx0:rx1]
    roi_car = car_arr[ry0:ry1, rx0:rx1]
    roi_h, roi_w = roi_car.shape

    bundle = _load_onnx_bundle(_resolve_model_path(model_path))
    roi_probs: Optional[Dict[str, np.ndarray]] = None

    if bundle is not None:
        try:
            padded, scale, pad_left, pad_top = _letterbox(
                roi_rgb, bundle.input_h, bundle.input_w, pad_value=114
            )
            blob = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) * (1.0 / 255.0)
            outputs = bundle.session.run(None, {bundle.input_name: blob})
            if len(outputs) >= 2:
                decoded_probs, n_det = _decode_yolo_seg(
                    output0=outputs[0],
                    output1=outputs[1],
                    roi_h=roi_h,
                    roi_w=roi_w,
                    input_h=bundle.input_h,
                    input_w=bundle.input_w,
                    scale=scale,
                    pad_left=pad_left,
                    pad_top=pad_top,
                    class_to_group=bundle.class_to_group,
                )
                if n_det > 0 or not use_fallback_on_empty:
                    if n_det > 0:
                        _supplement_side_glass(roi_rgb, roi_car, decoded_probs)
                    roi_probs = decoded_probs
        except Exception as exc:
            logger.warning("ONNX inference failed (%s); falling back to OpenCV.", exc)
            roi_probs = None

    if roi_probs is None:
        roi_probs = _predict_opencv_fallback(roi_rgb, roi_car)

    return _finalize_masks(roi_probs, car_arr, (rx0, ry0, rx1, ry1))


__all__ = ["PART_KEYS", "MODEL_INFO", "DEFAULT_MODEL_PATH", "predict"]
