"""Standalone geometry, composition, and intelligent car framing for North Color Studio AI."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2 as cv
import numpy as np

SOLID_RGB_U8 = (0x14, 0x17, 0x1A)  # #14171a
SOLID_RGB_F32 = tuple(c / 255.0 for c in SOLID_RGB_U8)


def safe_scale(width: int, height: int, angle_deg: float) -> float:
    """Largest same-aspect inscribed viewport scale factor after rotating WxH by angle_deg."""
    a = abs(math.radians(angle_deg))
    if a == 0.0:
        return 1.0
    aspect = max(width / height, height / width)
    return 1.0 / (math.cos(a) + math.sin(a) * aspect)


def orient(img: np.ndarray, cfg: Mapping[str, Any] | None) -> np.ndarray:
    """Apply quarter-turn rotation, axis flips, fine clockwise rotation, and safe viewport crop.

    Order:
      1. Quarter turn clockwise (turn in {0, 1, 2, 3})
      2. Flip in resulting axes (flipX horizontal, flipY vertical)
      3. Fine clockwise rotation by angle in [-45, 45] degrees with centered same-aspect
         safe crop of natural dimensions (round(W*k), round(H*k)).

    Supports RGB float32 (HxWx3), uint8 (HxWx3), and mask uint8 (HxW).
    Exact pixel values are preserved when angle == 0.
    """
    if img is None or img.size == 0:
        raise ValueError("img must be a non-empty numpy array")

    cfg = cfg or {}
    turn = int(cfg.get("turn") or 0) % 4
    flip_x = bool(cfg.get("flipX", False))
    flip_y = bool(cfg.get("flipY", False))
    angle = float(cfg.get("angle") or 0.0)
    angle = max(-45.0, min(45.0, angle))

    out = img if img.flags["C_CONTIGUOUS"] else np.ascontiguousarray(img)

    # 1. Quarter turn clockwise
    if turn == 1:
        out = cv.rotate(out, cv.ROTATE_90_CLOCKWISE)
    elif turn == 2:
        out = cv.rotate(out, cv.ROTATE_180)
    elif turn == 3:
        out = cv.rotate(out, cv.ROTATE_90_COUNTERCLOCKWISE)

    # 2. Flip in resulting axes
    if flip_x and flip_y:
        out = cv.flip(out, -1)
    elif flip_x:
        out = cv.flip(out, 1)
    elif flip_y:
        out = cv.flip(out, 0)

    # Exact preservation when no fine rotation is applied
    if abs(angle) < 1e-7:
        return np.ascontiguousarray(out.copy() if out is img else out)

    h, w = out.shape[:2]
    k = safe_scale(w, h, angle)
    out_w = max(1, int(round(w * k)))
    out_h = max(1, int(round(h * k)))

    # OpenCV getRotationMatrix2D rotates counter-clockwise for positive angles;
    # negate angle for clockwise rotation in image coordinates.
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    mat = cv.getRotationMatrix2D((cx, cy), -angle, 1.0)
    mat[0, 2] += (out_w - 1) * 0.5 - cx
    mat[1, 2] += (out_h - 1) * 0.5 - cy

    is_mask = out.ndim == 2 and out.dtype == np.uint8
    interp = cv.INTER_LINEAR if is_mask else cv.INTER_CUBIC
    warped = cv.warpAffine(
        out,
        mat,
        (out_w, out_h),
        flags=interp,
        borderMode=cv.BORDER_REPLICATE,
    )

    if np.issubdtype(out.dtype, np.floating):
        lo = float(np.min(out))
        hi = float(np.max(out))
        if lo >= 0.0 and hi <= 1.0:
            np.clip(warped, 0.0, 1.0, out=warped)
        else:
            np.clip(warped, lo, hi, out=warped)
        warped = warped.astype(out.dtype, copy=False)

    return np.ascontiguousarray(warped)


def _clip_like(arr: np.ndarray, orig_dtype: np.dtype, unit_range: bool) -> np.ndarray:
    if np.issubdtype(orig_dtype, np.floating):
        if unit_range:
            np.clip(arr, 0.0, 1.0, out=arr)
        return np.ascontiguousarray(arr.astype(orig_dtype, copy=False))
    if orig_dtype == np.uint8:
        return np.ascontiguousarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8) if np.issubdtype(arr.dtype, np.floating) else arr)
    return np.ascontiguousarray(arr.astype(orig_dtype, copy=False))


def _resize_quality(img: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == dst_w and h == dst_h:
        return img
    interp = cv.INTER_AREA if (dst_w < w or dst_h < h) else cv.INTER_CUBIC
    return cv.resize(img, (dst_w, dst_h), interpolation=interp)


def _blurred_cover(img: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    src_aspect = w / h
    dst_aspect = out_w / out_h

    if src_aspect > dst_aspect:
        cw = max(1, min(w, int(round(h * dst_aspect))))
        x0 = (w - cw) // 2
        cover = img[:, x0 : x0 + cw]
    elif src_aspect < dst_aspect:
        ch = max(1, min(h, int(round(w / dst_aspect))))
        y0 = (h - ch) // 2
        cover = img[y0 : y0 + ch, :]
    else:
        cover = img

    # Blur on a bounded working size for speed and smooth wide radius without giant buffers.
    work_max = 320.0
    scale = min(1.0, work_max / max(out_w, out_h))
    bw = max(1, int(round(out_w * scale)))
    bh = max(1, int(round(out_h * scale)))

    ch_cur, cw_cur = cover.shape[:2]
    down_interp = cv.INTER_AREA if (bw < cw_cur or bh < ch_cur) else cv.INTER_LINEAR
    small = cv.resize(cover, (bw, bh), interpolation=down_interp)
    sigma = max(1.0, max(bw, bh) * 0.065)
    blurred = cv.GaussianBlur(small, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv.BORDER_REPLICATE)
    if bw == out_w and bh == out_h:
        return blurred
    return cv.resize(blurred, (out_w, out_h), interpolation=cv.INTER_LINEAR)


def compose(
    oriented: np.ndarray,
    rect: Sequence[float] | None,
    ratio: float | None,
    fit: str = "crop",
) -> np.ndarray:
    """Compose final contiguous image for JPG export.

    Args:
      oriented: Oriented image (RGB float32 in [0, 1] or uint8 in [0, 255]).
      rect: Normalized [left, top, width, height] on oriented safe viewport.
      ratio: Target W/H aspect ratio, or 0 / None for free aspect.
      fit: 'crop', 'solid' (#14171a padding), or 'blur' (blurred cover padding).
    """
    if oriented is None or oriented.size == 0:
        raise ValueError("oriented must be a non-empty numpy array")

    mode = str(fit or "crop").strip().lower()
    if mode not in ("crop", "solid", "blur"):
        raise ValueError(f"Unsupported fit mode: {fit!r}")

    orig_dtype = oriented.dtype
    oriented = oriented if oriented.flags["C_CONTIGUOUS"] else np.ascontiguousarray(oriented)
    is_float = bool(np.issubdtype(orig_dtype, np.floating))
    unit_range = bool(is_float and float(np.min(oriented)) >= -1e-4 and float(np.max(oriented)) <= 1.0 + 1e-4)

    h, w = oriented.shape[:2]
    r = 0.0 if ratio is None else float(ratio)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"Invalid aspect ratio: {ratio!r}")

    if mode == "crop":
        if rect is None:
            l, t, rw, rh = 0.0, 0.0, 1.0, 1.0
        else:
            if len(rect) != 4:
                raise ValueError("rect must have 4 elements [left, top, width, height]")
            l, t, rw, rh = (float(v) for v in rect)
            l = min(max(l, 0.0), 1.0)
            t = min(max(t, 0.0), 1.0)
            rw = min(max(rw, 0.0), 1.0 - l)
            rh = min(max(rh, 0.0), 1.0 - t)

        x0 = l * w
        y0 = t * h
        pw = max(1.0, rw * w)
        ph = max(1.0, rh * h)

        if r <= 0.0:
            ix0 = max(0, min(w - 1, int(round(x0))))
            iy0 = max(0, min(h - 1, int(round(y0))))
            ix1 = max(ix0 + 1, min(w, int(round(x0 + pw))))
            iy1 = max(iy0 + 1, min(h, int(round(y0 + ph))))
            return np.ascontiguousarray(oriented[iy0:iy1, ix0:ix1].copy())

        # Fit target ratio inside requested rect without stretching or upscaling.
        cx = x0 + pw * 0.5
        cy = y0 + ph * 0.5
        if pw / ph > r:
            fit_h = ph
            fit_w = ph * r
        else:
            fit_w = pw
            fit_h = pw / r

        if r >= 1.0:
            out_w = max(1, min(w, int(round(fit_w))))
            out_h = max(1, int(round(out_w / r)))
            if out_h > h:
                out_h = h
                out_w = max(1, min(w, int(round(out_h * r))))
        else:
            out_h = max(1, min(h, int(round(fit_h))))
            out_w = max(1, int(round(out_h * r)))
            if out_w > w:
                out_w = w
                out_h = max(1, min(h, int(round(out_w / r))))

        ix0 = max(0, min(w - out_w, int(round(cx - out_w * 0.5))))
        iy0 = max(0, min(h - out_h, int(round(cy - out_h * 0.5))))
        return np.ascontiguousarray(oriented[iy0 : iy0 + out_h, ix0 : ix0 + out_w].copy())

    # Padding modes: 'solid' or 'blur'
    if r <= 0.0:
        return np.ascontiguousarray(oriented.copy())

    longest = max(h, w)
    if r >= 1.0:
        out_w = longest
        out_h = max(1, int(round(longest / r)))
    else:
        out_h = longest
        out_w = max(1, int(round(longest * r)))

    scale = min(out_w / w, out_h / h)
    fg_w = max(1, min(out_w, int(round(w * scale))))
    fg_h = max(1, min(out_h, int(round(h * scale))))
    fg = _resize_quality(oriented, fg_w, fg_h)
    fg = _clip_like(fg, orig_dtype, unit_range)

    if mode == "solid":
        if oriented.ndim == 2:
            fill_val = (sum(SOLID_RGB_F32) / 3.0) if is_float else int(round(sum(SOLID_RGB_U8) / 3.0))
            canvas = np.full((out_h, out_w), fill_val, dtype=orig_dtype)
        else:
            c = oriented.shape[2]
            color = list(SOLID_RGB_F32 if is_float else SOLID_RGB_U8)
            if c > 3:
                color.extend([1.0 if is_float else 255] * (c - 3))
            canvas = np.empty((out_h, out_w, c), dtype=orig_dtype)
            canvas[:] = np.asarray(color[:c], dtype=orig_dtype)
    else:
        canvas = _blurred_cover(oriented, out_w, out_h)
        canvas = _clip_like(canvas, orig_dtype, unit_range)

    ox = (out_w - fg_w) // 2
    oy = (out_h - fg_h) // 2
    canvas[oy : oy + fg_h, ox : ox + fg_w] = fg
    return np.ascontiguousarray(canvas)


def _normalize_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.zeros(shape, dtype=np.float32)
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.shape != shape:
        arr = cv.resize(arr, (shape[1], shape[0]), interpolation=cv.INTER_LINEAR)
    if np.issubdtype(arr.dtype, np.floating):
        m = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    else:
        m = arr.astype(np.float32) * (1.0 / 255.0)
    return m


def _extract_main_region(car_f: np.ndarray) -> np.ndarray:
    """Keep the main vehicle connected component plus nearby/major pieces, dropping tiny distant noise."""
    h, w = car_f.shape
    binary = (car_f > 0.25).astype(np.uint8)
    if not binary.any():
        binary = (car_f > 0.0).astype(np.uint8)
    if not binary.any():
        return np.zeros((h, w), dtype=bool)

    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 2:
        return binary.astype(bool)

    areas = stats[1:, cv.CC_STAT_AREA]
    main_idx = int(np.argmax(areas)) + 1
    max_area = int(stats[main_idx, cv.CC_STAT_AREA])

    mx0 = int(stats[main_idx, cv.CC_STAT_LEFT])
    my0 = int(stats[main_idx, cv.CC_STAT_TOP])
    mx1 = mx0 + int(stats[main_idx, cv.CC_STAT_WIDTH])
    my1 = my0 + int(stats[main_idx, cv.CC_STAT_HEIGHT])
    pad = max(4, int(round(0.05 * max(h, w))))

    keep = labels == main_idx
    for idx in range(1, num_labels):
        if idx == main_idx:
            continue
        area = int(stats[idx, cv.CC_STAT_AREA])
        x0 = int(stats[idx, cv.CC_STAT_LEFT])
        y0 = int(stats[idx, cv.CC_STAT_TOP])
        x1 = x0 + int(stats[idx, cv.CC_STAT_WIDTH])
        y1 = y0 + int(stats[idx, cv.CC_STAT_HEIGHT])
        near = (x0 <= mx1 + pad) and (x1 >= mx0 - pad) and (y0 <= my1 + pad) and (y1 >= my0 - pad)
        if near or area >= 0.35 * max_area:
            keep |= labels == idx
    return keep


def _centered_rect(w: int, h: int, ratio: float) -> list[float]:
    img_aspect = w / h
    if abs(ratio - img_aspect) <= 1e-6 * max(ratio, img_aspect):
        return [0.0, 0.0, 1.0, 1.0]
    if ratio < img_aspect:
        rw = min(1.0, (ratio * h) / w)
        return [(1.0 - rw) * 0.5, 0.0, rw, 1.0]
    rh = min(1.0, w / (ratio * h))
    return [0.0, (1.0 - rh) * 0.5, 1.0, rh]


def suggest(
    car: np.ndarray | None,
    wheel: np.ndarray | None,
    light: np.ndarray | None,
    ratio: float | None,
) -> dict[str, Any]:
    """Suggest the largest optimal crop rect of aspect `ratio` for an oriented vehicle.

    Args:
      car, wheel, light: Oriented uint8 HxW masks (0..255).
      ratio: Target W/H aspect ratio, or 0 / None for whole image.

    Returns:
      JSON-serializable dict: {'rect': [l, t, w, h], 'risk': bool, 'coverage': float}.
    """
    ref = next((m for m in (car, wheel, light) if m is not None and np.asarray(m).size > 0), None)
    if ref is None:
        return {"rect": [0.0, 0.0, 1.0, 1.0], "risk": False, "coverage": 0.0}

    h, w = np.asarray(ref).shape[:2]
    r = 0.0 if ratio is None else float(ratio)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"Invalid aspect ratio: {ratio!r}")

    car_f = _normalize_mask(car, (h, w))
    wheel_f = _normalize_mask(wheel, (h, w))
    light_f = _normalize_mask(light, (h, w))

    main_bool = _extract_main_region(car_f)
    has_car = bool(main_bool.any())

    if r <= 0.0:
        return {
            "rect": [0.0, 0.0, 1.0, 1.0],
            "risk": False,
            "coverage": 1.0 if has_car else 0.0,
        }

    if not has_car:
        return {
            "rect": [float(v) for v in _centered_rect(w, h, r)],
            "risk": False,
            "coverage": 0.0,
        }

    img_aspect = w / h
    if abs(r - img_aspect) <= 1e-6 * max(r, img_aspect):
        return {"rect": [0.0, 0.0, 1.0, 1.0], "risk": False, "coverage": 1.0}

    # Restrict car/wheel/light to main vehicle neighborhood to ignore distant background noise.
    car_main = np.where(main_bool, car_f, 0.0).astype(np.float32)
    dilate_r = max(2, int(round(0.025 * max(h, w))))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
    near_main = cv.dilate(main_bool.astype(np.uint8), kernel) > 0
    wheel_main = np.where(near_main, wheel_f, 0.0).astype(np.float32)
    light_main = np.where(near_main, light_f, 0.0).astype(np.float32)

    horizontal = r < img_aspect
    if horizontal:
        n = w
        crop_float = min(float(w), r * h)
        win = max(1, min(w, int(round(crop_float))))
        p_car = car_main.sum(axis=0, dtype=np.float64)
        p_wheel = wheel_main.sum(axis=0, dtype=np.float64)
        p_light = light_main.sum(axis=0, dtype=np.float64)
    else:
        n = h
        crop_float = min(float(h), w / r)
        win = max(1, min(h, int(round(crop_float))))
        p_car = car_main.sum(axis=1, dtype=np.float64)
        p_wheel = wheel_main.sum(axis=1, dtype=np.float64)
        p_light = light_main.sum(axis=1, dtype=np.float64)

    total_car = float(p_car.sum())
    total_wheel = float(p_wheel.sum())
    total_light = float(p_light.sum())

    if total_car <= 0.0:
        return {
            "rect": [float(v) for v in _centered_rect(w, h, r)],
            "risk": False,
            "coverage": 0.0,
        }

    # Combined active span along the free axis (car + associated wheels + lights),
    # ignoring negligible soft-blur halo tails when strong mask pixels exist.
    def _active_1d(mask_2d: np.ndarray, axis: int) -> np.ndarray:
        peak = float(mask_2d.max()) if mask_2d.size else 0.0
        if peak <= 0.0:
            return np.zeros(n, dtype=bool)
        thresh = 0.25 if peak > 0.25 else 0.0
        return (mask_2d > thresh).any(axis=axis)

    reduce_axis = 0 if horizontal else 1
    active = (
        _active_1d(car_main, reduce_axis)
        | _active_1d(wheel_main, reduce_axis)
        | _active_1d(light_main, reduce_axis)
    )
    nz = np.flatnonzero(active)
    if nz.size == 0:
        nz = np.flatnonzero((p_car > 0.0) | (p_wheel > 0.0) | (p_light > 0.0))
    u_min = int(nz[0])
    u_max = int(nz[-1])
    span = u_max - u_min + 1
    max_s = n - win

    if span <= win:
        # Whole subject fits inside the crop; keep 100% inside with balanced margins.
        s_lo = max(0, u_max + 1 - win)
        s_hi = min(max_s, u_min)
        center_s = (u_min + u_max + 1 - win) * 0.5
        spare = s_hi - s_lo

        if spare > 0:
            if horizontal and total_light > 0.0:
                # Subtle lead-room bias toward front lights/nose while preserving generous rear margin.
                u_idx = np.arange(n, dtype=np.float64)
                car_cx = float((u_idx * p_car).sum() / total_car)
                light_cx = float((u_idx * p_light).sum() / total_light)
                # Shift window slightly toward light_cx (giving space in front of the nose).
                direction = max(-1.0, min(1.0, (light_cx - car_cx) / max(1.0, span * 0.25)))
                target_s = center_s + direction * min(spare * 0.12, win * 0.03)
            elif not horizontal:
                # Subtle headroom bias above roof while keeping ground margin under wheels.
                target_s = center_s - min(spare * 0.08, win * 0.02)
            else:
                target_s = center_s
            best_s = int(round(max(float(s_lo), min(float(s_hi), target_s))))
        else:
            best_s = s_lo
    else:
        # Subject cannot fit completely: find window maximizing kept car, lights/nose, and wheels
        # while avoiding slicing directly through wheels or lights.
        norm_car = p_car / total_car
        norm_wheel = (p_wheel / total_wheel) if total_wheel > 0.0 else np.zeros(n, dtype=np.float64)
        norm_light = (p_light / total_light) if total_light > 0.0 else np.zeros(n, dtype=np.float64)

        def window_sums(profile: np.ndarray) -> np.ndarray:
            cs = np.empty(n + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(profile, out=cs[1:])
            return cs[win : n + 1] - cs[0 : n - win + 1]

        cov_car_arr = window_sums(norm_car)
        cov_wheel_arr = window_sums(norm_wheel)
        cov_light_arr = window_sums(norm_light)

        # Penalize crop borders slicing right through dense wheel/light regions.
        s_starts = np.arange(max_s + 1)
        s_ends = s_starts + win - 1
        cut_wheel = np.where(s_starts > 0, norm_wheel[s_starts], 0.0) + np.where(
            s_ends < n - 1, norm_wheel[s_ends], 0.0
        )
        cut_light = np.where(s_starts > 0, norm_light[s_starts], 0.0) + np.where(
            s_ends < n - 1, norm_light[s_ends], 0.0
        )

        # Gentle center preference breaks flat ties cleanly toward subject center.
        u_idx = np.arange(n, dtype=np.float64)
        subj_w = norm_car + 0.55 * norm_light + 0.45 * norm_wheel
        subj_cx = float((u_idx * subj_w).sum() / max(1e-12, float(subj_w.sum())))
        win_centers = s_starts + (win - 1) * 0.5
        center_bonus = -0.02 * np.abs(win_centers - subj_cx) / max(1.0, float(n))

        score = (
            1.0 * cov_car_arr
            + 0.55 * cov_light_arr
            + 0.45 * cov_wheel_arr
            - 0.35 * (cut_wheel + cut_light) * max(1.0, float(win) * 0.05)
            + center_bonus
        )
        best_s = int(np.argmax(score))

    # Evaluate exact coverage and clipping risk on the chosen crop slice.
    kept_car = float(p_car[best_s : best_s + win].sum())
    cov_car = max(0.0, min(1.0, kept_car / total_car))
    car_clip = 1.0 - cov_car

    if total_wheel > 0.0:
        wheel_clip = max(0.0, min(1.0, 1.0 - float(p_wheel[best_s : best_s + win].sum()) / total_wheel))
    else:
        wheel_clip = 0.0

    if total_light > 0.0:
        light_clip = max(0.0, min(1.0, 1.0 - float(p_light[best_s : best_s + win].sum()) / total_light))
    else:
        light_clip = 0.0

    risk = bool((car_clip > 0.03) or (wheel_clip > 0.05) or (light_clip > 0.05))

    if horizontal:
        rw = min(1.0, crop_float / w)
        l = max(0.0, min(1.0 - rw, best_s / w))
        rect = [float(l), 0.0, float(rw), 1.0]
    else:
        rh = min(1.0, crop_float / h)
        t = max(0.0, min(1.0 - rh, best_s / h))
        rect = [0.0, float(t), 1.0, float(rh)]

    return {
        "rect": rect,
        "risk": risk,
        "coverage": float(round(cov_car, 6)),
    }
