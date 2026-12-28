"""Synthetic unit tests for framing.py (orient, compose, suggest)."""

from __future__ import annotations

import json
import math
import unittest

import cv2 as cv
import numpy as np

from framing import SOLID_RGB_F32, SOLID_RGB_U8, compose, orient, safe_scale, suggest


def _make_synthetic_car(
    h: int,
    w: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    front: str = "right",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic RGB float32 car scene + uint8 (car, wheel, light) masks."""
    rgb = np.full((h, w, 3), 0.15, dtype=np.float32)
    car = np.zeros((h, w), dtype=np.uint8)
    wheel = np.zeros((h, w), dtype=np.uint8)
    light = np.zeros((h, w), dtype=np.uint8)

    bw = x1 - x0
    bh = y1 - y0
    # Lower body + cabin
    cv.rectangle(car, (x0, y0 + bh // 3), (x1, y1 - bh // 6), 255, -1)
    cv.rectangle(car, (x0 + bw // 5, y0), (x1 - bw // 5, y0 + bh // 2), 255, -1)

    # Wheels near bottom left and right
    wr = max(2, min(bw // 9, bh // 4))
    wy = y1 - wr
    wx_l = x0 + max(wr + 1, bw // 5)
    wx_r = x1 - max(wr + 1, bw // 5)
    cv.circle(wheel, (wx_l, wy), wr, 255, -1)
    cv.circle(wheel, (wx_r, wy), wr, 255, -1)
    car = np.maximum(car, wheel)

    # Front headlights on the designated side
    lh = max(2, bh // 6)
    lw = max(2, bw // 10)
    ly0 = y0 + bh // 2 - lh // 2
    if front == "right":
        cv.rectangle(light, (x1 - lw, ly0), (x1, ly0 + lh), 255, -1)
    else:
        cv.rectangle(light, (x0, ly0), (x0 + lw, ly0 + lh), 255, -1)
    car = np.maximum(car, light)

    rgb[car > 0] = np.array([0.75, 0.25, 0.20], dtype=np.float32)
    rgb[wheel > 0] = np.array([0.08, 0.08, 0.10], dtype=np.float32)
    rgb[light > 0] = np.array([0.98, 0.95, 0.85], dtype=np.float32)
    return rgb, car, wheel, light


class TestOrient(unittest.TestCase):
    def test_exact_preservation_quarter_and_mirror(self) -> None:
        rng = np.random.default_rng(42)
        rgb = rng.random((40, 60, 3), dtype=np.float32)
        mask = rng.integers(0, 256, size=(40, 60), dtype=np.uint8)

        for turn in range(4):
            for fx in (False, True):
                for fy in (False, True):
                    cfg = {"turn": turn, "flipX": fx, "flipY": fy, "angle": 0.0}
                    out_rgb = orient(rgb, cfg)
                    out_m = orient(mask, cfg)

                    self.assertTrue(out_rgb.flags["C_CONTIGUOUS"])
                    self.assertTrue(out_m.flags["C_CONTIGUOUS"])
                    self.assertEqual(out_rgb.dtype, np.float32)
                    self.assertEqual(out_m.dtype, np.uint8)

                    exp_rgb = np.rot90(rgb, k=-turn)
                    exp_m = np.rot90(mask, k=-turn)
                    if fx:
                        exp_rgb = exp_rgb[:, ::-1]
                        exp_m = exp_m[:, ::-1]
                    if fy:
                        exp_rgb = exp_rgb[::-1, :]
                        exp_m = exp_m[::-1, :]

                    np.testing.assert_array_equal(out_rgb, exp_rgb)
                    np.testing.assert_array_equal(out_m, exp_m)

    def test_order_turn_then_flip_in_resulting_axes(self) -> None:
        # Mark a unique corner (top-left) on a non-square image.
        img = np.zeros((20, 40, 3), dtype=np.float32)
        img[0, 0] = [1.0, 0.5, 0.25]

        # turn=1 (90 CW): shape -> (40, 20), (0,0) -> (0, 19) (top-right)
        # flipX in resulting axes: (0, 19) -> (0, 0) (top-left)
        out = orient(img, {"turn": 1, "flipX": True, "flipY": False, "angle": 0})
        self.assertEqual(out.shape, (40, 20, 3))
        np.testing.assert_array_equal(out[0, 0], [1.0, 0.5, 0.25])

        # turn=1 + flipY in resulting axes: (0, 19) -> (39, 19) (bottom-right)
        out2 = orient(img, {"turn": 1, "flipX": False, "flipY": True, "angle": 0})
        self.assertEqual(out2.shape, (40, 20, 3))
        np.testing.assert_array_equal(out2[39, 19], [1.0, 0.5, 0.25])

    def test_clockwise_direction_fine_rotation(self) -> None:
        h, w = 121, 121
        mask = np.zeros((h, w), dtype=np.uint8)
        # Dot directly above center
        cv.circle(mask, (w // 2, h // 2 - 22), 5, 255, -1)

        rot_cw = orient(mask, {"turn": 0, "flipX": False, "flipY": False, "angle": 20.0})
        ys, xs = np.nonzero(rot_cw > 127)
        self.assertGreater(float(xs.mean()), rot_cw.shape[1] * 0.5 + 3.0)

        rot_ccw = orient(mask, {"turn": 0, "flipX": False, "flipY": False, "angle": -20.0})
        ys2, xs2 = np.nonzero(rot_ccw > 127)
        self.assertLess(float(xs2.mean()), rot_ccw.shape[1] * 0.5 - 3.0)

    def test_extreme_aspects_dims_and_no_blank_corners(self) -> None:
        cases = [
            (100, 1000, 0, 15.0),
            (1000, 100, 0, -25.0),
            (80, 1200, 1, 45.0),
            (1200, 80, 3, -45.0),
            (120, 180, 0, 1.0),
            (200, 200, 2, 33.3),
        ]
        for h0, w0, turn, angle in cases:
            rgb = np.full((h0, w0, 3), 0.75, dtype=np.float32)
            mask = np.full((h0, w0), 220, dtype=np.uint8)
            cfg = {"turn": turn, "flipX": False, "flipY": False, "angle": angle}

            out_rgb = orient(rgb, cfg)
            out_m = orient(mask, cfg)

            w, h = (h0, w0) if (turn % 2 == 1) else (w0, h0)
            k = safe_scale(w, h, angle)
            exp_w = max(1, int(round(w * k)))
            exp_h = max(1, int(round(h * k)))

            self.assertEqual(out_rgb.shape, (exp_h, exp_w, 3), f"failed for {cases}")
            self.assertEqual(out_m.shape, (exp_h, exp_w))
            self.assertTrue(out_rgb.flags["C_CONTIGUOUS"])
            self.assertTrue(out_m.flags["C_CONTIGUOUS"])

            # No dark/blank corner bleed
            self.assertGreaterEqual(float(out_rgb.min()), 0.74)
            self.assertLessEqual(float(out_rgb.max()), 0.76)
            self.assertGreaterEqual(int(out_m.min()), 219)

    def test_rgb_and_mask_subpixel_alignment(self) -> None:
        h, w = 240, 360
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        mask = np.zeros((h, w), dtype=np.uint8)
        # Asymmetric cross/car block inside safe zone
        cv.rectangle(rgb, (125, 85), (245, 155), (0.9, 0.4, 0.2), -1)
        cv.rectangle(mask, (125, 85), (245, 155), 255, -1)
        cv.circle(rgb, (235, 100), 10, (1.0, 1.0, 1.0), -1)
        cv.circle(mask, (235, 100), 10, 255, -1)

        for cfg in (
            {"turn": 0, "flipX": False, "flipY": False, "angle": 17.5},
            {"turn": 1, "flipX": True, "flipY": False, "angle": -22.0},
            {"turn": 2, "flipX": False, "flipY": True, "angle": 35.0},
            {"turn": 3, "flipX": True, "flipY": True, "angle": -11.25},
        ):
            o_rgb = orient(rgb, cfg)
            o_mask = orient(mask, cfg)
            self.assertEqual(o_rgb.shape[:2], o_mask.shape)
            self.assertGreaterEqual(float(o_rgb.min()), 0.0)
            self.assertLessEqual(float(o_rgb.max()), 1.0)

            rgb_bin = o_rgb[:, :, 0] > 0.45
            mask_bin = o_mask > 127
            inter = int(np.logical_and(rgb_bin, mask_bin).sum())
            union = int(np.logical_or(rgb_bin, mask_bin).sum())
            self.assertGreater(union, 100)
            iou = inter / union
            self.assertGreater(iou, 0.97, f"IoU too low ({iou:.4f}) for {cfg}")

            ry, rx = np.nonzero(rgb_bin)
            my, mx = np.nonzero(mask_bin)
            self.assertLess(abs(float(rx.mean()) - float(mx.mean())), 0.5)
            self.assertLess(abs(float(ry.mean()) - float(my.mean())), 0.5)

    def test_extreme_aspect_mask_alignment_and_noncontiguous_input(self) -> None:
        h, w = 80, 800
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv.rectangle(rgb, (340, 20), (460, 60), (0.8, 0.9, 0.3), -1)
        cv.rectangle(mask, (340, 20), (460, 60), 255, -1)

        # Pass non-contiguous reversed views
        cfg = {"turn": 1, "flipX": True, "flipY": False, "angle": 12.0}
        o_rgb = orient(rgb[:, ::-1], cfg)
        o_mask = orient(mask[:, ::-1], cfg)
        self.assertEqual(o_rgb.shape[:2], o_mask.shape)
        self.assertTrue(o_rgb.flags["C_CONTIGUOUS"])
        self.assertTrue(o_mask.flags["C_CONTIGUOUS"])

        rgb_bin = o_rgb[:, :, 1] > 0.45
        mask_bin = o_mask > 127
        inter = int(np.logical_and(rgb_bin, mask_bin).sum())
        union = int(np.logical_or(rgb_bin, mask_bin).sum())
        self.assertGreater(union, 50)
        self.assertGreater(inter / union, 0.95)


class TestCompose(unittest.TestCase):
    def test_crop_mode_fixed_and_free(self) -> None:
        img_f = np.linspace(0, 1, 300 * 400 * 3, dtype=np.float32).reshape(300, 400, 3)
        img_u = np.clip(np.rint(img_f * 255), 0, 255).astype(np.uint8)

        # Free crop
        c_free = compose(img_f, [0.1, 0.2, 0.5, 0.4], 0, "crop")
        self.assertEqual(c_free.shape, (120, 200, 3))
        self.assertEqual(c_free.dtype, np.float32)
        self.assertTrue(c_free.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(c_free, img_f[60:180, 40:240])

        # Fixed ratio 16:9 crop on 400x300
        c169 = compose(img_u, [0.0, 0.125, 1.0, 0.75], 16 / 9, "crop")
        self.assertEqual(c169.shape, (225, 400, 3))
        self.assertEqual(c169.dtype, np.uint8)
        self.assertTrue(c169.flags["C_CONTIGUOUS"])
        self.assertAlmostEqual(c169.shape[1] / c169.shape[0], 16 / 9, places=3)

        # Portrait ratio 9:16 crop on 400x300
        c916 = compose(img_f, [0.25, 0.0, 0.5, 1.0], 9 / 16, "crop")
        self.assertEqual(c916.shape, (300, round(300 * 9 / 16), 3))
        self.assertLessEqual(c916.shape[0], 300)
        self.assertLessEqual(c916.shape[1], 400)

    def test_solid_mode_dims_color_and_no_distortion(self) -> None:
        h, w = 240, 360
        img_u = np.full((h, w, 3), [210, 120, 40], dtype=np.uint8)
        img_f = img_u.astype(np.float32) / 255.0

        # Square 1:1 -> longest dim = max(240, 360) = 360 -> 360x360
        out_u = compose(img_u, [0, 0, 1, 1], 1.0, "solid")
        self.assertEqual(out_u.shape, (360, 360, 3))
        self.assertEqual(out_u.dtype, np.uint8)
        self.assertTrue(out_u.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out_u[0, 0], SOLID_RGB_U8)
        np.testing.assert_array_equal(out_u[180, 180], [210, 120, 40])

        # Vertical 9:16 -> longest dim = 360 -> 360x202
        out_f = compose(img_f, [0, 0, 1, 1], 9 / 16, "solid")
        self.assertEqual(out_f.shape, (360, round(360 * 9 / 16), 3))
        self.assertEqual(out_f.dtype, np.float32)
        self.assertTrue(out_f.flags["C_CONTIGUOUS"])
        np.testing.assert_allclose(out_f[0, 0], SOLID_RGB_F32, atol=1e-6)
        np.testing.assert_allclose(out_f[180, out_f.shape[1] // 2], [210 / 255, 120 / 255, 40 / 255], atol=1e-4)

        # Free ratio 0 returns same dims
        out_free = compose(img_f, [0, 0, 1, 1], 0, "solid")
        self.assertEqual(out_free.shape, (h, w, 3))

    def test_blur_mode_cover_background_and_bounds(self) -> None:
        h, w = 240, 360
        yy, xx = np.mgrid[0:h, 0:w]
        img_f = np.stack(
            [
                ((xx // 16 + yy // 16) % 2).astype(np.float32) * 0.7 + 0.2,
                np.full((h, w), 0.55, dtype=np.float32),
                np.full((h, w), 0.85, dtype=np.float32),
            ],
            axis=-1,
        )

        out = compose(img_f, None, 4 / 5, "blur")
        self.assertEqual(out.shape, (360, round(360 * 4 / 5), 3))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

        # Top padded border should be blurred cover (blue channel ~0.85, not #14171a dark)
        border_strip = out[:30, :, :]
        self.assertGreater(float(border_strip[:, :, 2].mean()), 0.75)
        # Checkerboard high-frequency std in red channel should be heavily smoothed in border
        self.assertLess(float(border_strip[:, :, 0].std()), 0.12)

        # uint8 support as well
        img_u = np.clip(np.rint(img_f * 255), 0, 255).astype(np.uint8)
        out_u = compose(img_u, None, 16 / 9, "blur")
        self.assertEqual(out_u.shape, (round(360 / (16 / 9)), 360, 3))
        self.assertEqual(out_u.dtype, np.uint8)
        self.assertTrue(out_u.flags["C_CONTIGUOUS"])


class TestSuggest(unittest.TestCase):
    def test_zero_ratio_and_empty_fallback(self) -> None:
        h, w = 200, 300
        empty = np.zeros((h, w), dtype=np.uint8)

        res0 = suggest(empty, empty, empty, 0)
        self.assertEqual(res0["rect"], [0.0, 0.0, 1.0, 1.0])
        self.assertIs(res0["risk"], False)
        self.assertEqual(res0["coverage"], 0.0)
        json.dumps(res0)

        res_empty = suggest(empty, empty, empty, 1.0)
        l, t, rw, rh = res_empty["rect"]
        self.assertAlmostEqual(rw, 200 / 300, places=5)
        self.assertAlmostEqual(rh, 1.0, places=5)
        self.assertAlmostEqual(l, (1.0 - rw) / 2.0, places=5)
        self.assertAlmostEqual(t, 0.0, places=5)
        self.assertIs(res_empty["risk"], False)
        self.assertEqual(res_empty["coverage"], 0.0)
        json.dumps(res_empty)

    def test_zero_ratio_with_car_returns_whole_image(self) -> None:
        _, car, wheel, light = _make_synthetic_car(200, 300, 60, 70, 220, 160)
        res = suggest(car, wheel, light, 0)
        self.assertEqual(res["rect"], [0.0, 0.0, 1.0, 1.0])
        self.assertIs(res["risk"], False)
        self.assertEqual(res["coverage"], 1.0)
        json.dumps(res)

    def test_off_center_car_fits_completely_and_ignores_noise(self) -> None:
        h, w = 200, 400
        # Car parked near the right edge, fits inside 1:1 (200x200) crop
        _, car, wheel, light = _make_synthetic_car(h, w, 240, 60, 385, 165, front="left")
        # Add small noise blob in far top-left corner
        cv.rectangle(car, (4, 4), (12, 12), 255, -1)

        res = suggest(car, wheel, light, 1.0)
        self.assertIs(res["risk"], False)
        self.assertAlmostEqual(res["coverage"], 1.0, places=5)
        l, t, rw, rh = res["rect"]
        self.assertAlmostEqual(rw, 0.5, places=5)
        self.assertAlmostEqual(rh, 1.0, places=5)
        # Must cover [240..385] in pixel space
        x0, x1 = l * w, (l + rw) * w
        self.assertLessEqual(x0, 240.5)
        self.assertGreaterEqual(x1, 384.5)
        json.dumps(res)

    def test_wide_car_cannot_fit_prioritizes_front_lights_and_wheels(self) -> None:
        h, w = 200, 400
        # Car spans x=[30..370] (340px wide), 9:16 crop width = round(200 * 9/16) = 112px
        # Front headlights on the RIGHT
        _, car, wheel, light = _make_synthetic_car(h, w, 30, 50, 370, 170, front="right")
        res = suggest(car, wheel, light, 9 / 16)

        self.assertIs(res["risk"], True)
        self.assertGreater(res["coverage"], 0.25)
        self.assertLess(res["coverage"], 0.95)
        l, t, rw, rh = res["rect"]
        x0 = int(round(l * w))
        x1 = int(round((l + rw) * w))
        # Crop should capture the front headlights on the right side
        light_kept = float(light[:, x0:x1].sum()) / float(light.sum())
        self.assertGreater(light_kept, 0.95)
        # And capture the front wheel rather than empty middle
        wheel_kept = float(wheel[:, x0:x1].sum()) / float(wheel.sum())
        self.assertGreater(wheel_kept, 0.45)

        # Flip front to LEFT -> crop should shift to left nose
        _, car_l, wheel_l, light_l = _make_synthetic_car(h, w, 30, 50, 370, 170, front="left")
        res_l = suggest(car_l, wheel_l, light_l, 9 / 16)
        self.assertIs(res_l["risk"], True)
        self.assertLess(res_l["rect"][0], 0.2)
        lx0 = int(round(res_l["rect"][0] * w))
        lx1 = int(round((res_l["rect"][0] + res_l["rect"][2]) * w))
        self.assertGreater(float(light_l[:, lx0:lx1].sum()) / float(light_l.sum()), 0.95)

    def test_vertical_slide_ultrawide_crop_keeps_wheels_and_body(self) -> None:
        h, w = 400, 300
        # Car near bottom of portrait frame; 16:9 crop height = round(300 / (16/9)) = 169
        _, car, wheel, light = _make_synthetic_car(h, w, 30, 220, 270, 370, front="right")
        res = suggest(car, wheel, light, 16 / 9)
        self.assertIs(res["risk"], False)
        self.assertAlmostEqual(res["coverage"], 1.0, places=5)
        l, t, rw, rh = res["rect"]
        self.assertEqual(l, 0.0)
        self.assertEqual(rw, 1.0)
        self.assertLessEqual(t * h, 220.5)
        self.assertGreaterEqual((t + rh) * h, 369.5)

    def test_end_to_end_orient_suggest_compose(self) -> None:
        rgb, car, wheel, light = _make_synthetic_car(300, 450, 140, 90, 340, 220, front="right")
        cfg = {"turn": 1, "flipX": False, "flipY": True, "angle": 8.5}

        o_rgb = orient(rgb, cfg)
        o_car = orient(car, cfg)
        o_wheel = orient(wheel, cfg)
        o_light = orient(light, cfg)

        self.assertEqual(o_rgb.shape[:2], o_car.shape)
        res = suggest(o_car, o_wheel, o_light, 1.0)
        self.assertIsInstance(json.dumps(res), str)

        for fit in ("crop", "solid", "blur"):
            out = compose(o_rgb, res["rect"], 1.0, fit)
            self.assertTrue(out.flags["C_CONTIGUOUS"])
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.shape[0], out.shape[1])
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)
            self.assertLessEqual(max(out.shape[:2]), max(o_rgb.shape[:2]))

    def test_soft_blurred_masks_and_light_clip_risk(self) -> None:
        h, w = 200, 400
        _, car, wheel, light = _make_synthetic_car(h, w, 120, 60, 280, 160, front="right")
        # Soft Gaussian blur similar to grade.py masks_for()
        car_s = cv.GaussianBlur(car, (0, 0), 2.0)
        wheel_s = cv.GaussianBlur(wheel, (0, 0), 2.0)
        light_s = cv.GaussianBlur(light, (0, 0), 2.0)

        res_fit = suggest(car_s, wheel_s, light_s, 1.0)
        self.assertIs(res_fit["risk"], False)
        self.assertGreater(res_fit["coverage"], 0.99)

        # Very wide car where lights on both ends cannot both fit -> must flag risk
        car2 = np.zeros((h, w), dtype=np.uint8)
        wheel2 = np.zeros((h, w), dtype=np.uint8)
        light2 = np.zeros((h, w), dtype=np.uint8)
        cv.rectangle(car2, (20, 60), (380, 160), 255, -1)
        cv.rectangle(light2, (20, 80), (45, 110), 255, -1)
        cv.rectangle(light2, (355, 80), (380, 110), 255, -1)
        res_clip = suggest(car2, wheel2, light2, 1.0)
        self.assertIs(res_clip["risk"], True)
        self.assertLess(res_clip["coverage"], 0.7)


if __name__ == "__main__":
    unittest.main()
