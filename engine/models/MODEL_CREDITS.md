# Automotive Parts Segmentation Model Credits & License

- **Local file:** `models/car_parts_model.onnx` (~89.7 MB)
- **SHA-256:** `0aa64f4d1ef79829c41425cb7f9132cd649ac0d5fefca094365e522deed9565e`
- **Source repository:** [beaunix/colcar-vision](https://huggingface.co/beaunix/colcar-vision) (Hugging Face Hub)
- **Direct weight URL:** `https://huggingface.co/beaunix/colcar-vision/resolve/main/car_parts_model.onnx`
- **Upstream project:** [BeauBryanDev/colcar](https://github.com/BeauBryanDev/colcar)
- **Architecture:** Ultralytics YOLO11m-seg (instance segmentation, `imgsz=640`, ONNX opset 18, 23 classes)
- **Model License:** **AGPL-3.0** (inherited from Ultralytics YOLO11; see `https://ultralytics.com/license`)
- **Training Dataset:** Ultralytics `carparts-seg` (`https://docs.ultralytics.com/datasets/segment/carparts-seg`), originally `car-seg` by **Gianmarco Russo** on Roboflow Universe (`https://universe.roboflow.com/gianmarco-russo-vt9xr/car-seg-un1pm`), licensed under **CC BY 4.0**.

## Verified ONNX Class Labels (23 classes)

Read directly from ONNX `custom_metadata_map["names"]`:

| ID | Label | Mapped Part |
|---:|---|---|
| 0 | `back_bumper` | `paint` (body panel) |
| 1 | `back_door` | `paint` (body panel) |
| 2 | `back_glass` | `glass` |
| 3 | `back_left_door` | `paint` (body panel) |
| 4 | `back_left_light` | `light` |
| 5 | `back_light` | `light` |
| 6 | `back_right_door` | `paint` (body panel) |
| 7 | `back_right_light` | `light` |
| 8 | `front_bumper` | `paint` (body panel) |
| 9 | `front_door` | `paint` (body panel) |
| 10 | `front_glass` | `glass` |
| 11 | `front_left_door` | `paint` (body panel) |
| 12 | `front_left_light` | `light` |
| 13 | `front_light` | `light` |
| 14 | `front_right_door` | `paint` (body panel) |
| 15 | `front_right_light` | `light` |
| 16 | `hood` | `paint` (body panel) |
| 17 | `left_mirror` | `paint` (body panel) |
| 18 | `object` | ignored (generic car/object class) |
| 19 | `right_mirror` | `paint` (body panel) |
| 20 | `tailgate` | `paint` (body panel) |
| 21 | `trunk` | `paint` (body panel) |
| 22 | `wheel` | `wheel` |
