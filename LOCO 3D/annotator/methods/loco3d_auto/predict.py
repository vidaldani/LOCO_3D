"""
LOCO3D Auto prediction script — uses GT masks + YOLO timing + depth + pose pipeline.

Usage (called by the eval window):
    python predict.py --input /tmp/eval_input.json --output /tmp/eval_output.json

Input JSON schema:
    {
      "frames": [
        {
          "frame_id": "010001",
          "pcd_path": "/abs/path/010001.pcd",
          "image_path": "/abs/path/010001.png",
          "dataset_root": "/abs/path/LOCO_3D/Kinect_V2"
        }
      ]
    }

Evaluation methodology:
    - YOLO runs on every frame for speed timing only; its detections are discarded.
    - Pose estimation uses GT segmentation masks from annotations/{frame_id}.json.
      This isolates pose quality from segmentation quality: each GT object gets one
      prediction, enabling a 1-to-1 comparison.

Output JSON schema:
    {
      "_timing": {"yolo_s": 1.2, "hdf_s": 0.4, "pose_s": 0.3},
      "_elapsed": 2.1,
      "predictions": {
        "010001": [
          {
            "category_id": 3,
            "annotation_id": 1,
            "score": 1.0,
            "bbox_3d": {
              "center": {"x": 1.2, "y": 0.0, "z": 2.5},
              "dimensions": {"length": 1.2, "width": 0.8, "height": 0.144},
              "yaw": 0.78
            }
          }
        ]
      }
    }
"""

import sys, os, json, math, time, argparse
import numpy as np

# Allow importing from the annotator package
_HERE = os.path.dirname(os.path.abspath(__file__))
_ANNOTATOR_DIR = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _ANNOTATOR_DIR)

from pose_estimation_pipeline import (
    apply_hist_depth_filter,
    estimate_3d_pose,
    find_depth_file,
    load_depth_file,
    find_camera_params_file,
    load_intrinsics,
    align_depth_to_color,
    make_label_object,
)

try:
    from ultralytics import YOLO
    import cv2
    _HAS_YOLO = True
except ImportError:
    _HAS_YOLO = False

# COCO category IDs used in this project (must match categories.json)
_CAT_ID_TO_NAME: dict[int, str] = {
    1: "stillage",
    2: "pallet_truck",
    3: "pallet",
    4: "forklift",
    5: "small_load_carrier",
}

# Known class dimensions (L, W, H) in metres — mirrors auto_bbox_dialog._CLASS_DIMS
_CLASS_DIMS: dict[str, tuple[float, float, float]] = {
    "pallet":             (1.200, 0.800, 0.144),
    "small_load_carrier": (0.400, 0.300, 0.147),
    "stillage":           (1.200, 0.800, 0.970),
    "forklift":           (2.800, 1.300, 2.150),
}

# Classes whose footprint is bounded but not fixed — mirrors auto_bbox_dialog._CLASS_DIMS_RANGE
_CLASS_DIMS_RANGE: dict[str, tuple] = {
    "small_load_carrier": ((0.400, 0.600), (0.300, 0.400), (0.147, 0.280)),
    "pallet_truck":       ((1.375, 2.200), (0.550, 1.000), (1.000, 1.200)),
}

_MODEL_PATH = os.path.join(_ANNOTATOR_DIR, "models", "best.pt")


def _run_frame(frame_info: dict, model,
               confidence: float = 0.5,
               hdf_resolution: float = 1 / 1000.0,
               max_height_percent: float = 5.0,
               timing: dict = None) -> list[dict]:
    """Run the pipeline on one frame and return a list of predictions.

    YOLO runs for speed timing only; pose estimation uses GT masks.
    If *timing* dict is supplied, accumulated seconds are added to keys
    'yolo_s', 'hdf_s', and 'pose_s'.

    hdf_resolution: bins-per-mm for the histogram depth filter.  The interactive
    dialog uses slider_value_bins_per_m / 1000.0 (default 1/1000 = 0.001), which
    gives a coarse histogram appropriate for depth in mm.  Passing 1.0 would
    create one bin per mm and cause almost all depth pixels to be discarded.
    """
    dataset_root = frame_info["dataset_root"]
    frame_id     = frame_info["frame_id"]
    image_path   = frame_info.get("image_path", "")

    depth_dir = os.path.join(dataset_root, "depth_files")
    calib_dir = os.path.join(dataset_root, "calib")
    ann_path  = os.path.join(dataset_root, "annotations", f"{frame_id}.json")

    depth_path = find_depth_file(depth_dir, frame_id)
    calib_path = find_camera_params_file(calib_dir, frame_id)
    if depth_path is None or calib_path is None or not os.path.exists(image_path):
        return []
    if not os.path.exists(ann_path):
        print(f"WARN: no annotation file for frame {frame_id} at {ann_path}", file=sys.stderr)
        return []

    depth_raw = load_depth_file(depth_path)   # uint16 mm

    # Align depth to color image space when calib is JSON (e.g. Kinect V2)
    if calib_path.lower().endswith(".json"):
        depth_aligned, fx, fy, cx_cam, cy_cam = align_depth_to_color(depth_raw, calib_path)
    else:
        depth_aligned = depth_raw
        fx, fy, cx_cam, cy_cam = load_intrinsics(calib_path)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return []
    img_h, img_w = img_bgr.shape[:2]

    # ── YOLO: run for timing only; detections are discarded ───────────────
    _t0 = time.time()
    try:
        model(image_path, verbose=False, conf=confidence)
    except Exception as e:
        print(f"WARN: YOLO failed on {frame_id}: {e}", file=sys.stderr)
    if timing is not None:
        timing["yolo_s"] = timing.get("yolo_s", 0.0) + (time.time() - _t0)

    # ── Load GT annotations ───────────────────────────────────────────────
    with open(ann_path) as f:
        ann_data = json.load(f)

    preds = []
    for ann in ann_data.get("annotations", []):
        cat_id   = ann.get("category_id", 0)
        cls_name = _CAT_ID_TO_NAME.get(cat_id, "")
        ann_id   = ann.get("id")

        # Skip annotations that have no valid GT 3D bbox — they cannot be
        # matched in metric computation and would only create false positives.
        bbox_3d = ann.get("bbox_3d")
        if bbox_3d is None:
            continue
        gt_dims = bbox_3d.get("dimensions", {})
        if max(gt_dims.get("length", 0), gt_dims.get("width", 0), gt_dims.get("height", 0)) == 0:
            continue

        # Skip if no polygon segmentation (nothing to mask)
        segs = ann.get("segmentation", [])
        if not segs:
            print(f"WARN: ann {ann_id} in {frame_id} has no segmentation — skipped", file=sys.stderr)
            continue

        # COCO bbox: [x, y, width, height]
        bx, by, bw, bh = ann["bbox"]
        x1 = max(0, int(bx))
        y1 = max(0, int(by))
        x2 = min(img_w, int(bx + bw))
        y2 = min(img_h, int(by + bh))
        if x2 <= x1 or y2 <= y1:
            continue

        # Rasterise polygon segmentation to binary mask
        mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
        for seg in segs:
            pts = np.array(seg, dtype=np.float32).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(mask_full, [pts], 1)

        mask_crop  = mask_full[y1:y2, x1:x2]
        depth_crop = depth_aligned[y1:y2, x1:x2]
        dep_masked = np.where(mask_crop.astype(bool), depth_crop, 0)

        # HDF
        _t0 = time.time()
        try:
            filtered_depth, *_ = apply_hist_depth_filter(
                dep_masked, resolution=hdf_resolution,
                max_height_percent=max_height_percent,
            )
        except Exception as e:
            print(f"WARN: HDF failed on {frame_id} ann {ann_id}: {e}", file=sys.stderr)
            filtered_depth = dep_masked
        finally:
            if timing is not None:
                timing["hdf_s"] = timing.get("hdf_s", 0.0) + (time.time() - _t0)

        mask_hdf = (filtered_depth > 0).astype(np.uint8)
        if mask_hdf.sum() == 0:
            print(f"WARN: no depth after HDF on {frame_id} ann {ann_id}", file=sys.stderr)
            continue

        # Pose estimation with known class dimensions
        _t0 = time.time()
        try:
            result = estimate_3d_pose(
                filtered_depth, mask_hdf, x1, y1, fx, fy, cx_cam, cy_cam,
                class_dims=_CLASS_DIMS.get(cls_name),
                class_dims_range=_CLASS_DIMS_RANGE.get(cls_name),
            )
        except Exception as e:
            print(f"WARN: estimate_3d_pose failed on {frame_id} ann {ann_id}: {e}", file=sys.stderr)
            result = None
        finally:
            if timing is not None:
                timing["pose_s"] = timing.get("pose_s", 0.0) + (time.time() - _t0)

        if result is None:
            continue

        _distance, center, dims, yaw_deg, _bbox = result

        # estimate_3d_pose returns center=[0,0,0] with dims=[0,h,0] when the
        # oriented bbox (yaw estimation) fails — not enough depth points.
        # Discard these; they are false positives that drag AP/ATE down.
        if center[2] == 0.0 and dims[0] == 0.0:
            print(f"WARN: yaw estimation failed for {frame_id} ann {ann_id} — skipped", file=sys.stderr)
            continue

        obj = make_label_object(cls_name, center, dims, yaw_deg)
        preds.append({
            "category_id":  cat_id,
            "annotation_id": ann_id,  # 1-to-1 mapping to GT annotation
            "score":         1.0,     # GT masks → perfect detection assumed
            "bbox_3d": {
                "center":     obj["centroid"],
                "dimensions": obj["dimensions"],
                "yaw":        math.radians(obj["rotations"]["y"]),
            },
        })
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.input) as f:
        payload = json.load(f)

    if not _HAS_YOLO:
        print("ERROR: ultralytics not installed", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(_MODEL_PATH):
        print(f"ERROR: model not found at {_MODEL_PATH}", file=sys.stderr)
        sys.exit(1)

    model = YOLO(_MODEL_PATH)
    # Warm up: one dummy call so GPU initialisation and weight transfer don't
    # pollute the per-frame inference timing that follows.
    _dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    model(_dummy, verbose=False)

    params = payload.get("params", {})
    confidence         = float(params.get("confidence", 0.5))
    # resolution param is slider bins-per-metre; HDF expects bins-per-mm → divide by 1000
    hdf_resolution     = float(params.get("resolution", 1)) / 1000.0
    max_height_percent = float(params.get("max_height_percent", 5.0))

    t_start = time.time()   # start AFTER warmup
    timing: dict = {}
    output = {}
    for frame_info in payload["frames"]:
        frame_id = frame_info["frame_id"]
        try:
            preds = _run_frame(frame_info, model,
                               confidence=confidence,
                               hdf_resolution=hdf_resolution,
                               max_height_percent=max_height_percent,
                               timing=timing)
        except Exception as e:
            print(f"WARN: frame {frame_id} failed: {e}", file=sys.stderr)
            preds = []
        output[frame_id] = preds

    result = {"_timing": timing, "_elapsed": time.time() - t_start, "predictions": output}
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
