from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pycocotools.mask as mask_utils

try:
    from .coco_utils import load_json, write_json
except ImportError:
    from coco_utils import load_json, write_json


def _decode_segmentation_to_mask(segmentation: Dict, height: int, width: int) -> np.ndarray:
    """Decode COCO RLE segmentation to a binary mask (H, W), dtype=uint8 in {0,1}."""
    if isinstance(segmentation, dict) and isinstance(segmentation.get("counts"), list):
        rle = mask_utils.frPyObjects(segmentation, height, width)
    else:
        rle = segmentation

    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return (mask > 0).astype(np.uint8)


def _mask_to_polygons(mask: np.ndarray) -> List[List[float]]:
    """Convert binary mask to COCO polygon format: [[x1,y1,...], ...]."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polygons: List[List[float]] = []
    for contour in contours:
        if contour is None or len(contour) < 3:
            continue

        points = contour.reshape(-1, 2)
        if points.shape[0] < 3:
            continue

        poly = points.astype(float).flatten().tolist()
        if len(poly) >= 6 and len(poly) % 2 == 0:
            polygons.append(poly)

    return polygons


def _fallback_bbox_polygon(mask: np.ndarray) -> List[List[float]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return []

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    return [[x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]]


def convert_coco_rle_to_polygon(input_json_path: str, output_json_path: str) -> None:
    input_path = Path(input_json_path)
    output_path = Path(output_json_path)

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    coco = load_json(input_path)

    image_hw: Dict[int, Tuple[int, int]] = {
        int(img["id"]): (int(img["height"]), int(img["width"]))
        for img in coco.get("images", [])
    }

    converted_count = 0
    skipped_count = 0

    for ann in coco.get("annotations", []):
        segmentation = ann.get("segmentation", None)
        if segmentation is None:
            skipped_count += 1
            continue

        image_id = int(ann["image_id"])
        if image_id not in image_hw:
            skipped_count += 1
            continue

        height, width = image_hw[image_id]

        # 如果本来就是 polygon，跳过
        if isinstance(segmentation, list):
            skipped_count += 1
            continue

        try:
            mask = _decode_segmentation_to_mask(segmentation, height, width)
            polygons = _mask_to_polygons(mask)
            if len(polygons) == 0:
                polygons = _fallback_bbox_polygon(mask)

            if len(polygons) == 0:
                skipped_count += 1
                continue

            ann["segmentation"] = polygons
            ann["area"] = float(mask.sum())
            converted_count += 1
        except Exception:
            skipped_count += 1
            continue

    write_json(output_path, coco)

    print(f"转换完成: {output_path}")
    print(f"成功转换 annotation 数量: {converted_count}")
    print(f"跳过 annotation 数量: {skipped_count}")


def main() -> None:
    # ===== 在这里直接修改参数（不使用 argparse） =====
    input_json_path = "/media/robot/date/datasets/RF_DETR/NEW_CLIP/train/_annotations.coco.json"
    output_json_path = "/media/robot/date/datasets/RF_DETR/NEW_CLIP/train/_annotations.coco_polygon.json"

    convert_coco_rle_to_polygon(
        input_json_path=input_json_path,
        output_json_path=output_json_path,
    )


if __name__ == "__main__":
    main()
