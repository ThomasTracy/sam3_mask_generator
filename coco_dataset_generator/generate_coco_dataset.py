from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pycocotools.mask as mask_utils
import torch
from PIL import Image
from tqdm import tqdm

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

try:
    from .coco_utils import (
        DEFAULT_DYNAMIC_CATEGORY_NAMES,
        list_image_files,
        load_yaml_config,
        normalize_string_list,
        resolve_single_image_dir,
        write_json,
    )
except ImportError:
    from coco_utils import (
        DEFAULT_DYNAMIC_CATEGORY_NAMES,
        list_image_files,
        load_yaml_config,
        normalize_string_list,
        resolve_single_image_dir,
        write_json,
    )


SPECIAL_CATEGORY_NAMES = {"road", "ground"}


def resolve_paths(config: Dict, image_dir_override: Optional[str] = None) -> Tuple[Path, Path, Path, Path]:
    dataset_cfg = config.get("dataset", {})
    image_dir_path = resolve_single_image_dir(config, image_dir_override=image_dir_override)
    raw_image_dirname = dataset_cfg.get("raw_image_dirname", "raw_image")
    annotation_filename = dataset_cfg.get("annotation_filename", "_annotations.coco.json")
    metadata_filename = dataset_cfg.get("metadata_filename", "_metadata.json")

    raw_image_dir = image_dir_path / raw_image_dirname
    annotation_path = image_dir_path / annotation_filename
    metadata_path = image_dir_path / metadata_filename

    if not raw_image_dir.exists() or not raw_image_dir.is_dir():
        raise FileNotFoundError(f"原始图像目录不存在: {raw_image_dir}")

    return image_dir_path, raw_image_dir, annotation_path, metadata_path


def parse_category_definitions(config: Dict) -> List[Dict]:
    generator_cfg = config.get("generator", {})
    categories = generator_cfg.get("categories", [])

    if isinstance(categories, dict):
        parsed: List[Dict] = []
        for name, category_cfg in categories.items():
            parsed.append(
                {
                    "name": name,
                    "category_id": int(category_cfg["category_id"]),
                    "supercategory": category_cfg.get("supercategory", "object"),
                    "prompts": list(category_cfg.get("prompts", [])),
                    "confidence_threshold": category_cfg.get("confidence_threshold", None),
                }
            )
        categories = parsed

    if not isinstance(categories, list) or len(categories) == 0:
        raise ValueError("配置缺失: generator.categories")

    normalized: List[Dict] = []
    for item in categories:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        category_id = item.get("category_id")
        prompts = item.get("prompts", [])
        if not name or category_id is None or not isinstance(prompts, list) or len(prompts) == 0:
            raise ValueError(f"类别配置不完整: {item}")
        normalized.append(
            {
                "name": str(name),
                "category_id": int(category_id),
                "supercategory": str(item.get("supercategory", "object")),
                "prompts": [str(p) for p in prompts],
                "confidence_threshold": (
                    float(item["confidence_threshold"]) if item.get("confidence_threshold") is not None else None
                ),
            }
        )

    return sorted(normalized, key=lambda x: x["category_id"])


def mask_to_numpy(mask) -> np.ndarray:
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()
    else:
        mask = np.asarray(mask)

    # 统一处理 SAM 可能返回的不同维度：
    # [H, W] / [1, H, W] / [H, W, 1] / 其他包含单例维度的情况
    mask = np.squeeze(mask)

    if mask.ndim == 2:
        return mask.astype(bool)

    if mask.ndim == 3:
        # 兜底：若仍是三维，优先取第一个通道/切片
        if mask.shape[0] >= 1:
            mask = mask[0]
        else:
            raise ValueError(f"无效的 mask 形状: {mask.shape}")
        return np.asarray(mask).astype(bool)

    raise ValueError(f"无法解析的 mask 形状: {mask.shape}")


def resize_mask_to_image(mask: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    target_w, target_h = image_size
    mask = np.squeeze(mask)

    if mask.ndim != 2:
        raise ValueError(f"resize_mask_to_image 期望二维 mask，实际: {mask.shape}")

    if mask.shape == (target_h, target_w):
        return mask.astype(bool)

    mask_uint8 = np.ascontiguousarray(mask.astype(np.uint8) * 255)
    resized = Image.fromarray(mask_uint8).resize((target_w, target_h), Image.NEAREST)
    return np.array(resized) > 0


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)
    union = np.logical_or(mask_a, mask_b)
    union_sum = union.sum()
    if union_sum == 0:
        return 0.0
    inter = np.logical_and(mask_a, mask_b)
    return float(inter.sum() / union_sum)


def is_duplicate_mask(mask: np.ndarray, stored_masks: List[np.ndarray], iou_threshold: float) -> bool:
    for existing_mask in stored_masks:
        if mask_iou(mask, existing_mask) >= iou_threshold:
            return True
    return False


def encode_mask_to_rle(mask: np.ndarray) -> Dict:
    mask_uint8 = np.asfortranarray(mask.astype(np.uint8))
    rle = mask_utils.encode(mask_uint8)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def build_categories(category_defs: List[Dict]) -> List[Dict]:
    return [
        {
            "id": category["category_id"],
            "name": category["name"],
            "supercategory": category["supercategory"],
        }
        for category in category_defs
    ]


def build_annotation_from_mask(mask_np: np.ndarray, image_id: int, category_id: int, annotation_id: int) -> Dict:
    rle = encode_mask_to_rle(mask_np)
    area = float(mask_utils.area(rle))
    bbox = [float(x) for x in mask_utils.toBbox(rle).tolist()]
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": int(category_id),
        "segmentation": rle,
        "area": area,
        "bbox": bbox,
        "iscrowd": 0,
    }


def filter_ground_masks_by_road_overlap(
    road_masks: List[np.ndarray],
    ground_masks: List[np.ndarray],
    iou_threshold: float,
) -> List[np.ndarray]:
    if len(road_masks) == 0 or len(ground_masks) == 0:
        return ground_masks

    filtered_ground_masks: List[np.ndarray] = []
    road_items = []
    for road_mask in road_masks:
        road_bool = road_mask.astype(bool)
        road_items.append((road_bool, int(road_bool.sum())))
    for ground_mask in ground_masks:
        ground_bool = ground_mask.astype(bool)
        ground_area = int(ground_bool.sum())
        overlapped_with_road = False
        for road_bool, road_area in road_items:
            inter = np.logical_and(ground_bool, road_bool).sum()
            if inter == 0:
                continue

            union = np.logical_or(ground_bool, road_bool).sum()
            normal_iou = float(inter / union) if union > 0 else 0.0
            inside_iou_ground = float(inter / ground_area) if ground_area > 0 else 0.0
            inside_iou_road = float(inter / road_area) if road_area > 0 else 0.0

            if (
                normal_iou > iou_threshold
                or inside_iou_ground > iou_threshold
                or inside_iou_road > iou_threshold
            ):
                overlapped_with_road = True
                break
        if not overlapped_with_road:
            filtered_ground_masks.append(ground_mask)

    return filtered_ground_masks


def merge_masks(masks: List[np.ndarray]) -> Optional[np.ndarray]:
    if len(masks) == 0:
        return None
    merged_mask = np.any(np.stack(masks, axis=0), axis=0)
    if merged_mask.sum() == 0:
        return None
    return merged_mask


def should_keep_instance_by_area(
    category_name: str,
    mask_np: np.ndarray,
    min_dynamic_instance_area: int,
    dynamic_category_names: Set[str],
    dynamic_min_instance_area_by_category: Dict[str, int],
) -> bool:
    category_name_lower = category_name.lower()

    # 优先使用按类别单独配置的阈值
    category_min_area = dynamic_min_instance_area_by_category.get(category_name_lower)
    if category_min_area is not None:
        if int(category_min_area) <= 0:
            return True
        return int(mask_np.sum()) >= int(category_min_area)

    # 兼容旧配置：动态类别共享同一个面积阈值
    if min_dynamic_instance_area <= 0:
        return True

    if category_name_lower not in dynamic_category_names:
        return True

    return int(mask_np.sum()) >= int(min_dynamic_instance_area)


def build_instance_count_by_category(annotations: List[Dict], category_defs: List[Dict]) -> Dict[str, int]:
    id_to_name = {int(category["category_id"]): str(category["name"]) for category in category_defs}
    category_counter: Dict[str, int] = {name: 0 for name in id_to_name.values()}

    for ann in annotations:
        category_id = int(ann["category_id"])
        category_name = id_to_name.get(category_id, str(category_id))
        category_counter[category_name] = category_counter.get(category_name, 0) + 1

    return category_counter


def save_metadata(
    image_dir_path: Path,
    images: List[Dict],
    annotations: List[Dict],
    category_defs: List[Dict],
    metadata_path: Path,
) -> None:
    metadata = {
        "folder_name": image_dir_path.name,
        "image_count": len(images),
        "instance_count_by_category": build_instance_count_by_category(annotations, category_defs),
        "description": "",
    }

    write_json(metadata_path, metadata)


def infer_image_annotations(
    processor: Sam3Processor,
    image: Image.Image,
    image_id: int,
    category_defs: List[Dict],
    annotation_start_id: int,
    confidence_threshold: float,
    duplicate_iou_threshold: float,
    duplicate_iou_threshold_ground_road: float,
    min_dynamic_instance_area: int,
    dynamic_category_names: Set[str],
    dynamic_min_instance_area_by_category: Dict[str, int],
) -> Tuple[List[Dict], int]:
    inference_state = processor.set_image(image)
    image_width, image_height = image.size
    annotations: List[Dict] = []
    next_annotation_id = annotation_start_id

    special_category_ids: Dict[str, int] = {}
    special_category_masks: Dict[str, List[np.ndarray]] = {name: [] for name in SPECIAL_CATEGORY_NAMES}

    for category in category_defs:
        category_name = str(category["name"]).lower()
        category_id = int(category["category_id"])
        category_threshold = category.get("confidence_threshold")
        current_threshold = float(category_threshold) if category_threshold is not None else confidence_threshold

        # Sam3Processor 内部也会按自身阈值先筛选一次，需要同步到类别阈值
        processor.set_confidence_threshold(current_threshold)

        stored_masks: List[np.ndarray] = []

        is_special_category = category_name in SPECIAL_CATEGORY_NAMES
        if is_special_category:
            special_category_ids[category_name] = category_id

        for prompt in category["prompts"]:
            output = processor.set_text_prompt(state=inference_state, prompt=prompt)
            masks = output.get("masks", [])

            if len(masks) == 0:
                continue

            for mask in masks:
                mask_np = mask_to_numpy(mask)
                mask_np = resize_mask_to_image(mask_np, (image_width, image_height))

                if mask_np.sum() == 0:
                    continue
                if not should_keep_instance_by_area(
                    category_name=category_name,
                    mask_np=mask_np,
                    min_dynamic_instance_area=min_dynamic_instance_area,
                    dynamic_category_names=dynamic_category_names,
                    dynamic_min_instance_area_by_category=dynamic_min_instance_area_by_category,
                ):
                    continue
                if is_duplicate_mask(mask_np, stored_masks, iou_threshold=duplicate_iou_threshold):
                    continue

                stored_masks.append(mask_np)

                if is_special_category:
                    # road/ground 先保存所有实例，后续再做跨类别过滤+类内合并
                    special_category_masks[category_name].append(mask_np)
                    continue

                annotations.append(
                    build_annotation_from_mask(
                        mask_np=mask_np,
                        image_id=image_id,
                        category_id=category_id,
                        annotation_id=next_annotation_id,
                    )
                )
                next_annotation_id += 1

    # 特殊处理：road / ground 跨类别去重（冲突保留 road，删除 ground）
    road_masks = special_category_masks.get("road", [])
    ground_masks = special_category_masks.get("ground", [])
    filtered_ground_masks = filter_ground_masks_by_road_overlap(
        road_masks=road_masks,
        ground_masks=ground_masks,
        iou_threshold=duplicate_iou_threshold_ground_road,
    )

    # 过滤后分别做类内 merge，保证最终每类最多一个 instance
    special_merged = {
        "road": merge_masks(road_masks),
        "ground": merge_masks(filtered_ground_masks),
    }
    for special_name in ["road", "ground"]:
        merged_mask = special_merged[special_name]
        category_id = special_category_ids.get(special_name)
        if merged_mask is None or category_id is None:
            continue

        annotations.append(
            build_annotation_from_mask(
                mask_np=merged_mask,
                image_id=image_id,
                category_id=category_id,
                annotation_id=next_annotation_id,
            )
        )
        next_annotation_id += 1

    return annotations, next_annotation_id


def generate_coco_dataset(
    image_dir_path: Path,
    raw_image_dir: Path,
    annotation_path: Path,
    metadata_path: Path,
    ckpt_path: str,
    category_defs: List[Dict],
    resolution: int,
    confidence_threshold: float,
    duplicate_iou_threshold: float,
    duplicate_iou_threshold_ground_road: float,
    min_dynamic_instance_area: int,
    dynamic_category_names: List[str],
    dynamic_min_instance_area_by_category: Dict[str, int],
) -> str:
    annotation_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_sam3_image_model(checkpoint_path=ckpt_path, load_from_HF=False)
    processor = Sam3Processor(model, resolution=resolution)
    dynamic_category_name_set = {name.lower() for name in dynamic_category_names}

    try:
        image_paths = list_image_files(raw_image_dir)
        if len(image_paths) == 0:
            raise ValueError(f"未在目录中找到图像: {raw_image_dir}")

        images = []
        annotations: List[Dict] = []
        next_annotation_id = 1

        for image_id, image_path in enumerate(tqdm(image_paths, desc="Generating COCO annotations"), start=1):
            with Image.open(image_path) as image_raw:
                image = image_raw.convert("RGB")
            width, height = image.size
            images.append(
                {
                    "id": image_id,
                    "file_name": f"{raw_image_dir.name}/{image_path.name}",
                    "width": width,
                    "height": height,
                }
            )

            image_annotations, next_annotation_id = infer_image_annotations(
                processor=processor,
                image=image,
                image_id=image_id,
                category_defs=category_defs,
                annotation_start_id=next_annotation_id,
                confidence_threshold=confidence_threshold,
                duplicate_iou_threshold=duplicate_iou_threshold,
                duplicate_iou_threshold_ground_road=duplicate_iou_threshold_ground_road,
                min_dynamic_instance_area=min_dynamic_instance_area,
                dynamic_category_names=dynamic_category_name_set,
                dynamic_min_instance_area_by_category=dynamic_min_instance_area_by_category,
            )
            annotations.extend(image_annotations)

        coco_dict = {
            "info": {
                "description": "SAM3 generated dataset",
                "version": "2.0",
                "year": 2026,
            },
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": build_categories(category_defs),
        }

        write_json(annotation_path, coco_dict)

        save_metadata(
            image_dir_path=image_dir_path,
            images=images,
            annotations=annotations,
            category_defs=category_defs,
            metadata_path=metadata_path,
        )
    finally:
        del processor
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return str(annotation_path)


def generate_from_config(config_path: Optional[str] = None, image_dir_override: Optional[str] = None) -> str:
    config = load_yaml_config(config_path)
    image_dir_path, raw_image_dir, annotation_path, metadata_path = resolve_paths(
        config,
        image_dir_override=image_dir_override,
    )

    model_cfg = config.get("model", {})
    generator_cfg = config.get("generator", {})

    ckpt_path = model_cfg.get("ckpt_path")
    if not ckpt_path:
        raise ValueError("配置缺失: model.ckpt_path")

    resolution = int(model_cfg.get("resolution", 1008))
    confidence_threshold = float(model_cfg.get("confidence_threshold", 0.5))
    duplicate_iou_threshold = float(generator_cfg.get("duplicate_iou_threshold", 0.9))
    duplicate_iou_threshold_ground_road = float(generator_cfg.get("duplicate_iou_threshold_ground_road", 0.3))
    min_dynamic_instance_area = int(generator_cfg.get("min_dynamic_instance_area", 0))
    dynamic_category_names = normalize_string_list(
        generator_cfg.get("dynamic_category_names"),
        default=DEFAULT_DYNAMIC_CATEGORY_NAMES,
        field_name="generator.dynamic_category_names",
    )

    dynamic_min_instance_area_by_category_raw = generator_cfg.get(
        "dynamic_min_instance_area_by_category",
        {},
    )
    if not isinstance(dynamic_min_instance_area_by_category_raw, dict):
        raise ValueError("配置错误: generator.dynamic_min_instance_area_by_category 必须是字典")
    dynamic_min_instance_area_by_category = {
        str(name).lower(): int(val)
        for name, val in dynamic_min_instance_area_by_category_raw.items()
    }
    category_defs = parse_category_definitions(config)

    return generate_coco_dataset(
        image_dir_path=image_dir_path,
        raw_image_dir=raw_image_dir,
        annotation_path=annotation_path,
        metadata_path=metadata_path,
        ckpt_path=str(ckpt_path),
        category_defs=category_defs,
        resolution=resolution,
        confidence_threshold=confidence_threshold,
        duplicate_iou_threshold=duplicate_iou_threshold,
        duplicate_iou_threshold_ground_road=duplicate_iou_threshold_ground_road,
        min_dynamic_instance_area=min_dynamic_instance_area,
        dynamic_category_names=dynamic_category_names,
        dynamic_min_instance_area_by_category=dynamic_min_instance_area_by_category,
    )


def main() -> None:
    annotation_path = generate_from_config()
    print(f"COCO annotation saved to: {annotation_path}")


if __name__ == "__main__":
    main()
