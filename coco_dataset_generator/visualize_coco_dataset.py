from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pycocotools.mask as mask_utils
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

try:
    from .coco_utils import (
        DEFAULT_DYNAMIC_CATEGORY_NAMES,
        VALID_IMAGE_SUFFIXES,
        load_json,
        load_yaml_config,
        normalize_string_list,
        parse_rgb_triplet,
        resolve_single_image_dir,
    )
except ImportError:
    from coco_utils import (
        DEFAULT_DYNAMIC_CATEGORY_NAMES,
        VALID_IMAGE_SUFFIXES,
        load_json,
        load_yaml_config,
        normalize_string_list,
        parse_rgb_triplet,
        resolve_single_image_dir,
    )


DEFAULT_COLOR_MAP_BY_NAME = {
    "car": (255, 99, 71),
    "truck": (65, 105, 225),
    "bus": (0, 100, 0),
    "pedestrian": (255, 20, 147),
    "rider": (0, 255, 127),
    "road": (0, 206, 209),
    "ground": (255, 215, 0),
    "stair": (255, 69, 0),
}


def resolve_paths(
    config: Dict,
    annotation_path_override: Optional[str] = None,
    image_dir_override: Optional[str] = None,
) -> Tuple[Path, Path, Path]:
    dataset_cfg = config.get("dataset", {})
    image_dir_path = resolve_single_image_dir(config, image_dir_override=image_dir_override)
    raw_image_dirname = dataset_cfg.get("raw_image_dirname", "raw_image")
    annotation_filename = dataset_cfg.get("annotation_filename", "_annotations.coco.json")
    vis_dirname = dataset_cfg.get("vis_dirname", "vis")

    raw_image_dir = image_dir_path / raw_image_dirname
    vis_dir = image_dir_path / vis_dirname

    if annotation_path_override:
        annotation_path = Path(annotation_path_override)
    else:
        annotation_path = image_dir_path / annotation_filename

    if not raw_image_dir.exists() or not raw_image_dir.is_dir():
        raise FileNotFoundError(f"原始图像目录不存在: {raw_image_dir}")
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO 标注文件不存在: {annotation_path}")

    return raw_image_dir, annotation_path, vis_dir


def load_coco_annotations(annotation_path: Path) -> Dict:
    return load_json(annotation_path)


def build_index(coco_data: Dict) -> Tuple[Dict[int, Dict], Dict[int, List[Dict]], Dict[int, str]]:
    image_index = {int(image["id"]): image for image in coco_data.get("images", [])}
    ann_index: Dict[int, List[Dict]] = {}
    for ann in coco_data.get("annotations", []):
        ann_index.setdefault(int(ann["image_id"]), []).append(ann)
    category_index = {int(category["id"]): category["name"] for category in coco_data.get("categories", [])}
    return image_index, ann_index, category_index


def find_image_path(raw_image_dir: Path, file_name: str) -> Optional[Path]:
    candidate = raw_image_dir / file_name
    if candidate.exists() and candidate.is_file():
        return candidate

    stem = Path(file_name).stem
    for suffix in VALID_IMAGE_SUFFIXES:
        candidate = raw_image_dir / f"{stem}{suffix}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def decode_mask(segmentation: Dict) -> np.ndarray:
    if isinstance(segmentation.get("counts"), list):
        rle = mask_utils.frPyObjects(segmentation, segmentation["size"][0], segmentation["size"][1])
    else:
        rle = segmentation
    mask = mask_utils.decode(rle)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(bool)


def build_category_color_by_id(
    category_index: Dict[int, str],
    category_color_map_cfg: Dict,
) -> Dict[int, Tuple[int, int, int]]:
    color_by_id: Dict[int, Tuple[int, int, int]] = {}

    # 先用默认值填充
    for category_id, category_name in category_index.items():
        name_lower = str(category_name).lower()
        if name_lower in DEFAULT_COLOR_MAP_BY_NAME:
            color_by_id[int(category_id)] = DEFAULT_COLOR_MAP_BY_NAME[name_lower]

    # 再用配置覆盖
    if isinstance(category_color_map_cfg, dict):
        for category_id, category_name in category_index.items():
            cfg_rgb = category_color_map_cfg.get(str(category_name))
            if cfg_rgb is None:
                cfg_rgb = category_color_map_cfg.get(str(category_name).lower())
            parsed = parse_rgb_triplet(cfg_rgb)
            if parsed is not None:
                color_by_id[int(category_id)] = parsed

    # 兜底：保证每个类别都有颜色
    fallback_palette = list(DEFAULT_COLOR_MAP_BY_NAME.values())
    for category_id in sorted(category_index.keys()):
        if int(category_id) not in color_by_id:
            color_by_id[int(category_id)] = fallback_palette[(int(category_id) - 1) % len(fallback_palette)]

    return color_by_id


def color_for_category(category_id: int, category_color_by_id: Dict[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    return category_color_by_id[int(category_id)]


def color_for_dynamic_instance(instance_id: int) -> Tuple[int, int, int]:
    # 使用实例 id 生成稳定伪随机颜色，保证同一实例跨次可视化颜色一致
    r = (instance_id * 37 + 53) % 256
    g = (instance_id * 67 + 97) % 256
    b = (instance_id * 97 + 151) % 256
    return int(r), int(g), int(b)


def overlay_annotations_on_image(
    image: Image.Image,
    annotations: List[Dict],
    alpha: float,
    category_index: Dict[int, str],
    category_color_by_id: Dict[int, Tuple[int, int, int]],
    dynamic_instance_coloring_enabled: bool,
    dynamic_category_names: Set[str],
) -> np.ndarray:
    image_np = np.array(image).astype(np.uint8)
    overlay = image_np.copy().astype(np.float32)
    color_layer = np.zeros_like(image_np, dtype=np.float32)
    alpha_mask = np.zeros(image_np.shape[:2], dtype=np.float32)

    sorted_annotations = sorted(annotations, key=lambda ann: ann.get("area", 0), reverse=True)
    for ann_idx, ann in enumerate(sorted_annotations):
        mask = decode_mask(ann["segmentation"])
        if mask.shape != image_np.shape[:2]:
            resized = Image.fromarray(mask.astype(np.uint8) * 255).resize((image_np.shape[1], image_np.shape[0]), Image.NEAREST)
            mask = np.array(resized) > 0

        category_id = int(ann["category_id"])
        category_name = str(category_index.get(category_id, "")).lower()

        if dynamic_instance_coloring_enabled and category_name in dynamic_category_names:
            instance_id = int(ann.get("id", ann_idx + 1))
            color = np.array(color_for_dynamic_instance(instance_id), dtype=np.float32)
        else:
            color = np.array(color_for_category(category_id, category_color_by_id), dtype=np.float32)

        color_layer[mask] = color
        alpha_mask[mask] = alpha

    overlay = overlay * (1.0 - alpha_mask[..., None]) + color_layer * alpha_mask[..., None]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def build_legend_image(
    height: int,
    category_index: Dict[int, str],
    category_color_by_id: Dict[int, Tuple[int, int, int]],
    annotations: List[Dict],
    dynamic_instance_coloring_enabled: bool,
    dynamic_category_names: Set[str],
    font_size: int,
    legend_width: int,
    block_size: int,
    bg_color: Tuple[int, int, int],
) -> Image.Image:
    legend = Image.new("RGB", (legend_width, height), color=bg_color)
    draw = ImageDraw.Draw(legend)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    draw.text((12, 10), "Category Legend", fill=(255, 255, 255), font=font)

    y = 20 + font_size
    max_items = max(1, (height - y - 10) // (block_size + 8))

    if dynamic_instance_coloring_enabled:
        # 1) 动态类别：按实例列出，如 car1/car2/...，颜色与实例着色一致
        dyn_counter: Dict[str, int] = {}
        dyn_items: List[Tuple[str, Tuple[int, int, int]]] = []

        sorted_annotations = sorted(
            annotations,
            key=lambda ann: (int(ann.get("category_id", 0)), int(ann.get("id", 0))),
        )
        for ann in sorted_annotations:
            category_id = int(ann.get("category_id", 0))
            category_name = str(category_index.get(category_id, "")).lower()
            if category_name not in dynamic_category_names:
                continue

            dyn_counter[category_name] = dyn_counter.get(category_name, 0) + 1
            label = f"{category_name}{dyn_counter[category_name]}"
            instance_id = int(ann.get("id", dyn_counter[category_name]))
            dyn_items.append((label, color_for_dynamic_instance(instance_id)))

        # 2) 非动态类别：仍按类别显示
        non_dyn_category_ids = sorted(
            {
                int(ann.get("category_id", 0))
                for ann in annotations
                if str(category_index.get(int(ann.get("category_id", 0)), "")).lower() not in dynamic_category_names
            }
        )
        non_dyn_items = [
            (str(category_index.get(cat_id, cat_id)), color_for_category(cat_id, category_color_by_id))
            for cat_id in non_dyn_category_ids
        ]

        items = (dyn_items + non_dyn_items)[:max_items]
        for label, color in items:
            draw.rectangle([12, y, 12 + block_size, y + block_size], fill=color)
            draw.text((20 + block_size, y), label, fill=(255, 255, 255), font=font)
            y += block_size + 8
    else:
        items = sorted(category_index.items(), key=lambda x: x[0])[:max_items]
        for category_id, name in items:
            color = color_for_category(int(category_id), category_color_by_id)
            draw.rectangle([12, y, 12 + block_size, y + block_size], fill=color)
            draw.text((20 + block_size, y), f"{category_id}: {name}", fill=(255, 255, 255), font=font)
            y += block_size + 8

    return legend


def render_overlay_with_legend(
    image: Image.Image,
    annotations: List[Dict],
    category_index: Dict[int, str],
    category_color_by_id: Dict[int, Tuple[int, int, int]],
    alpha: float,
    dynamic_instance_coloring_enabled: bool,
    dynamic_category_names: Set[str],
    draw_legend: bool,
    legend_font_size: int,
    legend_width: int,
    legend_block_size: int,
    legend_bg_color: Tuple[int, int, int],
) -> Image.Image:
    overlay_np = overlay_annotations_on_image(
        image=image,
        annotations=annotations,
        alpha=alpha,
        category_index=category_index,
        category_color_by_id=category_color_by_id,
        dynamic_instance_coloring_enabled=dynamic_instance_coloring_enabled,
        dynamic_category_names=dynamic_category_names,
    )
    overlay_image = Image.fromarray(overlay_np)

    if not draw_legend:
        return overlay_image

    legend_image = build_legend_image(
        height=overlay_image.height,
        category_index=category_index,
        category_color_by_id=category_color_by_id,
        annotations=annotations,
        dynamic_instance_coloring_enabled=dynamic_instance_coloring_enabled,
        dynamic_category_names=dynamic_category_names,
        font_size=legend_font_size,
        legend_width=legend_width,
        block_size=legend_block_size,
        bg_color=legend_bg_color,
    )

    canvas = Image.new("RGB", (overlay_image.width + legend_image.width, overlay_image.height), color=(0, 0, 0))
    canvas.paste(overlay_image, (0, 0))
    canvas.paste(legend_image, (overlay_image.width, 0))
    return canvas


def visualize_batch(
    raw_image_dir: Path,
    annotation_path: Path,
    vis_dir: Path,
    alpha: float,
    category_color_map_cfg: Dict,
    dynamic_instance_coloring_enabled: bool,
    dynamic_category_names: List[str],
    draw_legend: bool,
    legend_font_size: int,
    legend_width: int,
    legend_block_size: int,
    legend_bg_color: Tuple[int, int, int],
) -> str:
    coco_data = load_coco_annotations(annotation_path)
    _, ann_index, category_index = build_index(coco_data)
    category_color_by_id = build_category_color_by_id(category_index, category_color_map_cfg)
    dynamic_category_name_set = {name.lower() for name in dynamic_category_names}

    vis_dir.mkdir(parents=True, exist_ok=True)

    for image_record in tqdm(coco_data.get("images", []), desc="Visualizing COCO annotations"):
        file_name = image_record.get("file_name")
        if not file_name:
            continue

        file_name = Path(file_name).name

        image_path = find_image_path(raw_image_dir, file_name)
        if image_path is None:
            print(f"Warning: missing image {file_name}, skipping")
            continue

        with Image.open(image_path) as image_raw:
            original = image_raw.convert("RGB")
        rendered = render_overlay_with_legend(
            image=original,
            annotations=ann_index.get(int(image_record["id"]), []),
            category_index=category_index,
            category_color_by_id=category_color_by_id,
            alpha=alpha,
            dynamic_instance_coloring_enabled=dynamic_instance_coloring_enabled,
            dynamic_category_names=dynamic_category_name_set,
            draw_legend=draw_legend,
            legend_font_size=legend_font_size,
            legend_width=legend_width,
            legend_block_size=legend_block_size,
            legend_bg_color=legend_bg_color,
        )

        save_path = vis_dir / file_name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        rendered.save(save_path)

    return str(vis_dir)


def visualize_from_config(
    config_path: Optional[str] = None,
    annotation_path_override: Optional[str] = None,
    image_dir_override: Optional[str] = None,
) -> str:
    config = load_yaml_config(config_path)
    raw_image_dir, annotation_path, vis_dir = resolve_paths(
        config,
        annotation_path_override=annotation_path_override,
        image_dir_override=image_dir_override,
    )

    vis_cfg = config.get("visualization", {})
    generator_cfg = config.get("generator", {})
    alpha = float(vis_cfg.get("alpha", 0.45))
    draw_legend = bool(vis_cfg.get("draw_legend", True))
    dynamic_instance_coloring_enabled = bool(vis_cfg.get("dynamic_instance_coloring_enabled", False))
    dynamic_category_names_raw = generator_cfg.get("dynamic_category_names")
    dynamic_category_names = normalize_string_list(
        dynamic_category_names_raw if isinstance(dynamic_category_names_raw, list) else None,
        default=DEFAULT_DYNAMIC_CATEGORY_NAMES,
        field_name="generator.dynamic_category_names",
    )

    legend_cfg = vis_cfg.get("legend", {})
    category_color_map_cfg = vis_cfg.get("category_color_map", {})
    legend_font_size = int(legend_cfg.get("font_size", 16))
    legend_width = int(legend_cfg.get("width", 240))
    legend_block_size = int(legend_cfg.get("block_size", 20))

    legend_bg_color = parse_rgb_triplet(legend_cfg.get("background_color"), default=(30, 30, 30))

    return visualize_batch(
        raw_image_dir=raw_image_dir,
        annotation_path=annotation_path,
        vis_dir=vis_dir,
        alpha=alpha,
        category_color_map_cfg=category_color_map_cfg,
        dynamic_instance_coloring_enabled=dynamic_instance_coloring_enabled,
        dynamic_category_names=dynamic_category_names,
        draw_legend=draw_legend,
        legend_font_size=legend_font_size,
        legend_width=legend_width,
        legend_block_size=legend_block_size,
        legend_bg_color=legend_bg_color,
    )


def main() -> None:
    vis_dir = visualize_from_config()
    print(f"Visualization saved to: {vis_dir}")


if __name__ == "__main__":
    main()
