from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from .coco_utils import load_json, load_yaml_config, write_json
except ImportError:
    from coco_utils import load_json, load_yaml_config, write_json


def resolve_root_and_filenames(config: Dict) -> Tuple[Path, str, str]:
    dataset_cfg = config.get("dataset", {})
    root = dataset_cfg.get("root")
    if not root:
        raise ValueError("配置缺失: dataset.root")

    root_path = Path(root)
    if not root_path.exists() or not root_path.is_dir():
        raise FileNotFoundError(f"根目录不存在: {root_path}")

    annotation_filename = dataset_cfg.get("annotation_filename", "_annotations.coco.json")
    metadata_filename = dataset_cfg.get("metadata_filename", "_metadata.json")
    return root_path, annotation_filename, metadata_filename


def collect_clip_dirs(root_path: Path) -> List[Path]:
    return sorted([p for p in root_path.iterdir() if p.is_dir()], key=lambda x: x.name)


def merge_clip_annotations(
    clip_dirs: List[Path],
    annotation_filename: str,
) -> Tuple[Dict, List[Path]]:
    merged_images: List[Dict] = []
    merged_annotations: List[Dict] = []
    merged_categories: List[Dict] = []
    merged_licenses: List[Dict] = []
    merged_info: Dict = {
        "description": "Merged SAM3 generated dataset",
        "version": "2.0",
        "year": 2026,
    }

    next_image_id = 1
    next_annotation_id = 1
    processed_clip_dirs: List[Path] = []

    for clip_dir in clip_dirs:
        ann_path = clip_dir / annotation_filename
        if not ann_path.exists():
            continue

        clip_coco = load_json(ann_path)

        processed_clip_dirs.append(clip_dir)

        if not merged_categories:
            merged_categories = clip_coco.get("categories", [])
        if not merged_licenses:
            merged_licenses = clip_coco.get("licenses", [])
        if clip_coco.get("info"):
            merged_info = clip_coco.get("info")

        image_id_mapping: Dict[int, int] = {}

        for image in clip_coco.get("images", []):
            old_image_id = int(image["id"])
            new_image_id = next_image_id
            next_image_id += 1

            new_image = dict(image)
            new_image["id"] = new_image_id
            new_image["file_name"] = f"{clip_dir.name}/{image['file_name']}"
            merged_images.append(new_image)
            image_id_mapping[old_image_id] = new_image_id

        for ann in clip_coco.get("annotations", []):
            old_image_id = int(ann["image_id"])
            if old_image_id not in image_id_mapping:
                continue

            new_ann = dict(ann)
            new_ann["id"] = next_annotation_id
            next_annotation_id += 1
            new_ann["image_id"] = image_id_mapping[old_image_id]
            merged_annotations.append(new_ann)

    merged_coco = {
        "info": merged_info,
        "licenses": merged_licenses,
        "images": merged_images,
        "annotations": merged_annotations,
        "categories": merged_categories,
    }
    return merged_coco, processed_clip_dirs


def merge_clip_metadata(
    clip_dirs: List[Path],
    metadata_filename: str,
    merged_categories: List[Dict],
    root_path: Path,
) -> Dict:
    total_images = 0
    instance_counter: Dict[str, int] = defaultdict(int)

    for clip_dir in clip_dirs:
        meta_path = clip_dir / metadata_filename
        if not meta_path.exists():
            continue

        meta = load_json(meta_path)

        total_images += int(meta.get("image_count", 0))
        for name, count in meta.get("instance_count_by_category", {}).items():
            instance_counter[str(name)] += int(count)

    # 保证类别齐全（即使某些类别总数为 0）
    for category in merged_categories:
        category_name = str(category.get("name", ""))
        if category_name and category_name not in instance_counter:
            instance_counter[category_name] = 0

    merged_metadata = {
        "folder_name": root_path.name,
        "image_count": total_images,
        "instance_count_by_category": dict(sorted(instance_counter.items(), key=lambda x: x[0])),
        "description": "",
    }
    return merged_metadata


def run_merge(config_path: Optional[str] = None) -> Tuple[str, str]:
    config = load_yaml_config(config_path)
    root_path, annotation_filename, metadata_filename = resolve_root_and_filenames(config)

    clip_dirs = collect_clip_dirs(root_path)
    merged_coco, processed_clip_dirs = merge_clip_annotations(
        clip_dirs=clip_dirs,
        annotation_filename=annotation_filename,
    )

    merged_metadata = merge_clip_metadata(
        clip_dirs=processed_clip_dirs,
        metadata_filename=metadata_filename,
        merged_categories=merged_coco.get("categories", []),
        root_path=root_path,
    )

    merged_annotation_path = root_path / annotation_filename
    merged_metadata_path = root_path / metadata_filename

    write_json(merged_annotation_path, merged_coco)
    write_json(merged_metadata_path, merged_metadata)

    return str(merged_annotation_path), str(merged_metadata_path)


def main() -> None:
    merged_annotation_path, merged_metadata_path = run_merge()
    print(f"Merged annotation saved to: {merged_annotation_path}")
    print(f"Merged metadata saved to: {merged_metadata_path}")


if __name__ == "__main__":
    main()
