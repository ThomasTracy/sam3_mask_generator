import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "dataset_config.yaml"
DEFAULT_DYNAMIC_CATEGORY_NAMES = ["car", "truck", "bus", "pedestrian", "rider"]
VALID_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yaml_config(config_path: Optional[str] = None) -> Dict:
    target_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {target_path}")

    with open(target_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件格式错误，期望为字典: {target_path}")
    return cfg


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON 文件格式错误，期望为字典: {path}")
    return data


def write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_image_files(image_dir: Path) -> List[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_SUFFIXES
    )


def resolve_single_image_dir(config: Dict, image_dir_override: Optional[str] = None) -> Path:
    dataset_cfg = config.get("dataset", {})
    image_dir = image_dir_override if image_dir_override is not None else dataset_cfg.get("image_dir")
    if not image_dir:
        raise ValueError("配置缺失: dataset.image_dir")
    if isinstance(image_dir, list):
        raise ValueError("dataset.image_dir 为列表时，请使用 run_dataset_pipeline.py 统一批量处理")
    return Path(str(image_dir))


def resolve_image_dir_list(config: Dict) -> List[str]:
    dataset_cfg = config.get("dataset", {})
    image_dir = dataset_cfg.get("image_dir")

    if image_dir is None:
        raise ValueError("配置缺失: dataset.image_dir")

    if isinstance(image_dir, list):
        dirs = [str(path) for path in image_dir if str(path).strip()]
        if len(dirs) == 0:
            raise ValueError("dataset.image_dir 列表为空")
        return dirs

    # 兼容误写的 YAML：image_dir 可能被解析成单个字符串，
    # 例如 "[ /a\n/b\n/c ]" 或 "/a /b /c"。
    image_dir_str = str(image_dir).strip().strip("[]")
    candidates = [
        path.strip().strip("'\"")
        for path in re.split(r"[\s,]+", image_dir_str)
        if path.strip()
    ]
    if len(candidates) > 1:
        return candidates
    return [image_dir_str]


def normalize_string_list(value, default: Optional[List[str]] = None, field_name: str = "配置项") -> List[str]:
    if value is None:
        return list(default or [])
    if not isinstance(value, list):
        raise ValueError(f"配置错误: {field_name} 必须是列表")
    return [str(item) for item in value]


def parse_rgb_triplet(value, default: Optional[Tuple[int, int, int]] = None) -> Optional[Tuple[int, int, int]]:
    if not isinstance(value, list) or len(value) != 3:
        return default
    return int(value[0]), int(value[1]), int(value[2])
