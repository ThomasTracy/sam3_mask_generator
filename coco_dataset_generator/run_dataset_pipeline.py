from pathlib import Path
from typing import List, Optional

try:
    from .coco_utils import load_yaml_config, resolve_image_dir_list
    from .generate_coco_dataset import generate_from_config
    from .visualize_coco_dataset import visualize_from_config
except ImportError:
    from coco_utils import load_yaml_config, resolve_image_dir_list
    from generate_coco_dataset import generate_from_config
    from visualize_coco_dataset import visualize_from_config


def _resolve_image_dir_list(config_path: Optional[str] = None) -> List[str]:
    config = load_yaml_config(config_path)
    return resolve_image_dir_list(config)


def run_pipeline(config_path: Optional[str] = None) -> None:
    image_dirs = _resolve_image_dir_list(config_path=config_path)

    for idx, image_dir in enumerate(image_dirs, start=1):
        clip_name = Path(image_dir).name
        print(f"[Batch {idx}/{len(image_dirs)}] Processing: {image_dir}")

        annotation_path = generate_from_config(
            config_path=config_path,
            image_dir_override=image_dir,
        )
        print(f"[Batch {idx}/{len(image_dirs)}][1/2] ({clip_name}) COCO annotation generated: {annotation_path}")

        vis_dir = visualize_from_config(
            config_path=config_path,
            annotation_path_override=annotation_path,
            image_dir_override=image_dir,
        )
        print(f"[Batch {idx}/{len(image_dirs)}][2/2] ({clip_name}) Visualization generated: {vis_dir}")


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
