import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import colors

#################################### For Image ####################################
from sam3.model_builder import (
    build_sam3_image_model,
    build_sam3_video_predictor,
)
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results
from tqdm import tqdm


# 显示拼接后的mask
def visualize_mask(image, mask, class_names=None, save_path=None):
    """
    可视化mask
    
    Args:
        image: PIL Image or numpy array
        mask: numpy array of mask
        class_names: 类别名称列表
        save_path: 保存路径
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # 创建颜色映射
    if class_names is None:
        class_names = ["background", "vehicle", "people", "road"]
    
    # 定义颜色（背景为透明）
    cmap = colors.ListedColormap(['black', 'red', 'blue', 'green'])
    bounds = [0, 1, 2, 3, 4]
    norm = colors.BoundaryNorm(bounds, cmap.N)
    
    # 创建可视化图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. 原始图像
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 2. Mask图像
    im = axes[1].imshow(mask, cmap=cmap, norm=norm, alpha=0.7)
    axes[1].set_title('Segmentation Mask')
    axes[1].axis('off')
    
    # 添加colorbar
    cbar = plt.colorbar(im, ax=axes[1], ticks=[0.5, 1.5, 2.5, 3.5])
    cbar.ax.set_yticklabels(class_names)
    
    # 3. 叠加图像
    axes[2].imshow(image)
    overlay = axes[2].imshow(mask, cmap=cmap, norm=norm, alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
    
    plt.show()


def visualize_mask_npy(image, mask, class_names=None, save_path=None):
    """
    可视化mask
    
    Args:
        image: PIL Image or numpy array
        mask: numpy array of mask
        class_names: 类别名称列表
        save_path: 保存路径
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # 创建颜色映射
    if class_names is None:
        class_names = ["background", "vehicle", "people", "road"]
    
    # 定义颜色（背景为透明）
    cmap = colors.ListedColormap(['black', 'red', 'blue', 'green'])
    bounds = [0, 1, 2, 3, 4]
    norm = colors.BoundaryNorm(bounds, cmap.N)
    
    # 创建可视化图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. 原始图像
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 2. Mask图像
    im = axes[1].imshow(mask, cmap=cmap, norm=norm, alpha=0.7)
    axes[1].set_title('Segmentation Mask')
    axes[1].axis('off')
    
    # 添加colorbar
    cbar = plt.colorbar(im, ax=axes[1], ticks=[0.5, 1.5, 2.5, 3.5])
    cbar.ax.set_yticklabels(class_names)
    
    # 3. 叠加图像
    axes[2].imshow(image)
    overlay = axes[2].imshow(mask, cmap=cmap, norm=norm, alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    plt.show()


# 显示每个类别的单独mask
def visualize_individual_masks(image, all_masks, prompts, save_path=None):
    """
    可视化每个类别的单独mask
    """
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    n_masks = len([m for m in all_masks.values() if m is not None])
    fig, axes = plt.subplots(1, n_masks + 1, figsize=(5*(n_masks+1), 5))
    
    # 原始图像
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    idx = 1
    for i, prompt in enumerate(prompts):
        if all_masks[prompt] is not None:
            mask = all_masks[prompt]
            # 调整尺寸
            if mask.shape != image.shape[:2]:
                mask = Image.fromarray(mask).resize((image.shape[1], image.shape[0]), Image.NEAREST)
                mask = np.array(mask)
            
            axes[idx].imshow(mask, cmap='gray')
            axes[idx].set_title(f'{prompt} mask')
            axes[idx].axis('off')
            idx += 1
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Individual masks saved to: {save_path}")
    
    plt.show()


def batch_visualize_masks(image_dir, mask_dir, save_dir):
    """
    批量可视化图像和对应的mask
    
    Args:
        image_dir (str): 图像文件夹路径
        mask_dir (str): mask文件夹路径  
        save_dir (str): 可视化结果保存路径
    """
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    # 定义类别名称
    class_names = ["background", "vehicle", "people", "road"]
    
    print(f"Processing {len(image_files)} images...")
    
    for image_file in tqdm(image_files):
        # 构建文件路径
        image_path = os.path.join(image_dir, image_file)
        
        # 获取对应的mask文件名（假设为png格式）
        mask_file = os.path.splitext(image_file)[0] + ".png"
        mask_path = os.path.join(mask_dir, mask_file)
        
        # 检查mask文件是否存在
        if not os.path.exists(mask_path):
            print(f"Warning: Mask file {mask_file} not found, skipping...")
            continue
            
        # 加载图像和mask
        try:
            image = Image.open(image_path)
            mask = Image.open(mask_path)
            
            # 构建保存路径
            save_file = os.path.splitext(image_file)[0] + ".png"
            save_path = os.path.join(save_dir, save_file)
            
            # 可视化并保存
            visualize_mask(image, np.array(mask), class_names=class_names, save_path=save_path)
            
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
            continue
    
    print(f"Batch visualization completed. Results saved to: {save_dir}")


def check_mask_in_masks(mask, masks):
    """检查mask是否已存在于masks列表中"""
    for m in masks:
        m_mask = m > 0
        intesection = np.logical_and(mask, m_mask)
        union = np.logical_or(mask, m_mask)
        iou = np.sum(intesection) / np.sum(union)
        if iou > 0.9:
            return True
    
    return False


def compute_track_iou(masks_a, masks_b):
    """Compute IoU between two tracklets across overlapping frames."""
    frame_keys = set(masks_a.keys()) & set(masks_b.keys())
    if not frame_keys:
        return 0.0

    intersection = 0
    union = 0
    for key in frame_keys:
        mask_a = masks_a[key]
        mask_b = masks_b[key]
        mask_a_bool = mask_a > 0
        mask_b_bool = mask_b > 0
        inter = np.logical_and(mask_a_bool, mask_b_bool).sum()
        uni = np.logical_or(mask_a_bool, mask_b_bool).sum()
        intersection += inter
        union += uni

    if union == 0:
        return 0.0
    return intersection / union


def is_duplicate_track(new_masks, existing_tracks, iou_thresh=0.9):
    """Return True if new tracklet is considered duplicate of any existing tracklet."""
    for track in existing_tracks:
        iou = compute_track_iou(new_masks, track["masks"])
        if iou >= iou_thresh:
            return True
    return False


def process_single_frame_masks(root, ckpt_path):
    """
    第一步：使用image模型生成单帧级别的mask（所有类别）
    存储路径：mask_single_frame 和 mask_npy
    """
    print("\n" + "="*80)
    print("STEP 1: Processing single-frame masks for all categories")
    print("="*80 + "\n")
    
    # Load the image model
    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        load_from_HF=False
    )
    processor = Sam3Processor(model)

    # 定义要检测的prompt列表和对应的类别索引
    prompts_config = {
        'vehicle': ['vehicle', 'car', 'truck', 'bus'],
        'people': ['pedestrian', 'people'],
        'road': ['road', 'motorway']
    }
    
    # 定义类别索引
    class_indices = {
        "vehicle": 1,
        "people": 2, 
        "road": 3
    }

    clips = os.listdir(root)
    for clip in clips:
        input_root = os.path.join(root, clip)

        # 修改存储路径：mask -> mask_single_frame
        output_root = os.path.join(input_root, "mask_single_frame")
        os.makedirs(output_root, exist_ok=True)
        # output_npy_root = os.path.join(input_root, "mask_single_frame_npy")
        # os.makedirs(output_npy_root, exist_ok=True)
        input_root = os.path.join(input_root, "camera")

        camera_list = os.listdir(input_root)
        
        for camera_name in camera_list:
            camera_root = os.path.join(input_root, camera_name)
            mask_root = os.path.join(output_root, camera_name)
            os.makedirs(mask_root, exist_ok=True)
            # output_npy_save_path = os.path.join(output_npy_root, camera_name)
            # os.makedirs(output_npy_save_path, exist_ok=True)
            image_list = os.listdir(camera_root)
            count = 0
            
            print(f"Processing camera: {camera_name}")
            
            for image_name in image_list:
                image_path = os.path.join(camera_root, image_name)
                mask_save_name = image_name.split(".")[0] + ".png"
                mask_save_path = os.path.join(mask_root, mask_save_name)
                # mask_npy_save_name = image_name.split(".")[0] + ".npy"
                # mask_npy_save_path = os.path.join(output_npy_save_path, mask_npy_save_name)

                image = Image.open(image_path)

                # Load an image
                image = Image.open(image_path)
                # 设置图像并获取初始推理状态
                inference_state = processor.set_image(image)
                
                # 为每个prompt获取mask
                all_masks = {}
                mod_instance_mask = []
                
                # 处理复合prompt
                for category, sub_prompts in prompts_config.items():
                    print(f"  detecting {category} ...")
                    category_masks = []
                    # 遍历子类别
                    for sub_prompt in sub_prompts:
                        print(f"    detecting sub-category: {sub_prompt}")
                        output = processor.set_text_prompt(state=inference_state, prompt=sub_prompt)
                        
                        # 获取所有检测到的mask
                        masks = output["masks"]
                        if len(masks) > 0:
                            category_masks.extend(masks)

                        # 只保存动态物体
                        if (category == "vehicle" or category == "people"):
                            for mask in masks:
                                mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else np.array(mask)
                                if check_mask_in_masks(mask_np, mod_instance_mask):
                                    print(f"      {sub_prompt} in mod_instance_mask, skip~~~~~~~~~~~~~~~~")
                                    continue
                                instance_mask = np.zeros(mask.shape, dtype=np.uint8)
                                instance_mask[mask_np] = class_indices[category]
                                mod_instance_mask.append(instance_mask.squeeze())
                    
                    # 合并同一类别的所有子类别mask
                    if len(category_masks) > 0:
                        # 如果同一个类别检测到多个mask，将它们合并为一个
                        combined_mask = np.zeros(category_masks[0].shape, dtype=np.uint8)
                        for mask in category_masks:
                            # 将bool类型的mask转换为类别索引
                            mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else np.array(mask)
                            combined_mask[mask_np] = class_indices[category]
                        all_masks[category] = combined_mask.squeeze()
                    else:
                        print(f"    No {category} detected!")
                        all_masks[category] = None

                # 合并所有mask为一张图
                # 获取图像的尺寸
                image_np = np.array(image)
                if len(image_np.shape) == 3:
                    h, w = image_np.shape[:2]
                else:
                    h, w = image_np.shape

                # 创建最终的mask图像
                final_mask = np.zeros((h, w), dtype=np.uint8)

                # 遍历所有类别
                for category in list(prompts_config.keys()) + ["road"]:
                    if all_masks[category] is not None:
                        mask = all_masks[category]
                        # 如果mask尺寸不匹配，调整尺寸
                        if mask.shape != (h, w):
                            mask = Image.fromarray(mask).resize((w, h), Image.NEAREST)
                            mask = np.array(mask)
                        
                        # 将当前类别的mask合并到最终mask中
                        final_mask[mask > 0] = mask[mask > 0]

                # 保存instance 的 mask到npy文件中
                print(f"  Detected {len(mod_instance_mask)} dynamic instances")
                # np.save(mask_npy_save_path, mod_instance_mask)
                # print(f"  Mask saved to: {mask_npy_save_path}")

                # 保存最终的mask
                mask_image = Image.fromarray(final_mask)
                mask_image.save(mask_save_path)
                print(f"  Mask saved to: {mask_save_path}")
                print(f"  Finished {count} image of camera {camera_name}")
                count += 1
    
    # 释放GPU资源
    print("\nReleasing GPU resources from image model...")
    del model
    del processor
    torch.cuda.empty_cache()
    print("GPU resources released.")


def process_tracking_masks(root, ckpt_path):
    """
    第二步：使用video predictor生成带tracking信息的mask（只针对vehicle和people）
    存储路径：mask_dynamic_tracking
    """
    print("\n" + "="*80)
    print("STEP 2: Processing tracking masks for vehicle and people")
    print("="*80 + "\n")
    
    # Build video predictor for multi-frame mask + tracking
    video_predictor = build_sam3_video_predictor(checkpoint_path=ckpt_path)

    # 只处理动态物体
    prompts_config = {
        'vehicle': ['vehicle', 'car', 'truck', 'bus'],
        'people': ['pedestrian', 'people']
    }
    
    # 定义类别索引
    class_indices = {
        "vehicle": 1,
        "people": 2
    }

    clips = os.listdir(root)
    for clip in clips:
        input_root = os.path.join(root, clip)

        # 修改存储路径：mask_tracking/dynamic -> mask_dynamic_tracking
        output_npy_root = os.path.join(input_root, "mask_dynamic_tracking")
        os.makedirs(output_npy_root, exist_ok=True)
        input_root = os.path.join(input_root, "camera")

        camera_list = os.listdir(input_root)
        
        for camera_name in camera_list:
            camera_root = os.path.join(input_root, camera_name)
            output_npy_save_path = os.path.join(output_npy_root, camera_name)
            os.makedirs(output_npy_save_path, exist_ok=True)
            
            # Ensure frames are sorted so frame indices align with file names
            image_list = sorted([f for f in os.listdir(camera_root) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

            if len(image_list) == 0:
                print(f"No images in {camera_root}, skipping")
                continue

            print(f"Processing camera: {camera_name} with {len(image_list)} frames")

            next_global_id = 0
            tracks_registry = {cat: [] for cat in prompts_config}

            for category, sub_prompts in prompts_config.items():
                for sub_prompt in sub_prompts:
                    # Start a dedicated session for this sub-category prompt
                    resp = video_predictor.handle_request({"type": "start_session", "resource_path": camera_root})
                    session_id = resp["session_id"]

                    print(f"  Adding prompt '{sub_prompt}' for category {category}")
                    req = {
                        "type": "add_prompt",
                        "session_id": session_id,
                        "frame_index": 0,
                        "text": sub_prompt,
                    }
                    resp = video_predictor.handle_request(req)
                    outputs = resp.get("outputs", {}) if isinstance(resp, dict) else {}
                    detected_ids = outputs.get("out_obj_ids", None)
                    if detected_ids is None:
                        print(f"    [add_prompt] category={category}, sub_prompt={sub_prompt}, no detections")

                    # Propagate prompts through the video and collect tracklets
                    stream_req = {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": "forward",
                        "start_frame_index": 0,
                        "max_frame_num_to_track": None,
                    }

                    local_tracks = {}  # raw obj id -> masks per frame
                    for item in video_predictor.handle_stream_request(stream_req):
                        frame_idx = item.get("frame_index")
                        outputs = item.get("outputs")
                        if outputs is None:
                            continue

                        obj_ids = outputs.get("out_obj_ids", np.array([], dtype=np.int64))
                        masks = outputs.get("out_binary_masks", np.zeros((0, 1)))

                        for i, obj_id in enumerate(obj_ids):
                            try:
                                mask = masks[i]
                            except Exception:
                                continue

                            if mask.dtype == np.bool_:
                                mask_to_store = (mask.astype(np.uint8) * 255)
                            else:
                                mask_to_store = (mask > 0).astype(np.uint8) * 255

                            raw_id = int(obj_id)
                            if raw_id not in local_tracks:
                                local_tracks[raw_id] = {}
                            local_tracks[raw_id][f"t{frame_idx}"] = mask_to_store

                    # Save each local tracklet with a unique global id
                    for raw_id, masks_dict in local_tracks.items():
                        existing_tracks = tracks_registry.setdefault(category, [])
                        if is_duplicate_track(masks_dict, existing_tracks, iou_thresh=0.5):
                            print(
                                f"    Skipping duplicate track for category={category}, sub_category={sub_prompt}, raw_id={raw_id}"
                            )
                            continue

                        track_data = {
                            "category": category,
                            "sub_category": sub_prompt,
                            "track_id": next_global_id,
                            "masks": masks_dict,
                        }
                        track_filename = f"track_{next_global_id}.npz"
                        track_save_path = os.path.join(output_npy_save_path, track_filename)
                        try:
                            np.savez_compressed(track_save_path, tracklet=track_data)
                            print(f"    Saved tracklet {next_global_id} ({category}/{sub_prompt}) to {track_save_path}")
                        except Exception as e:
                            print(f"    Failed saving tracklet {next_global_id}: {e}")
                        existing_tracks.append({"masks": masks_dict})
                        next_global_id += 1

                    video_predictor.handle_request({"type": "close_session", "session_id": session_id})
    
    # 释放GPU资源
    print("\nReleasing GPU resources from video predictor...")
    del video_predictor
    torch.cuda.empty_cache()
    print("GPU resources released.")


def main(root, ckpt_path):
    """
    主函数：执行完整的处理流程
    1. 先处理单帧级别的mask（所有类别）
    2. 再处理tracking级别的mask（vehicle和people）
    """
    # Step 1: Process single-frame masks for all categories
    process_single_frame_masks(root, ckpt_path)
    
    # 确保GPU资源已清理，等待一下
    print("\nWaiting for GPU memory to be fully released...")
    torch.cuda.synchronize()
    if torch.cuda.is_available():
        print(f"Current GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"Current GPU memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # Step 2: Process tracking masks for vehicle and people
    process_tracking_masks(root, ckpt_path)
    
    print("\n" + "="*80)
    print("All processing completed!")
    print("="*80 + "\n")


if __name__ == "__main__":
    ckpt_path = "/home/robot/Code/SAM3/model/sam3.pt"
    input_root = "/home/robot/data/clip0"
    
    main(input_root, ckpt_path)
