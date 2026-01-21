import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import colors
import cv2
from tqdm import tqdm


def create_color_map():
    """
    创建类别颜色映射
    0: background - 透明/黑色
    1: vehicle - 红色
    2: people - 黄色 
    3: road - 浅蓝色
    """
    # RGB颜色定义
    color_map = {
        0: [0, 0, 0],        # background - 黑色
        1: [255, 0, 0],      # vehicle - 红色
        2: [255, 255, 0],    # people - 黄色
        3: [135, 206, 235]   # road - 浅蓝色
    }
    return color_map


def mask_to_color(mask, color_map, alpha=0.5):
    """
    将mask转换为彩色透明图像
    
    Args:
        mask: numpy array, 类别mask
        color_map: 颜色映射字典
        alpha: 透明度
    
    Returns:
        colored_mask: RGBA格式的彩色mask
    """
    h, w = mask.shape
    colored_mask = np.zeros((h, w, 4), dtype=np.uint8)  # RGBA
    
    for class_id, color in color_map.items():
        if class_id == 0:  # 背景保持透明
            continue
        class_pixels = (mask == class_id)
        colored_mask[class_pixels, :3] = color  # RGB
        colored_mask[class_pixels, 3] = int(255 * alpha)  # Alpha通道
    
    return colored_mask


def visualize_single_frame_mask(image_path, mask_path, save_path=None, alpha=0.5, show_plot=True):
    """
    可视化单张图片的mask - 只保存overlay图片
    
    Args:
        image_path: 原图路径
        mask_path: mask路径
        save_path: 保存路径
        alpha: mask透明度
        show_plot: 是否显示图片
    """
    # 加载图像和mask
    image = Image.open(image_path).convert('RGB')
    mask = Image.open(mask_path).convert('L')  # 转为灰度图
    
    # 转为numpy数组
    image_np = np.array(image)
    mask_np = np.array(mask)
    
    # 创建颜色映射
    color_map = create_color_map()
    
    # 将mask转换为彩色
    colored_mask = mask_to_color(mask_np, color_map, alpha=alpha)
    
    # 创建叠加图像
    image_pil = Image.fromarray(image_np).convert('RGBA')
    mask_pil = Image.fromarray(colored_mask, 'RGBA')
    overlay = Image.alpha_composite(image_pil, mask_pil)
    
    # 直接保存overlay图片，不需要matplotlib拼接
    if save_path:
        overlay_rgb = overlay.convert('RGB')  # 转换为RGB格式保存
        overlay_rgb.save(save_path, 'PNG', quality=95)
        print(f"Overlay saved to: {save_path}")
    
    # 如果需要显示
    if show_plot:
        plt.figure(figsize=(12, 8))
        plt.imshow(np.array(overlay))
        plt.title(f'Segmentation Overlay (α={alpha})', fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        plt.close('all')  # 确保关闭所有matplotlib图形
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def batch_visualize_single_frame_masks(data_root, clip_name, camera_name=None, save_dir=None, alpha=0.5):
    """
    批量可视化单帧mask
    
    Args:
        data_root: 数据根目录
        clip_name: 片段名称
        camera_name: 相机名称，如果为None则处理所有相机
        save_dir: 保存目录
        alpha: 透明度
    """
    clip_path = os.path.join(data_root, clip_name)
    image_root = os.path.join(clip_path, "camera")
    mask_root = os.path.join(clip_path, "mask_single_frame")
    
    if not os.path.exists(image_root) or not os.path.exists(mask_root):
        print(f"Error: Image or mask directory not found for clip {clip_name}")
        return
    
    # 获取相机列表
    if camera_name:
        camera_list = [camera_name] if camera_name in os.listdir(image_root) else []
    else:
        camera_list = os.listdir(image_root)
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    print(f"Processing clip: {clip_name}")
    
    for camera in camera_list:
        camera_image_path = os.path.join(image_root, camera)
        camera_mask_path = os.path.join(mask_root, camera)
        
        if not os.path.exists(camera_image_path) or not os.path.exists(camera_mask_path):
            print(f"Warning: Image or mask path not found for camera {camera}")
            continue
        
        # 获取图像文件列表
        image_files = sorted([f for f in os.listdir(camera_image_path) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"  Processing camera {camera}: {len(image_files)} images")
        
        for image_file in tqdm(image_files, desc=f"Camera {camera}"):
            # 构建文件路径
            image_path = os.path.join(camera_image_path, image_file)
            mask_file = os.path.splitext(image_file)[0] + '.png'
            mask_path = os.path.join(camera_mask_path, mask_file)
            
            if not os.path.exists(mask_path):
                print(f"    Warning: Mask not found for {image_file}")
                continue
            
            # 构建保存路径
            if save_dir:
                save_file = f"{clip_name}_{camera}_{os.path.splitext(image_file)[0]}_visualization.png"
                save_path = os.path.join(save_dir, save_file)
                show_plot = False
            else:
                save_path = None
                show_plot = True
            
            try:
                visualize_single_frame_mask(
                    image_path=image_path,
                    mask_path=mask_path,
                    save_path=save_path,
                    alpha=alpha,
                    show_plot=show_plot
                )
            except Exception as e:
                print(f"    Error processing {image_file}: {e}")
    
    if save_dir:
        print(f"Batch visualization completed. Results saved to: {save_dir}")


def visualize_tracking_masks_on_frame(image_path, tracking_dir, frame_index, save_path=None, alpha=0.5, show_plot=True):
    """
    在指定帧上可视化所有tracking mask
    
    Args:
        image_path: 原图路径
        tracking_dir: tracking mask目录路径
        frame_index: 帧索引
        save_path: 保存路径
        alpha: 透明度
        show_plot: 是否显示
    """
    # 加载原图
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    h, w = image_np.shape[:2]
    
    # 创建综合mask
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    
    # 颜色映射
    color_map = create_color_map()
    
    # 遍历所有tracking文件
    tracking_files = [f for f in os.listdir(tracking_dir) if f.endswith('.npz')]
    
    print(f"Found {len(tracking_files)} tracking files")
    
    for track_file in tracking_files:
        track_path = os.path.join(tracking_dir, track_file)
        
        try:
            # 加载tracking数据
            data = np.load(track_path, allow_pickle=True)
            tracklet = data['tracklet'].item()
            
            category = tracklet['category']
            masks = tracklet['masks']
            
            # 获取指定帧的mask
            frame_key = f't{frame_index}'
            if frame_key in masks:
                mask = masks[frame_key]
                
                # 调整mask尺寸
                if mask.shape != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
                
                # 将mask添加到综合mask中
                class_id = 1 if category == 'vehicle' else 2  # vehicle=1, people=2
                combined_mask[mask > 0] = class_id
                
        except Exception as e:
            print(f"Error processing {track_file}: {e}")
            continue
    
    # 如果没有检测到任何mask
    if np.all(combined_mask == 0):
        print("No tracking masks found for this frame")
        combined_mask = np.zeros((h, w), dtype=np.uint8)
    
    # 可视化
    colored_mask = mask_to_color(combined_mask, color_map, alpha=alpha)
    
    # 创建叠加图像
    image_pil = Image.fromarray(image_np).convert('RGBA')
    mask_pil = Image.fromarray(colored_mask, 'RGBA')
    overlay = Image.alpha_composite(image_pil, mask_pil)
    
    # 直接保存overlay图片，不需要matplotlib拼接
    if save_path:
        overlay_rgb = overlay.convert('RGB')  # 转换为RGB格式保存
        overlay_rgb.save(save_path, 'PNG', quality=95)
        print(f"Tracking overlay saved to: {save_path}")
    
    # 如果需要显示
    if show_plot:
        plt.figure(figsize=(12, 8))
        plt.imshow(np.array(overlay))
        plt.title(f'Tracking Overlay (Frame {frame_index}, α={alpha})', fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        plt.close('all')  # 确保关闭所有matplotlib图形


def main(data_root="/home/robot/data", save_dir="./visualizations", alpha=0.5):
    """
    主函数：自动可视化所有clip的mask
    
    Args:
        data_root: 数据根目录
        save_dir: 可视化结果保存目录
        alpha: mask透明度
    """
    print("SAM3 Mask Visualization Tool")
    print("=" * 50)
    print(f"Data root: {data_root}")
    print(f"Save directory: {save_dir}")
    print(f"Alpha: {alpha}")
    print()
    
    # 检查数据根目录是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data root directory '{data_root}' does not exist!")
        return
    
    # 获取所有clip
    all_items = os.listdir(data_root)
    clip_list = []
    
    for item in all_items:
        item_path = os.path.join(data_root, item)
        if os.path.isdir(item_path):
            # 检查是否包含camera目录
            camera_path = os.path.join(item_path, "camera")
            if os.path.exists(camera_path):
                clip_list.append(item)
    
    if not clip_list:
        print(f"No valid clips found in '{data_root}'")
        print("Expected directory structure: {data_root}/{clip_name}/camera/")
        return
    
    print(f"Found {len(clip_list)} clips: {clip_list}")
    print()
    
    # 创建总保存目录
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # 处理每个clip
    total_processed = 0
    for i, clip_name in enumerate(clip_list, 1):
        print(f"Processing clip {i}/{len(clip_list)}: {clip_name}")
        print("-" * 40)
        
        # 为每个clip创建单独的保存目录
        if save_dir:
            clip_save_dir = os.path.join(save_dir, clip_name)
            os.makedirs(clip_save_dir, exist_ok=True)
        else:
            clip_save_dir = None
        
        try:
            batch_visualize_single_frame_masks(
                data_root=data_root,
                clip_name=clip_name,
                camera_name=None,  # 处理所有相机
                save_dir=clip_save_dir,
                alpha=alpha
            )
            total_processed += 1
            print(f"✓ Completed clip: {clip_name}")
        except Exception as e:
            print(f"✗ Error processing clip {clip_name}: {e}")
        
        print()
    
    print("=" * 50)
    print(f"Visualization completed!")
    print(f"Successfully processed: {total_processed}/{len(clip_list)} clips")
    if save_dir:
        print(f"Results saved to: {save_dir}")
    print("=" * 50)


if __name__ == "__main__":
    # 默认配置参数
    data_root = "/home/robot/data/vis_all"  # 数据根目录
    save_dir = "/home/robot/data/vis_all_result/mask"   # 保存目录
    alpha = 0.5                     # 透明度
    
    # 运行主程序
    main(data_root=data_root, save_dir=save_dir, alpha=alpha)
