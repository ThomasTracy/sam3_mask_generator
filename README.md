# SAM3 Mask 生成与可视化工具

本文档介绍了基于 SAM3 的语义分割 Mask 生成和可视化工具的使用方法。

## 依赖项目

本工具基于 [SAM3 项目](https://github.com/facebookresearch/sam3) 开发。关于 SAM3 的安装和配置，请参考原项目仓库。

## 文件说明

### 1. mask_generator_full.py

完整的 Mask 生成工具，支持单帧检测和跨帧追踪两种模式。

#### 功能概述

该脚本实现了两步式的语义分割流程：

**第一步：单帧级别检测**
- 使用 SAM3 图像模型对每一帧进行独立的语义分割
- 检测类别：vehicle（车辆）、people（行人）、road（道路）
- 输出：单帧分割 Mask（PNG 格式）

**第二步：跨帧追踪**
- 使用 SAM3 视频预测器对动态物体进行跨帧追踪
- 追踪类别：vehicle 和 people
- 输出：带追踪 ID 的轨迹文件（NPZ 格式）

#### 类别定义

```python
# 类别索引映射
0: background  # 背景
1: vehicle     # 车辆（包括 car, truck, bus）
2: people      # 行人（包括 pedestrian）
3: road        # 道路（包括 motorway）
```

#### 输出目录结构

```
data/
└── clip0/
    ├── camera/
    │   └── cam_01/
    │       ├── 000000.jpg
    │       ├── 000001.jpg
    │       └── ...
    ├── mask_single_frame/      # 单帧检测结果
    │   └── cam_01/
    │       ├── 000000.png      # 单帧分割mask，像素值为类别索引（0-3）
    │       ├── 000001.png
    │       └── ...
    └── mask_dynamic_tracking/   # 追踪结果（仅动态物体：vehicle和people）
        └── cam_01/
            ├── track_0.npz     # 第一个追踪对象的完整轨迹
            ├── track_1.npz     # 第二个追踪对象的完整轨迹
            └── ...
```

#### 追踪文件格式（NPZ）

每个 `track_*.npz` 文件包含一个 tracklet 字典，结构如下：

```python
tracklet = {
    'category': 'vehicle',          # 类别：'vehicle' 或 'people'
    'sub_category': 'car',          # 子类别：'car', 'truck', 'bus', 'pedestrian' 等
    'track_id': 0,                  # 全局唯一追踪ID
    'masks': {                      # 该对象在各帧的mask字典
        't0': mask_array,           # 第0帧的mask (H, W)，值为0或255
        't1': mask_array,           # 第1帧的mask
        't5': mask_array,           # 第5帧的mask（注意：可能不连续）
        ...
    }
}
```

**读取示例：**

```python
import numpy as np

# 加载追踪数据
data = np.load('track_0.npz', allow_pickle=True)
tracklet = data['tracklet'].item()

# 访问信息
print(f"类别: {tracklet['category']}")
print(f"追踪ID: {tracklet['track_id']}")
print(f"包含帧数: {len(tracklet['masks'])}")

# 获取特定帧的mask
frame_idx = 5
frame_key = f't{frame_idx}'
if frame_key in tracklet['masks']:
    mask = tracklet['masks'][frame_key]
    print(f"第{frame_idx}帧mask形状: {mask.shape}")
```

#### 使用方法

```python
from mask_generator_full import main

# 配置参数
ckpt_path = "/path/to/sam3.pt"      # SAM3 模型权重路径
input_root = "/path/to/data/clip0"  # 输入数据根目录

# 运行完整流程
main(input_root, ckpt_path)
```

#### 主要函数

##### 单帧检测函数

```python
process_single_frame_masks(root, ckpt_path)
```
- 对视频序列中的每一帧进行独立检测
- 自动处理多个 prompt（如 vehicle, car, truck 等）
- 合并同类别的多个子类别检测结果
- 输出合并后的分类 Mask

##### 追踪函数

```python
process_tracking_masks(root, ckpt_path)
```
- 基于视频序列进行跨帧目标追踪
- 为每个追踪对象分配唯一的 track_id
- 自动去除重复轨迹（基于 IoU 阈值）
- 保存每个轨迹的完整时序 Mask 信息

##### 辅助函数

- `check_mask_in_masks()`: 检查 Mask 重复
- `compute_track_iou()`: 计算轨迹间的 IoU
- `is_duplicate_track()`: 判断是否为重复轨迹
- `visualize_mask()`: 可视化单张图片的分割结果
- `batch_visualize_masks()`: 批量可视化

#### 配置参数

```python
# Prompt 配置
prompts_config = {
    'vehicle': ['vehicle', 'car', 'truck', 'bus'],
    'people': ['pedestrian', 'people'],
    'road': ['road', 'motorway']
}

# 重复检测阈值
iou_thresh = 0.9  # 单帧检测中的 IoU 阈值
iou_thresh = 0.5  # 追踪中的 IoU 阈值
```

---

### 2. vis_full.py

全自动的 Mask 可视化工具，支持批量处理多个视频片段。

#### 功能特性

- **自动批量处理**：自动发现并处理数据目录中的所有视频片段
- **彩色叠加可视化**：将分割 Mask 以半透明彩色叠加到原图上
- **支持多相机**：自动处理每个片段下的所有相机视角
- **进度显示**：使用 tqdm 显示处理进度

#### 颜色映射

```python
0: background -> 黑色 (0, 0, 0)
1: vehicle   -> 红色 (255, 0, 0)
2: people    -> 黄色 (255, 255, 0)
3: road      -> 浅蓝色 (135, 206, 235)
```

#### 使用方法

##### 方式一：直接运行脚本

```bash
python vis_full.py
```

修改脚本末尾的参数：

```python
if __name__ == "__main__":
    data_root = "/home/robot/data/vis_all"          # 数据根目录
    save_dir = "/home/robot/data/vis_all_result/mask"  # 保存目录
    alpha = 0.5                                     # 透明度
    
    main(data_root=data_root, save_dir=save_dir, alpha=alpha)
```

##### 方式二：作为模块导入

```python
from vis_full import main

main(
    data_root="/path/to/data",
    save_dir="/path/to/output",
    alpha=0.5
)
```

#### 主要函数

##### 主处理函数

```python
main(data_root, save_dir, alpha=0.5)
```
- 自动发现所有有效的视频片段
- 批量处理所有相机的所有帧
- 生成可视化结果并保存

**参数说明：**
- `data_root`: 数据根目录，包含多个 clip
- `save_dir`: 可视化结果保存目录
- `alpha`: Mask 透明度 (0.0-1.0)

##### 批量可视化函数

```python
batch_visualize_single_frame_masks(
    data_root, 
    clip_name, 
    camera_name=None, 
    save_dir=None, 
    alpha=0.5
)
```
- 批量处理指定片段的所有帧
- 可选择处理特定相机或所有相机
- 自动匹配图像和 Mask 文件

##### 单帧可视化函数

```python
visualize_single_frame_mask(
    image_path, 
    mask_path, 
    save_path=None, 
    alpha=0.5, 
    show_plot=True
)
```
- 将单张图像与其 Mask 进行叠加可视化
- 支持保存和显示两种模式

##### 追踪可视化函数

```python
visualize_tracking_masks_on_frame(
    image_path, 
    tracking_dir, 
    frame_index, 
    save_path=None, 
    alpha=0.5, 
    show_plot=True
)
```
- 可视化指定帧上的所有追踪 Mask
- 从 NPZ 文件中加载追踪数据
- 将多个追踪对象的 Mask 合并到一帧

#### 输出示例

可视化结果文件命名格式：
```
{clip_name}_{camera_name}_{frame_number}_visualization.png
```

例如：
```
clip0_cam_01_000000_visualization.png
clip0_cam_01_000001_visualization.png
```

#### 目录结构要求

```
data_root/
├── clip0/
│   ├── camera/
│   │   ├── cam_01/
│   │   │   ├── 000000.jpg
│   │   │   └── ...
│   │   └── cam_02/
│   │       └── ...
│   └── mask_single_frame/
│       ├── cam_01/
│       │   ├── 000000.png
│       │   └── ...
│       └── cam_02/
│           └── ...
└── clip1/
    └── ...
```

## 完整工作流程

### 1. 生成 Mask

```bash
python mask_generator_full.py
```

这将执行：
1. 单帧检测（所有类别）→ 输出到 `mask_single_frame/`
2. 跨帧追踪（动态物体）→ 输出到 `mask_dynamic_tracking/`

### 2. 可视化结果

```bash
python vis_full.py
```

这将：
1. 自动发现所有视频片段
2. 为每帧生成彩色叠加可视化
3. 保存结果到指定目录

## 性能优化

### GPU 资源管理

脚本自动处理 GPU 资源释放：

```python
# 在两个处理步骤之间
del model
del processor
torch.cuda.empty_cache()
torch.cuda.synchronize()
```

### 内存优化

- 使用 `np.savez_compressed()` 压缩保存追踪数据
- 批量处理时关闭 matplotlib 显示以节省内存
- 单帧独立处理，避免累积内存占用

## 注意事项

1. **模型权重**：确保 SAM3 模型权重文件 `sam3.pt` 可访问
2. **目录结构**：严格遵循 `{clip}/camera/{camera_name}/` 结构
3. **GPU 要求**：建议使用具有足够显存的 GPU（≥16GB）
4. **Python 版本**：建议使用 Python 3.8+
5. **依赖库**：
   ```bash
   pip install torch numpy pillow matplotlib opencv-python tqdm
   ```

## 故障排除

### 问题 1: GPU 内存不足

**解决方案：**
- 减小批处理大小
- 处理较小的视频片段
- 在两个步骤之间手动清理 GPU 缓存

### 问题 2: Mask 文件未找到

**解决方案：**
- 检查目录结构是否正确
- 确认 `mask_single_frame/` 目录已生成
- 验证图像和 Mask 文件名是否匹配

### 问题 3: 可视化结果不显示

**解决方案：**
- 检查 `save_dir` 路径是否正确
- 确认有写入权限
- 验证 `show_plot=False` 设置（批处理模式）

## 扩展和自定义

### 添加新类别

在 `mask_generator_full.py` 中修改：

```python
prompts_config = {
    'vehicle': ['vehicle', 'car', 'truck', 'bus'],
    'people': ['pedestrian', 'people'],
    'road': ['road', 'motorway'],
    'new_class': ['prompt1', 'prompt2']  # 新增类别
}

class_indices = {
    "vehicle": 1,
    "people": 2,
    "road": 3,
    "new_class": 4  # 新增索引
}
```

在 `vis_full.py` 中更新颜色映射：

```python
color_map = {
    0: [0, 0, 0],        # background
    1: [255, 0, 0],      # vehicle
    2: [255, 255, 0],    # people
    3: [135, 206, 235],  # road
    4: [255, 0, 255]     # new_class
}
```
