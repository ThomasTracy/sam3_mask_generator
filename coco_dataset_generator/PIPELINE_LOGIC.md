# COCO Dataset Generator 代码逻辑说明

## 总览

`coco_dataset_generator` 用于把多路相机或已有图片目录转换成 COCO instance segmentation 数据集。主入口是 `run_dataset_pipeline.py`，它读取 `dataset_config.yaml`，对一个或多个 clip 目录依次执行：

1. 调用 SAM3 按文本 prompt 生成实例 mask。
2. 写出 COCO RLE 标注和元数据。
3. 基于标注生成可视化叠加图。

辅助脚本还支持 ROS 压缩图像落盘、多个 clip 标注合并，以及 COCO RLE segmentation 转 polygon。

## 目录约定

单个 clip 目录默认结构如下：

```text
clip_xxx/
  raw_image/
    front_*.jpg
    rear_*.jpg
  _annotations.coco.json
  _metadata.json
  vis/
```

关键配置来自 `dataset_config.yaml`：

- `dataset.image_dir`：单个 clip 路径，或多个 clip 路径列表。
- `dataset.root`：合并多个 clip 时的根目录。
- `dataset.raw_image_dirname`：原图目录名，默认 `raw_image`。
- `dataset.annotation_filename`：COCO 标注文件名，默认 `_annotations.coco.json`。
- `dataset.metadata_filename`：元数据文件名，默认 `_metadata.json`。
- `dataset.vis_dirname`：可视化输出目录名，默认 `vis`。
- `model.ckpt_path`、`model.resolution`、`model.confidence_threshold`：SAM3 模型和推理参数。
- `generator.categories`：类别、类别 id、prompt、类别级置信度阈值。
- `generator.duplicate_iou_threshold`：同类别重复 mask 过滤阈值。
- `generator.duplicate_iou_threshold_ground_road`：`road` 和 `ground` 冲突过滤阈值。
- `generator.dynamic_min_instance_area_by_category`：动态类别最小面积过滤阈值。
- `visualization`：mask 透明度、图例、类别颜色等可视化配置。

## 主流程

入口：`run_dataset_pipeline.py`

1. `load_yaml_config()` 读取配置。
2. `resolve_image_dir_list()` 解析 `dataset.image_dir`：
   - 如果是 YAML list，则逐个处理。
   - 如果是误写成字符串的列表，会按空白或逗号拆分以兼容旧配置。
3. 对每个 `image_dir`：
   - `generate_from_config(..., image_dir_override=image_dir)` 生成 COCO 标注。
   - `visualize_from_config(..., annotation_path_override=annotation_path, image_dir_override=image_dir)` 生成可视化图。

## 生成 COCO 标注

核心文件：`generate_coco_dataset.py`

### 配置解析

`generate_from_config()` 负责把 YAML 配置解析为运行参数：

- 校验 `dataset.image_dir`、`raw_image` 目录和 `model.ckpt_path`。
- 解析类别定义，支持列表形式和字典形式。
- 读取动态类别及其最小面积阈值。
- 调用 `generate_coco_dataset()` 执行实际推理和落盘。

### 单图推理

`infer_image_annotations()` 是单张图的核心逻辑：

1. `processor.set_image(image)` 初始化 SAM3 图像状态。
2. 遍历每个类别和该类别的所有 prompt。
3. 对每个返回 mask：
   - 转成 numpy bool mask。
   - resize 到原图尺寸。
   - 过滤空 mask。
   - 按动态类别面积阈值过滤小实例。
   - 按同类别 IoU 过滤重复实例。
4. 普通类别立即写成 COCO annotation。
5. `road` 和 `ground` 先暂存，最后做特殊合并。

### road / ground 特殊处理

`road` 和 `ground` 属于大面积背景类，生成逻辑和普通实例不同：

- 同类别内部先收集所有 mask。
- `ground` 会和 `road` 做交叠过滤：如果普通 IoU、ground 内部覆盖比例、road 内部覆盖比例任一超过阈值，则丢弃该 ground mask。
- 过滤后分别把 `road`、`ground` 类内所有 mask merge 成单个实例。
- 最终每张图每个特殊类别最多输出一个 annotation。

### 输出文件

`generate_coco_dataset()` 输出：

- `_annotations.coco.json`：COCO instance segmentation 标注，segmentation 使用 compressed RLE。
- `_metadata.json`：clip 名、图像数量、各类别实例数量。

## 可视化

核心文件：`visualize_coco_dataset.py`

`visualize_from_config()` 读取 COCO 标注和配置后调用 `visualize_batch()`：

1. 建立 image、annotation、category 索引。
2. 为每个类别解析颜色：配置优先，默认色板兜底。
3. 对每张图：
   - 根据 COCO `file_name` 找到原图。
   - 解码 RLE mask。
   - 按面积从大到小叠加颜色层。
   - 按 `alpha` 和原图混合。
   - 可选生成右侧 legend。
4. 输出到 `vis/`。

当 `dynamic_instance_coloring_enabled=true` 时，动态类别会按实例 id 生成稳定颜色；否则按类别颜色显示。

## 多 clip 合并

核心文件：`merge_clip_annotations.py`

`run_merge()` 使用 `dataset.root` 作为根目录，遍历其下所有子目录：

1. 找到每个 clip 的 `_annotations.coco.json`。
2. 重新分配连续的 image id 和 annotation id。
3. 将 `file_name` 改写为 `clip_dir_name/raw_image/xxx.jpg`，方便合并后从根目录定位图片。
4. 合并 `_metadata.json` 中的图像数量和类别实例计数。
5. 在 `dataset.root` 下写出合并后的 `_annotations.coco.json` 和 `_metadata.json`。

## RLE 转 Polygon

核心文件：`convert_coco_segmentation_to_polygon.py`

`convert_coco_rle_to_polygon()` 用于把 COCO RLE segmentation 转成 polygon：

1. 根据 image id 找到图像尺寸。
2. 解码 RLE 得到二值 mask。
3. 使用 OpenCV `findContours()` 提取外轮廓。
4. 没有有效轮廓时退化为 bbox polygon。
5. 写出新的 COCO JSON。

## ROS 图像落盘

核心文件：`parse_cam_topic.py`

`JpegDumper` 订阅 `sensor_msgs/CompressedImage`：

- 每个 topic 对应一个文件名前缀。
- 图片按 `prefix_timestamp.jpg` 写入 `save_root/raw_image/`。
- 使用 `MultiThreadedExecutor` 处理订阅回调。
- 使用线程池异步写文件，避免文件 IO 阻塞 ROS 回调。

## 公共工具模块

核心文件：`coco_utils.py`

该模块集中管理跨脚本复用逻辑：

- YAML 配置加载。
- JSON 读写。
- 图片后缀过滤和图片列表排序。
- 单 clip / 多 clip `image_dir` 解析。
- 动态类别默认值。
- RGB 三元组解析。

这样配置和文件 IO 的边界集中在一个地方，生成、可视化、合并脚本只保留各自的业务逻辑。

## 常用运行方式

从仓库根目录运行完整单/多 clip 生成与可视化：

```bash
python coco_dataset_generator/run_dataset_pipeline.py
```

只生成 COCO 标注：

```bash
python coco_dataset_generator/generate_coco_dataset.py
```

只生成可视化：

```bash
python coco_dataset_generator/visualize_coco_dataset.py
```

合并多个 clip：

```bash
python coco_dataset_generator/merge_clip_annotations.py
```

RLE 转 polygon：

```bash
python coco_dataset_generator/convert_coco_segmentation_to_polygon.py
```
