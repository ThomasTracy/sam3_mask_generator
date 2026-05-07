#!/usr/bin/env python3

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


class JpegDumper(Node):

    def __init__(self, save_root, topic_prefix_map, max_workers=4):
        super().__init__('jpeg_dumper')

        self.save_root = Path(save_root)
        self.topic_prefix_map = topic_prefix_map
        self.raw_image_dir = self.save_root / "raw_image"
        self.raw_image_dir.mkdir(parents=True, exist_ok=True)

        # 使用线程池进行并行文件写入
        self.thread_pool = ThreadPoolExecutor(max_workers=max_workers)
        self._workers_shutdown = False

        # 统计信息
        self.write_count = {topic: 0 for topic in topic_prefix_map.keys()}
        self.lock = threading.Lock()

        self.subs = {}

        for topic, prefix in topic_prefix_map.items():
            self.get_logger().info(f"{topic} -> {self.raw_image_dir} (prefix={prefix})")

            # 为每个订阅者创建独立的回调组，避免回调之间相互阻塞
            callback_group = MutuallyExclusiveCallbackGroup()

            sub = self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, t=topic: self.cb(msg, t),
                10,
                callback_group=callback_group,
            )

            self.subs[topic] = sub

    def cb(self, msg, topic):
        """
        回调函数：将文件写入任务提交到线程池
        """
        stamp = msg.header.stamp
        ts = stamp.sec * 1_000_000_000 + stamp.nanosec

        prefix = self.topic_prefix_map[topic]
        filename = f"{prefix}_{ts}.jpg"
        filepath = self.raw_image_dir / filename

        # 将写入任务提交到线程池，非阻塞
        self.thread_pool.submit(self._write_file, filepath, msg.data, topic)

    def _write_file(self, filepath, data, topic):
        """
        实际的文件写入函数，在线程池中执行
        """
        try:
            with open(filepath, "wb") as f:
                f.write(data)

            # 更新统计信息
            with self.lock:
                self.write_count[topic] += 1
                if self.write_count[topic] % 100 == 0:
                    self.get_logger().info(
                        f"{topic}: 已保存 {self.write_count[topic]} 张图片"
                    )
        except Exception as e:
            self.get_logger().error(f"写入文件失败 {filepath}: {e}")

    def shutdown_workers(self):
        """
        清理线程池
        """
        if self._workers_shutdown:
            return
        self.thread_pool.shutdown(wait=True)
        self._workers_shutdown = True

    def __del__(self):
        if hasattr(self, "thread_pool"):
            self.shutdown_workers()


def main():

    #############################
    # ===== 用户配置区域 ===== #
    #############################

    # 保存根目录
    save_root = "/media/robot/date/datasets/RF_DETR/NEW_CLIP/new_clip"

    # topic -> prefix 映射
    # topic_prefix_map = {
    #     "/front_fisheye/image_compressed": "front",
    #     "/left_fisheye/image_compressed": "left",
    #     "/right_fisheye/image_compressed": "right",
    #     "/rear_fisheye/image_compressed": "rear",
    # }
    topic_prefix_map = {
        "/front_camera/image_compressed": "front",
        "/rear_camera/image_compressed": "rear",
    }

    # 线程池大小（建议与topic数量相同或稍大）
    max_workers = 8

    #############################

    rclpy.init()

    node = JpegDumper(save_root, topic_prefix_map, max_workers)

    # 使用多线程执行器，允许回调并行执行
    executor = MultiThreadedExecutor(num_threads=max_workers)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info("接收到中断信号，正在关闭...")
        # 打印最终统计信息
        for topic, count in node.write_count.items():
            node.get_logger().info(f"{topic}: 总共保存 {count} 张图片")
    finally:
        executor.shutdown()
        node.shutdown_workers()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
