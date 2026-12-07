"""Decode Joey's compressed color stream for a workstation RViz Image display."""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image


class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('joey_image_subscriber')
        self.output = self.create_publisher(Image, '/robojepa/joey/image_raw', 1)
        self.create_subscription(
            CompressedImage, '/camera_f/color/compressedd',
            self.on_frame, 1,
        )
        self.get_logger().info('Waiting for compressed color frames from Joey')

    def on_frame(self, msg):
        try:
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            frame = None
        if frame is None:
            self.get_logger().warning('Skipping undecodable frame', throttle_duration_sec=5)
            return

        output = Image()
        output.header = msg.header
        output.height, output.width = frame.shape[:2]
        output.encoding = 'bgr8'
        output.step = output.width * 3
        output.data.frombytes(frame.tobytes())
        self.output.publish(output)
        self.get_logger().info(f'Publishing {output.width}x{output.height} color images', once=True)


def main():
    rclpy.init()
    node = ImageSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
