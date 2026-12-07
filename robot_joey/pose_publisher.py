"""Publish one example pose after a subscriber connects."""
import time

import rclpy
from geometry_msgs.msg import PoseStamped


def main():
    rclpy.init()
    node = rclpy.create_node('example_pose_publisher')
    publisher = node.create_publisher(PoseStamped, '/robojepa/example/pose', 10)
    try:
        print('Waiting for a subscriber on /robojepa/example/pose ...', flush=True)
        deadline = time.monotonic() + 60
        while publisher.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise SystemExit('No subscriber discovered within 60 seconds.')
            rclpy.spin_once(node, timeout_sec=0.1)

        msg = PoseStamped()
        msg.header.frame_id = 'example_frame'
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.pose.position.x = 0.25
        msg.pose.position.z = 0.50
        msg.pose.orientation.w = 1.0
        publisher.publish(msg)
        if not publisher.wait_for_all_acked(rclpy.duration.Duration(seconds=5)):
            raise SystemExit('Timed out waiting for DDS acknowledgment.')
        print('Published example pose.')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
