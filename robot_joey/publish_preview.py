"""Publish one saved model proposal for inspection on the preview-only ROS topic."""
import argparse
import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('proposal', type=Path)
    args = parser.parse_args()
    result = json.loads(args.proposal.read_text())
    # offline_joey_plan records paths relative to its working directory.
    capture = json.loads(Path(result['image']).with_suffix('.json').read_text())
    delta = result['first_delta_m']
    if len(delta) != 3 or not all(map(math.isfinite, delta)) or result['frame'] != 'base_link':
        raise ValueError('Expected a finite XYZ displacement in base_link')
    msg = PoseStamped()
    msg.header.frame_id = 'base_link'
    msg.header.stamp.sec = capture['sec']
    msg.header.stamp.nanosec = capture['nanosec']
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, delta)
    msg.pose.orientation.w = 1.0
    rclpy.init()
    node = rclpy.create_node('joey_preview_publisher')
    try:
        pub = node.create_publisher(PoseStamped, '/robojepa/preview/ee_delta', 1)
        deadline = time.monotonic() + 25
        while pub.get_subscription_count() == 0:
            if time.monotonic() >= deadline:
                raise RuntimeError('Preview subscriber discovery timed out')
            rclpy.spin_once(node, timeout_sec=.1)
        # A remote best-effort echo can be discovered before it sees this writer.
        time.sleep(2)
        pub.publish(msg)
        if not pub.wait_for_all_acked(Duration(seconds=5)):
            raise RuntimeError('DDS acknowledgment timed out')
        print('Published preview', msg)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
