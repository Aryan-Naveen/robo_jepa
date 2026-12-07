"""Save one live compressed front-camera frame on the workstation; subscriber only."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import CompressedImage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('joey_offline_capture')
    frames = []
    topic = '/camera_f/color/compressedd'
    node.create_subscription(CompressedImage, topic, frames.append, 1)
    try:
        deadline = time.monotonic() + 30
        while not frames and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.25)
        if not frames:
            raise SystemExit('No compressed frame received within 30 seconds')
        msg = frames[-1]
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or not cv2.imwrite(str(args.output), bgr):
            raise RuntimeError('Could not decode/save the camera frame')
        meta = dict(topic=topic, frame=msg.header.frame_id, sec=msg.header.stamp.sec,
                    nanosec=msg.header.stamp.nanosec, shape=list(bgr.shape))
        args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2))
        print(args.output, meta)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
