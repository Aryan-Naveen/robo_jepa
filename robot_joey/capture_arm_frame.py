"""Capture a front image with nearby, bracketing right-arm feedback (subscriber only)."""
import argparse
from collections import deque
import json
import sys
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CompressedImage, JointState


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wait-for-streams', action='store_true',
                        help='Keep subscriptions open on timeout and wait for a fresh matching observation')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('joey_paired_capture')
    images, poses, joints = deque(maxlen=10), deque(maxlen=1024), deque(maxlen=1024)
    topic = '/camera_f/color/compressedd'
    node.create_subscription(CompressedImage, topic, lambda msg: images.append(msg), 1)
    node.create_subscription(PoseStamped, '/nero_right/puppet/tcp_pose', lambda msg: poses.append(msg), qos_profile_sensor_data)
    node.create_subscription(JointState, '/nero_right/puppet/joint_states', lambda msg: joints.append(msg), qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 40
        while True:
            if time.monotonic() >= deadline:
                status = (f'No match within 20 ms in the last 40 s: buffered images={len(images)}, '
                          f'TCP={len(poses)}, joints={len(joints)}')
                if not args.wait_for_streams:
                    raise SystemExit(status)
                print(f'{status}. Waiting for fresh data for {args.output}; Ctrl-C to stop.',
                      file=sys.stderr, flush=True)
                for buf in (images, poses, joints):
                    buf.clear()
                deadline = time.monotonic() + 40
            rclpy.spin_once(node, timeout_sec=.05)
            for image in reversed(images):
                t = stamp(image)
                if not all(buf and stamp(buf[0]) <= t <= stamp(buf[-1]) for buf in (poses, joints)):
                    continue
                pose, joint = [min(buf, key=lambda m: abs(stamp(m)-t)) for buf in (poses, joints)]
                offsets = [(stamp(m)-t)/1e6 for m in (pose,joint)]
                if max(map(abs, offsets)) > 20:
                    continue
                p, q = pose.pose.position, pose.pose.orientation
                angles = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')
                width = joint.position[joint.name.index('gripper_joint1')]
                bgr = cv2.imdecode(np.frombuffer(image.data, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None or not cv2.imwrite(str(args.output), bgr):
                    raise ValueError('Could not save frame')
                meta = dict(topic=topic, frame=image.header.frame_id, sec=image.header.stamp.sec,
                            nanosec=image.header.stamp.nanosec, tcp_offset_ms=offsets[0],
                            joint_offset_ms=offsets[1], gripper_width_m=width, tcp_frame=pose.header.frame_id,
                            state=[p.x,p.y,p.z,*angles,1.0], closedness_source='constant 1.0 demo convention')
                args.output.with_suffix('.json').write_text(json.dumps(meta,indent=2))
                print(meta)
                return
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
