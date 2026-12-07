"""ROS image -> model worker -> proposed Cartesian displacement."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from robot_joey.model_pipe import ArrayStream
import rclpy
from geometry_msgs.msg import Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import Image


def rgb_pixels(msg):
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'unsupported image encoding: {msg.encoding}')
    if not msg.width or not msg.height or msg.step < msg.width * 3:
        raise ValueError('invalid RGB image dimensions or stride')
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    rgb = rows[:, :3 * msg.width].reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(rgb if msg.encoding == 'rgb8' else rgb[:, :, ::-1])


class PlannerNode(Node):
    def __init__(self, worker, frame):
        super().__init__('joey_action_planner')
        self.worker = worker
        self.frame = frame
        self.pub = self.create_publisher(Vector3Stamped, '/robojepa/proposed_ee_delta', 1)
        self.create_subscription(Image, '/robojepa/joey/image_raw', self.on_frame, 1)

    def on_frame(self, msg):
        try:
            rgb = rgb_pixels(msg)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=5)
            return
        # One request at a time. DDS keeps only the latest waiting observation.
        np.save(ArrayStream(self.worker.stdin), rgb, allow_pickle=False)
        self.worker.stdin.flush()
        delta = np.lib.format.read_array(ArrayStream(self.worker.stdout), allow_pickle=False)
        if delta.shape != (3,) or delta.dtype.kind != 'f' or not np.isfinite(delta).all():
            raise ValueError('model must return three finite translation deltas in metres')
        action = Vector3Stamped()
        action.header.stamp = msg.header.stamp
        action.header.frame_id = self.frame
        action.vector.x, action.vector.y, action.vector.z = map(float, delta)
        self.pub.publish(action)
        self.get_logger().info('Published first proposed EE displacement', once=True)


def main():
    import rclpy.utilities
    args = rclpy.utilities.remove_ros_args(sys.argv)[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action-frame', required=True, help='Frame of model delta axes (no TF conversion)')
    parser.add_argument('--model-python', required=True, help='Python executable for the RoboJEPA environment')
    parser.add_argument('--worker-module', default='robot_joey.cem_worker', help='Importable model adapter module')
    parser.add_argument('worker_args', nargs=argparse.REMAINDER, help='After --, options for cem_worker')
    opts = parser.parse_args(args)
    worker_args = opts.worker_args
    if worker_args[:1] == ['--']:
        worker_args = worker_args[1:]
    # Keep the Python 3.12 ROS overlay out of the separate model interpreter.
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    repo = Path(__file__).resolve().parents[1]
    with subprocess.Popen([opts.model_python, '-m', opts.worker_module, *worker_args],
                          cwd=repo, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            if worker.stdout.readline() != b'READY\n':
                raise RuntimeError('model initialization failed; see worker stderr')
            rclpy.init()
            node = PlannerNode(worker, opts.action_frame)
            try:
                node.get_logger().info('Model ready; waiting for raw camera images')
                rclpy.spin(node)
            finally:
                node.destroy_node()
                rclpy.try_shutdown()
        except KeyboardInterrupt:
            pass
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()


if __name__ == '__main__':
    main()
