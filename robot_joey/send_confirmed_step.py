"""Send one bounded proposal only to a single controller in the requested mode."""
import argparse
import json
import math
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.srv import GetParameters
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--automatic", action="store_true")
    args = parser.parse_args()
    d = args.directory
    obs = json.loads((d/'current.json').read_text())
    delta = json.loads((d/'proposal.json').read_text())['first_delta_m']
    if len(delta) != 3 or not 0 < math.hypot(*delta) <= .020001:
        raise ValueError('Expected a bounded nonzero translation')
    rclpy.init()
    n = rclpy.create_node('joey_confirmed_loop')
    try:
        poses = []
        n.create_subscription(PoseStamped, '/nero_right/puppet/tcp_pose', poses.append, qos_profile_sensor_data)
        pub = n.create_publisher(PoseStamped, '/nero_right/ee_delta', 1)
        client = n.create_client(GetParameters, '/nero_right/ee_delta_planner/get_parameters')
        if not client.wait_for_service(timeout_sec=8):
            raise RuntimeError('Planner parameter service unavailable')
        future = client.call_async(GetParameters.Request(names=['require_confirmation']))
        rclpy.spin_until_future_complete(n, future, timeout_sec=8)
        values = future.result().values if future.done() and future.result() else []
        if len(values) != 1 or values[0].type != 1 or values[0].bool_value != (not args.automatic):
            raise RuntimeError('Controller confirmation parameter does not match the requested mode')
        deadline = time.monotonic()+8
        poses.clear()
        while time.monotonic()<deadline:
            rclpy.spin_once(n, timeout_sec=.1)
            if poses and pub.get_subscription_count()==1:
                break
        if not poses or pub.get_subscription_count()!=1 or n.count_publishers('/nero_right/ee_delta')!=1 or n.count_publishers('/nero_right/ee_delta_chunk'):
            raise RuntimeError('Missing feedback or competing command endpoints')
        pose=poses[-1].pose
        xyz=[pose.position.x,pose.position.y,pose.position.z]
        q=pose.orientation
        angle=(Rotation.from_quat([q.x,q.y,q.z,q.w])*Rotation.from_euler('xyz',obs['state'][3:6]).inv()).magnitude()
        if math.dist(xyz,obs['state'][:3])>.004 or angle>.04:
            raise RuntimeError('Arm moved during inference; stopping before submission')
        msg=PoseStamped()
        msg.header.frame_id='base_link'
        msg.header.stamp.sec=obs['sec']
        msg.header.stamp.nanosec=obs['nanosec']
        msg.pose.position.x,msg.pose.position.y,msg.pose.position.z=delta
        msg.pose.orientation.w=1.
        pub.publish(msg)
        if not pub.wait_for_all_acked(Duration(seconds=5)):
            raise RuntimeError('Delivery uncertain; inspect Joey, do not retry automatically')
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__=='__main__':
    main()
