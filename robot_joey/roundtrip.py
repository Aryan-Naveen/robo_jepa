#!/usr/bin/env python3
"""Harmless ROS 2 PoseArray round trip; never publishes controller commands."""
import argparse
import time

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.qos import QoSProfile, ReliabilityPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['workstation', 'robot'])
    parser.add_argument('--token', required=True)
    parser.add_argument('--timeout', type=float, default=45)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('robojepa_connectivity_' + args.role)
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    prefix = '/robojepa/connectivity/' + args.token
    outbound, inbound = prefix + '/plan', prefix + '/ack'
    received = set()
    sent_at = {}
    latencies = []
    pub = node.create_publisher(PoseArray, inbound if args.role == 'robot' else outbound, qos)

    def receive(msg):
        seq = msg.header.stamp.sec
        if msg.header.frame_id != args.token or not 1 <= seq <= 10:
            return
        if len(msg.poses) != 8 or any(
            abs(p.position.x - (seq + i / 100)) > 1e-9
            or p.position.y != -0.25 or p.position.z != 0.5
            or p.orientation.w != 1.0
            for i, p in enumerate(msg.poses)
        ):
            raise RuntimeError('Payload mismatch')
        if args.role == 'robot':
            pub.publish(msg)
        elif seq in sent_at and seq not in received:
            latencies.append((time.monotonic() - sent_at[seq]) * 1000)
        received.add(seq)
        print(f'{args.role}: verified sequence {seq}, 8 poses', flush=True)

    sub = node.create_subscription(PoseArray, outbound if args.role == 'robot' else inbound, receive, qos)
    deadline = time.monotonic() + args.timeout
    next_send = 0.0
    completed_at = None
    print(f'READY {args.role} {prefix}', flush=True)
    try:
        while time.monotonic() < deadline:
            now = time.monotonic()
            if args.role == 'workstation' and len(received) < 10 and now >= next_send and pub.get_subscription_count():
                seq = next(i for i in range(1, 11) if i not in received)
                msg = PoseArray()
                msg.header.frame_id = args.token
                msg.header.stamp.sec = seq
                for i in range(8):
                    pose = Pose()
                    pose.position.x = seq + i / 100
                    pose.position.y = -0.25
                    pose.position.z = 0.5
                    pose.orientation.w = 1.0
                    msg.poses.append(pose)
                sent_at.setdefault(seq, now)
                pub.publish(msg)
                next_send = now + 0.5
            rclpy.spin_once(node, timeout_sec=0.05)
            if len(received) == 10:
                if args.role == 'workstation':
                    print(f'PASS: 10/10 payloads round-tripped; RTT ms min={min(latencies):.1f} mean={sum(latencies)/len(latencies):.1f} max={max(latencies):.1f}', flush=True)
                    return
                completed_at = completed_at or time.monotonic()
                if time.monotonic() - completed_at > 3:
                    print('PASS: 10/10 payloads received and echoed', flush=True)
                    return
        raise RuntimeError(f'Timeout: received {len(received)}/10 payloads')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
