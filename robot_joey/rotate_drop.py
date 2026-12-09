"""Run on Joey. Rotate right joint 6 relative to live feedback, verify, then release."""
import math
import time
import xml.etree.ElementTree as ET

import rclpy
from action_msgs.msg import GoalStatus
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


JOINTS = [f'joint{i}' for i in range(1, 8)]
TOLERANCE = math.radians(1)


def rotation_goal(current, description):
    limit = ET.fromstring(description).find("./joint[@name='joint6']/limit")
    if limit is None:
        raise SystemExit('Missing joint6 limits in MoveIt robot_description; release skipped.')
    lower, upper = (float(limit.attrib[key]) for key in ('lower', 'upper'))
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise SystemExit('Invalid joint6 limits; release skipped.')
    target = current.copy()
    target[5] = max(lower, current[5] - math.radians(20))
    if target[5] > upper:
        raise SystemExit("Joint 6 target exceeds its upper limit; release skipped.")
    goal = MoveGroup.Goal()
    request = goal.request
    request.group_name = 'arm'
    request.start_state.is_diff = True
    request.allowed_planning_time = 5.0
    request.num_planning_attempts = 3
    # Halving trajectory time doubles velocity and quadruples acceleration.
    request.max_velocity_scaling_factor = 0.2
    request.max_acceleration_scaling_factor = 0.4
    constraints = Constraints()
    for name, position in zip(JOINTS, target):
        constraints.joint_constraints.append(JointConstraint(
            joint_name=name, position=position, tolerance_above=TOLERANCE,
            tolerance_below=min(TOLERANCE, position - lower) if name == "joint6" else TOLERANCE, weight=1.0))
    request.goal_constraints = [constraints]
    goal.planning_options.planning_scene_diff.is_diff = True
    goal.planning_options.planning_scene_diff.robot_state.is_diff = True
    return goal, target


def check_command_subscribers(node, pub):
    endpoints = node.get_subscriptions_info_by_topic(pub.topic_name)
    names = [f"{ep.node_namespace.rstrip('/')}/{ep.node_name}" for ep in endpoints]
    driver = '/nero_right_ctrl_node'
    if (names.count(driver) != 1 or any(name not in (driver, '/rosbag2_recorder') for name in names)
            or pub.get_subscription_count() != len(names)):
        raise RuntimeError(f'Expected one matched right-arm driver plus optional recorder; saw {names}')


def main():
    rclpy.init()
    node = rclpy.create_node('joey_rotate_drop')
    samples = []
    def feedback(msg):
        if all(name in msg.name for name in JOINTS):
            positions = [msg.position[msg.name.index(name)] for name in JOINTS]
            if all(map(math.isfinite, positions)):
                samples[:] = [positions]

    def read_positions():
        samples.clear()
        end = time.monotonic() + 5
        while not samples and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not samples:
            raise RuntimeError('Right-arm feedback timed out')
        return samples[0]

    def result(future, timeout):
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done():
            raise RuntimeError('MoveIt response timed out; inspect Joey before retrying')
        return future.result()

    try:
        node.create_subscription(JointState, '/nero_right/puppet/joint_states', feedback, qos_profile_sensor_data)
        pub = node.create_publisher(JointState, '/nero_right/control/joint_states', 1)
        client = ActionClient(node, MoveGroup, '/nero_right/move_action')
        if not client.wait_for_server(timeout_sec=5):
            raise RuntimeError('Right-arm MoveIt action unavailable')
        params = node.create_client(GetParameters, '/nero_right/move_group/get_parameters')
        if not params.wait_for_service(timeout_sec=5):
            raise RuntimeError('MoveIt parameters unavailable')
        description = result(params.call_async(GetParameters.Request(names=['robot_description'])), 5)
        current = read_positions()
        goal, target = rotation_goal(current, description.values[0].string_value)
        print(f'Right joint 6: {math.degrees(current[5]):.1f} -> {math.degrees(target[5]):.1f} degrees', flush=True)
        check_command_subscribers(node, pub)
        handle = result(client.send_goal_async(goal), 8)
        if not handle.accepted:
            raise RuntimeError('MoveIt rejected rotation')
        reply = result(handle.get_result_async(), 45)
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'Rotation failed (MoveIt code {reply.result.error_code.val})')
        actual = read_positions()
        if any(abs(a-b) > TOLERANCE for a, b in zip(actual, target)):
            raise RuntimeError('Measured joints outside target tolerance; release skipped')
        check_command_subscribers(node, pub)
        pub.publish(JointState(name=['gripper_joint1'], position=[0.05]))
        if not pub.wait_for_all_acked(rclpy.duration.Duration(seconds=3)):
            raise RuntimeError('Gripper command acknowledgement uncertain')
        print('Rotation verified. Right-gripper open command delivered.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
