"""Joey alignment display and Enter-to-move reset for trial 20261209_161610."""
import curses
import math
import subprocess
import time

import rclpy
from action_msgs.msg import GoalStatus
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

JOINTS = [f'joint{i}' for i in range(1, 8)]
# Follower feedback paired with confirmed_loop_w3g9wn1u/step_001/current.png.
TARGET_DEG = (0.15, 32.39, -1.36, 77.94, -8.90, -16.12, -16.38)


def move_goal():
    goal = MoveGroup.Goal()
    req = goal.request
    req.group_name = 'arm'
    req.start_state.is_diff = True
    req.allowed_planning_time = 5.0
    req.num_planning_attempts = 3
    req.max_velocity_scaling_factor = 0.1
    req.max_acceleration_scaling_factor = 0.1
    req.goal_constraints = [Constraints(joint_constraints=[
        JointConstraint(joint_name=j, position=math.radians(v), weight=1.0,
                        tolerance_above=math.radians(0.5), tolerance_below=math.radians(0.5))
        for j, v in zip(JOINTS, TARGET_DEG)])]
    goal.planning_options.planning_scene_diff.is_diff = True
    goal.planning_options.planning_scene_diff.robot_state.is_diff = True
    return goal


def in_follow():
    pane = subprocess.run(['tmux', 'capture-pane', '-p', '-J', '-t', 'joey_arm:teach'],
                          capture_output=True, text=True, timeout=2)
    lines = [s.strip() for s in pane.stdout.splitlines() if s.strip()]
    return pane.returncode == 0 and lines[:1] == ['FOLLOW'] and any('Planner owns follower' in s for s in lines)


def run(screen, node):
    client = ActionClient(node, MoveGroup, '/nero_right/move_action')
    positions = None
    stamp = 0
    def update(msg):
        nonlocal positions, stamp
        values = dict(zip(msg.name, msg.position))
        if all(math.isfinite(values.get(j, math.nan)) for j in JOINTS):
            positions = [math.degrees(values[j]) for j in JOINTS]
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec

    node.create_subscription(JointState, '/nero_right/puppet/joint_states', update, qos_profile_sensor_data)
    screen.nodelay(True)
    note = 'Use TEACH to align; press f in teach, then Enter here.'
    pending = None
    stage = 'align'
    completed_at = 0
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.03)
        now = node.get_clock().now().nanoseconds
        fresh = positions is not None and 0 <= now - stamp < 500_000_000
        errors = [t-v for t,v in zip(TARGET_DEG, positions)] if fresh else []
        ready = bool(errors) and max(map(abs, errors)) <= 10.0
        if pending is not None and pending.done():
            result = pending.result()
            pending = None
            if stage == 'request' and result.accepted:
                pending = result.get_result_async()
                stage, note = 'moving', 'Executing reset through MoveIt.'
            elif stage == 'moving' and result.status == GoalStatus.STATUS_SUCCEEDED and result.result.error_code.val == MoveItErrorCodes.SUCCESS:
                stage, note = 'verify', 'Checking post-move follower feedback.'
                completed_at = now
            else:
                curses.flushinp()
                stage, note = 'finished', 'MoveIt rejected or failed the reset. Inspect the controller log.'
        if stage == 'verify' and fresh and stamp > completed_at:
            curses.flushinp()
            stage = 'finished'
            gap = max(map(abs, errors))
            note = f'Reset verified: maximum error {gap:.2f} deg.' if gap <= 1 else f'Move ended with {gap:.2f} deg error; check alignment.'
        rows = ['Right follower reset | trial 20261209_161610', '', 'Joint     Follower    Target     Error    Within 10 deg']
        for i, error in enumerate(errors):
            rows.append(f'{JOINTS[i]:8} {positions[i]:8.2f}  {TARGET_DEG[i]:8.2f}  {error:+8.2f}    {"OK" if abs(error)<=10 else "NO"}')
        if not fresh:
            rows.append('Waiting for fresh follower feedback')
        rows.extend(['', note, 'Enter: reset when aligned and in FOLLOW | q: exit when idle'])
        screen.erase()
        h,w = screen.getmaxyx()
        for i,line in enumerate(rows[:h-1]):
            screen.addnstr(i, 0, line, max(0,w-1))
        screen.refresh()
        key = screen.getch()
        if key == ord('q') and stage in ('align','finished','verify'):
            return
        if key in (10,13,curses.KEY_ENTER) and stage in ('align', 'finished'):
            if not ready:
                note = 'Fresh feedback within 10 deg on all seven joints required.'
            elif not client.server_is_ready() or not in_follow():
                note = 'Press f in joey_arm:teach and verify FOLLOW; MoveIt must be ready.'
            elif node.get_clock().now().nanoseconds - stamp >= 500_000_000:
                note = 'Feedback aged during handoff check; press Enter again.'
            else:
                pending = client.send_goal_async(move_goal())
                stage, note = 'request', 'Reset requested.'
        time.sleep(0.03)


if __name__ == '__main__':
    rclpy.init()
    node = rclpy.create_node('right_follower_trial_reset')
    try:
        curses.wrapper(run, node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
