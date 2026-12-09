#!/usr/bin/env python3
"""Right-arm software teleoperation on Joey. Stop the workstation loop before use.

In a configured Joey ROS shell run python3 direct_teach.py (or --status).
t disarms the planner and prepares teaching. Align both arms and the grippers,
hold still, then press Enter to start continuous tracking. x stops forwarding
and disarms, f hands control back to the planner, and q disarms and exits.
A command already accepted by the driver can still finish.

Use the standard right follower driver with gripper_close_intent_width:=-1.0
and gripper_reopen_width:=0.0 for proportional gripper teleoperation.
"""
import argparse
import curses
import fcntl
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, '/home/agilex/aryannav')
from teach_toggle import (BridgeInterlock, BusMonitor, SteadyTracker, Tolerances,
                          FOLLOWER_GRIPPER_FRAME, FOLLOWER_JOINT_FRAMES,
                          LEADER_GRIPPER_FRAME, LEADER_JOINT_FRAMES,
                          decode_gripper_mm, decode_joints)

TOPIC = '/nero_right/control/joint_states'
JOINTS = [f'joint{i}' for i in range(1, 8)]
ENGAGE = Tolerances(link_deg=10.0, gripper_mm=10.0)


def read_pair(follower, leader):
    now = time.monotonic()
    f, l = follower.snapshot(), leader.snapshot()
    if decode_joints(f, LEADER_JOINT_FRAMES, now) is not None:
        return None, 'Leader frames present on follower bus; check wiring'
    a = decode_joints(f, FOLLOWER_JOINT_FRAMES, now)
    b = decode_joints(l, LEADER_JOINT_FRAMES, now)
    ga = decode_gripper_mm(f, FOLLOWER_GRIPPER_FRAME, now)
    gb = decode_gripper_mm(l, LEADER_GRIPPER_FRAME, now)
    if any(v is None for v in (a, b, ga, gb)):
        return None, 'Waiting for fresh joints and gripper readings from both arms'
    values = [b[i] - a[i] for i in range(7)]
    worst = max(range(7), key=lambda i: abs(values[i]))
    return (a, b, ga, gb), f'Largest joint gap: J{worst+1} {values[worst]:+.1f} deg; gripper gap {gb-ga:+.1f} mm'


def aligned(pair):
    a, b, ga, gb = pair
    return max(abs(x-y) for x, y in zip(a, b)) <= ENGAGE.link_deg and abs(ga-gb) <= ENGAGE.gripper_mm


def gap_status(gap, limit):
    return 'OK' if abs(gap) <= limit else 'ADJUST'


def command(pair, last):
    # Bound per-command changes as well as the gap to measured follower pose.
    a, b, ga, gb = pair
    if max(abs(x-y) for x, y in zip(a, b)) > 10 or abs(ga-gb) > 15:
        return None
    limits = [0.6]*7 + [1.0]  # deg and mm per 30 ms update
    return [p + max(-lim, min(lim, v-p)) for p, v, lim in zip(last, b+[gb], limits)]


def run(screen, bridge, follower, leader):
    from sensor_msgs.msg import JointState
    from rcl_interfaces.srv import GetParameters
    node = bridge.node
    pub = node.create_publisher(JointState, TOPIC, 1)
    client = node.create_client(GetParameters, '/nero_right_ctrl_node/get_parameters')
    def driver_ok():
        if not client.service_is_ready():
            return False
        req = GetParameters.Request(names=['can_port', 'mode', 'gripper_close_intent_width', 'gripper_reopen_width'])
        res = bridge._wait(client.call_async(req), 1.0)
        if not res or len(res.values) != 4:
            return False
        port, mode, close, reopen = res.values
        return (port.type == 4 and port.string_value == 'can_right_f'
                and mode.type == 2 and mode.integer_value == 0
                and close.type == reopen.type == 3 and close.double_value < 0 and reopen.double_value <= 0)

    def endpoints_ok():
        sinks = node.get_subscriptions_info_by_topic(TOPIC)
        sources = node.get_publishers_info_by_topic(TOPIC)
        return (len(sinks) == 1 and sinks[0].node_name == 'nero_right_ctrl_node'
                and all(s.node_name in (node.get_name(), 'trajectory_bridge') for s in sources)
                and sum(s.node_name == node.get_name() for s in sources) == 1)

    screen.nodelay(True)
    mode = 'DISARMED'
    note = 't: prepare teach   f: give control to planner   q: disarm and exit'
    steady = SteadyTracker()
    previous = None
    while True:
        now = time.monotonic()
        pair, status = read_pair(follower, leader)
        stable = steady.update(pair[1] if pair else None, now)
        key = screen.getch()
        # A stop wins over an Enter buffered during a mode change.
        priority = {ord('t'): 1, ord('f'): 2, ord('x'): 3, ord('q'): 4, 3: 4}
        while True:
            more = screen.getch()
            if more == -1:
                break
            if priority.get(more, 0) >= priority.get(key, 0):
                key = more
        if key in (ord('q'), 3):
            return
        if key in (ord('t'), ord('f'), ord('x')):
            mode = 'DISARMED'
            steady.reset()
            bridge.forget()
            if bridge.require_armed() is not True or not bridge.set_armed(False):
                note = 'Bridge disarm unverified. Check planner and require_armed.'
            elif key == ord('x'):
                note = 'Tracking stopped and planner disarmed.'
            elif bridge.executing():
                note = 'Trajectory active; wait for completion and select mode again.'
            elif key == ord('t'):
                mode, note = 'ALIGN', 'Align arms and grippers, hold still, then press Enter.'
            elif pair and bridge.set_armed(True):
                mode, note = 'FOLLOW', 'Planner owns follower. No teleoperation commands.'
            else:
                note = 'Cannot enter FOLLOW: check readings and bridge.'
        elif mode == 'ALIGN' and key in (10, 13, curses.KEY_ENTER):
            if not pair or not stable or not aligned(pair):
                note = f'Align joints within {ENGAGE.link_deg:g} deg and jaws within {ENGAGE.gripper_mm:g} mm; hold leader still.'
            elif not endpoints_ok() or not driver_ok():
                note = 'Check follower driver, exclusive command endpoints and proportional gripper settings.'
            elif not bridge.set_armed(False) or bridge.executing():
                note = 'Cannot verify idle, disarmed planner.'
            else:
                previous = None
                mode, note = 'TEACH', 'Tracking continuously. x stops; f hands control to planner.'
        elif mode == 'TEACH':
            if not pair or not bridge.ready() or bridge.executing() or not endpoints_ok():
                mode, note = 'ALIGN', 'Lost feedback, command ownership or interlock; realign.'
            elif previous is None:
                # Recheck fresh feedback after the potentially blocking service calls.
                if aligned(pair) and stable:
                    previous = pair[0] + [pair[2]]
                else:
                    mode, note = 'ALIGN', 'Alignment changed before tracking; realign.'
            if mode == 'TEACH':
                target = command(pair, previous)
                if target is None:
                    mode, note = 'ALIGN', 'Tracking gap exceeded. Realign and press Enter.'
                else:
                    msg = JointState()
                    msg.header.stamp = node.get_clock().now().to_msg()
                    msg.name = JOINTS + ['gripper']
                    msg.position = [math.radians(x) for x in target[:7]] + [target[7]/1000]
                    pub.publish(msg)
                    previous = target
        screen.erase()
        rows, cols = screen.getmaxyx()
        lines = [mode, status, note, 't align | Enter start continuous TEACH | x stop/disarm | f FOLLOW/planner | q quit']
        if pair:
            follower_deg, leader_deg, follower_mm, leader_mm = pair
            lines.extend(['', '              Leader   Follower   Gap (L-F)    Within limit'])
            for j, (lead, follow) in enumerate(zip(leader_deg, follower_deg), 1):
                lines.append(f'J{j} (deg)    {lead:8.2f}   {follow:8.2f}   {lead-follow:+8.2f}    {gap_status(lead-follow, ENGAGE.link_deg)}')
            lines.append(f'Grip (mm)   {leader_mm:8.2f}   {follower_mm:8.2f}   {leader_mm-follower_mm:+8.2f}    {gap_status(leader_mm-follower_mm, ENGAGE.gripper_mm)}')
        for i, line in enumerate(lines[:rows-1]):
            screen.addnstr(i, 0, line, max(0, cols-1))
        screen.refresh()
        time.sleep(.03)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--status', action='store_true', help='read CAN only')
    args = p.parse_args()
    f, l = BusMonitor('can_right_f'), BusMonitor('can_right_l')
    if args.status:
        time.sleep(1)
        pair, message = read_pair(f, l)
        print(message)
        if pair:
            print('Within engagement tolerances:', aligned(pair))
        return 0 if pair else 1
    with (Path(__file__).resolve().parent / '.direct_teach.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bridge = BridgeInterlock('/nero_right')
        try:
            deadline = time.monotonic()+5
            while not bridge.ready() and time.monotonic()<deadline:
                time.sleep(.1)
            if bridge.require_armed() is not True or not bridge.set_armed(False):
                raise SystemExit('Cannot establish planner interlock; start bridge with require_armed:=true.')
            curses.wrapper(run, bridge, f, l)
        finally:
            if not bridge.set_armed(False):
                print('Bridge disarm unverified; inspect Joey before handing off.', file=sys.stderr)
            bridge.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
