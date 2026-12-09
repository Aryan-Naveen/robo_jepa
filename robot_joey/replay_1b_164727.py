"""Local replay of completed trial segments with measured planning delays."""
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import DisplayTrajectory, MoveItErrorCodes
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState, CompressedImage


def main():
    root = Path(__file__).resolve().parent
    bag = root / 'replay_trials/trial_20261209_164727/trial_20261209_164727_0.db3'
    db = sqlite3.connect(f'file:{bag}?mode=ro', uri=True)
    names = [f'joint{i}' for i in range(1, 8)]
    segments = []
    for step in json.loads((root/'joey_1b_steps_164727.json').read_text()):
        blob, = db.execute("select data from messages where id=? and topic_id=(select id from topics where name='/nero_right/display_planned_path')", (step['row'],)).fetchone()
        display = deserialize_message(blob, DisplayTrajectory)
        traj, = display.trajectory
        t = traj.joint_trajectory
        assert list(t.joint_names)==names and len(t.points)>=2 and list(display.trajectory_start.joint_state.name)==names
        assert all(len(p.positions)==7 and all(map(math.isfinite,p.positions)) for p in t.points)
        assert 0 < step['seconds'] < 60
        t.header.stamp.sec = t.header.stamp.nanosec = 0
        segments.append((step,t.points[0].positions,traj))
    assert [s['plan'] for s,_,_ in segments]==list(range(63,82))
    rclpy.init()
    node = rclpy.create_node('joey_recorded_trial_replay')
    client = ActionClient(node, ExecuteTrajectory, '/nero_right/execute_trajectory')
    joints = {}; joint_time = camera_time = 0.
    writer = None; start = None; frames = 0; last_image = None
    movie = root / ('replay_'+time.strftime('%Y%m%d_%H%M%S')+'.mp4')
    def capture(msg):
        nonlocal writer,start,frames,camera_time,last_image
        now=time.monotonic()
        if start is not None and int((now-start)*15)+1 <= frames: return
        img=cv2.imdecode(np.frombuffer(msg.data,np.uint8),cv2.IMREAD_COLOR)
        if img is None: return
        img=cv2.resize(img,(640,360))
        if writer is None:
            writer=cv2.VideoWriter(str(movie),cv2.VideoWriter_fourcc(*'mp4v'),15,(640,360))
            if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
            start=now
        target=int((now-start)*15)+1
        while frames+1 < target:
            writer.write(last_image); frames+=1
        writer.write(img); frames+=1
        last_image=img; camera_time=now
    def feedback(msg):
        nonlocal joints,joint_time
        joints=dict(zip(msg.name,msg.position)); joint_time=time.monotonic()
    node.create_subscription(JointState,'/nero_right/puppet/joint_states',feedback,qos_profile_sensor_data)
    node.create_subscription(CompressedImage,'/camera_f/color/compressedd',capture,1)
    def wait(condition, timeout):
        deadline=time.monotonic()+timeout
        while not condition():
            if time.monotonic()>=deadline: raise RuntimeError('Timed out waiting for feedback, video or controller')
            rclpy.spin_once(node,timeout_sec=.03)
    try:
        wait(lambda: client.server_is_ready() and frames>=2 and all(k in joints for k in names),15)
        print('Video:', movie,flush=True)
        for step,begin,traj in segments:
            deadline=time.monotonic()+step['seconds']
            wait(lambda:time.monotonic()>=deadline,step['seconds']+2)
            if time.monotonic()-camera_time>1 or time.monotonic()-joint_time>.5:
                raise RuntimeError('Stale camera or arm feedback')
            gap=max(abs(joints[n]-v) for n,v in zip(names,begin))
            if gap>math.radians(1): raise RuntimeError(f"Plan {step['plan']} start mismatch: {math.degrees(gap):.2f} deg")
            f=client.send_goal_async(ExecuteTrajectory.Goal(trajectory=traj))
            wait(f.done,5); h=f.result()
            if not h.accepted: raise RuntimeError('Execution rejected')
            res=h.get_result_async(); wait(res.done,15)
            reply=res.result()
            if reply.status!=GoalStatus.STATUS_SUCCEEDED or reply.result.error_code.val!=MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'Execution failed: {reply.result.error_code.val}')
            print(f"Completed recorded plan {step['plan']}",flush=True)
        tail=time.monotonic()+1
        wait(lambda:time.monotonic()>=tail,2)
    finally:
        if writer is not None: writer.release()
        node.destroy_node(); rclpy.shutdown()
if __name__=='__main__': main()
