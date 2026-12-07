"""Print poses received from the workstation."""
import rclpy
from geometry_msgs.msg import PoseStamped


def show_pose(msg):
    p = msg.pose.position
    q = msg.pose.orientation
    print(f'{msg.header.frame_id}: xyz=({p.x}, {p.y}, {p.z}) '
          f'quaternion=({q.x}, {q.y}, {q.z}, {q.w})', flush=True)


def main():
    rclpy.init()
    node = rclpy.create_node('example_pose_subscriber')
    node.create_subscription(PoseStamped, '/robojepa/example/pose', show_pose, 10)
    print('Listening on /robojepa/example/pose', flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
