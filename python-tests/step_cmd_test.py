import rclpy
import time
from rclpy.node import Node
from geometry_msgs.msg import Twist

def main():
    rclpy.init()
    node = Node('simple_step_cmd')
    pub = node.create_publisher(Twist, '/cmd_vel', 10)

    def move(linear_x, angular_z, duration):
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        
        # Publish for the specified duration
        start_time = time.time()
        while time.time() - start_time < duration:
            pub.publish(msg)
            time.sleep(0.05)

    def wait_for_robot(timeout=10.0, settle=0.5):
        """Block until the firmware's /cmd_vel subscriber is connected to this
        publisher. A freshly started node needs time (0.1 s to 3 s observed)
        to be discovered by the micro-ROS agent; anything published before
        that is silently dropped, so the robot would start the sequence late."""
        start = time.time()
        while time.time() - start < timeout:
            subs = node.get_subscriptions_info_by_topic('/cmd_vel')
            robot_seen = any(s.node_name == 'mbot_control_node' for s in subs)
            # all discovered subscribers (robot, recorder, foxglove, ...) matched
            if robot_seen and pub.get_subscription_count() >= len(subs):
                time.sleep(settle)  # let the agent side finish matching too
                print(f"Robot connected after {time.time() - start:.2f} s")
                return True
            time.sleep(0.05)
        return False

    if not wait_for_robot():
        print("ERROR: mbot_control_node never subscribed to /cmd_vel "
              "(is the micro-ROS agent running?). Aborting.")
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit(1)

    print("Starting sequence...")

    # Drive forward 0.5 m/s for 4s
    # move(0.5, 0.0, 2.0)
    # wait for 1 s
    # move(0.0, 0.0, 1.0)
    # rotate ccw for 90 degree
    move(0.0, 0.5, 3.14 * 4)
    # move(0.0, 0.0, 1.0)
    
    # 5. second side
    # move(0.5, 0.0, 2.0)
    # move(0.0, 0.0, 1.0)
    # move(0.0, 1.0, 1.57)
    # move(0.0, 0.0, 1.0)
    
    # 5. third side
    # move(0.5, 0.0, 2.0)
    # move(0.0, 0.0, 1.0)
    # move(0.0, 1.0, 1.57)
    # move(0.0, 0.0, 1.0)

    # fourth side 
    # move(0.5, 0.0, 2.0)
    # move(0.0, 0.0, 1.0)
    # move(0.0, 1.0, 1.57)
    # move(0.0, 0.0, 1.0)

    # Stop and cleanup
    pub.publish(Twist())
    print("Done.")
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()