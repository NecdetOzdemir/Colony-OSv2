#!/usr/bin/env python3
"""
send_fleet_goals.py - Dispatches parallel navigation goals to worker_1, worker_2, and worker_3.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus


class FleetGoalDispatcher(Node):
    def __init__(self):
        super().__init__('fleet_goal_dispatcher')

        # Define targets for each robot in distinct aisles
        self.targets = {
            'worker_1': {'x': 5.5, 'y': 2.0, 'yaw': 0.0},
            'worker_2': {'x': 6.0, 'y': 0.0, 'yaw': 0.0},
            'worker_3': {'x': 5.5, 'y': -4.0, 'yaw': 0.0},
        }

        self.nav_clients = {}
        self.goal_handles = {}
        self.completed = {w: False for w in self.targets}

        for worker in self.targets:
            action_name = f'/{worker}/navigate_to_pose'
            self.nav_clients[worker] = ActionClient(self, NavigateToPose, action_name)

    def send_all_goals(self):
        self.get_logger().info('Connecting to Nav2 action servers...')
        for worker, client in self.nav_clients.items():
            ready = client.wait_for_server(timeout_sec=10.0)
            if not ready:
                self.get_logger().error(f'Action server for {worker} not available!')
                return False
            self.get_logger().info(f'Connected to {worker} navigation server.')

        self.get_logger().info('Dispatching parallel navigation goals to all workers...')
        for worker, target in self.targets.items():
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = PoseStamped()
            goal_msg.pose.header.frame_id = 'map'
            goal_msg.pose.pose.position.x = float(target['x'])
            goal_msg.pose.pose.position.y = float(target['y'])
            goal_msg.pose.pose.position.z = 0.0
            goal_msg.pose.pose.orientation.w = 1.0

            send_goal_future = self.nav_clients[worker].send_goal_async(
                goal_msg,
                feedback_callback=lambda fb, w=worker: self.feedback_cb(w, fb)
            )
            send_goal_future.add_done_callback(
                lambda future, w=worker: self.goal_response_cb(w, future)
            )

        return True

    def goal_response_cb(self, worker, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error(f'Goal for {worker} REJECTED!')
            self.completed[worker] = True
            return

        self.get_logger().info(f'Goal for {worker} ACCEPTED.')
        self.goal_handles[worker] = goal_handle

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(
            lambda fut, w=worker: self.result_cb(w, fut)
        )

    def feedback_cb(self, worker, feedback_msg):
        dist = feedback_msg.feedback.distance_remaining
        # Log distance periodically or on milestones
        if int(dist * 10) % 20 == 0:
            self.get_logger().info(f'[{worker}] Distance remaining: {dist:.2f} m')

    def result_cb(self, worker, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f'>>> [{worker}] ARRIVED AT GOAL SUCCESSFULLY! <<<')
        else:
            self.get_logger().warn(f'[{worker}] Goal ended with status code: {status}')
        self.completed[worker] = True

        if all(self.completed.values()):
            self.get_logger().info('All robots completed navigation! Exiting dispatcher.')
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    dispatcher = FleetGoalDispatcher()
    try:
        if dispatcher.send_all_goals():
            rclpy.spin(dispatcher)
    except KeyboardInterrupt:
        pass
    finally:
        dispatcher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
