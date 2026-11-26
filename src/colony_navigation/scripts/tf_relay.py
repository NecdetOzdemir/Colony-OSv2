#!/usr/bin/env python3
"""Colony-OS Multi-Robot TF Relay.

Republishes namespaced robot TF transforms (/worker_k/tf and /worker_k/tf_static)
to global /tf and /tf_static so multi-robot RViz2 can visualize all 3 robots
simultaneously on the warehouse map.
"""

from colony_config import config as c
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_msgs.msg import TFMessage


class TFRelay(Node):
    """Relays namespaced TF messages to global /tf."""

    def __init__(self):
        super().__init__('tf_relay')

        # Static TF requires TRANSIENT_LOCAL durability (latched)
        qos_static = QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.pub_tf = self.create_publisher(TFMessage, '/tf', 100)
        self.pub_tf_static = self.create_publisher(TFMessage, '/tf_static', qos_static)
        self.static_transforms = {}

        for w in c.WORKER_IDS:
            self.create_subscription(
                TFMessage,
                f'/{w}/tf',
                self.tf_callback,
                100,
            )
            self.create_subscription(
                TFMessage,
                f'/{w}/tf_static',
                self.tf_static_callback,
                qos_static,
            )

        # Periodically refresh aggregated static transforms so late subscribers (e.g. RViz) get all robots
        self.timer = self.create_timer(1.0, self.publish_aggregated_static_tf)
        self.get_logger().info('TFRelay active: forwarding worker TF trees to global /tf')

    def tf_callback(self, msg: TFMessage):
        self.pub_tf.publish(msg)

    def tf_static_callback(self, msg: TFMessage):
        for t in msg.transforms:
            self.static_transforms[t.child_frame_id] = t
        self.publish_aggregated_static_tf()

    def publish_aggregated_static_tf(self):
        if not self.static_transforms:
            return
        agg_msg = TFMessage()
        agg_msg.transforms = list(self.static_transforms.values())
        self.pub_tf_static.publish(agg_msg)


def main(args=None):
    rclpy.init(args=args)
    node = TFRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
