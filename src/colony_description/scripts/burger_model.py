"""TurtleBot3 Burger SDF and URDF model generator for Colony-OS MARVEL camera fleet.

Provides customized SDF 1.8 models for Gazebo Fortress equipped with a front-facing
120-degree constrained-FoV RGB-D camera (matching MARVEL), differential drive,
odometry, and joint_states, plus matching URDF models for robot_state_publisher.
"""

from colony_config import config as c


def get_burger_sdf(worker_id: str) -> str:
    """Generate self-contained Gazebo Fortress SDF model string with 120-deg RGB-D camera."""
    hfov_rad = f'{c.CAMERA_HFOV_RAD:.6f}'
    img_w = int(c.CAMERA_IMAGE_WIDTH)
    img_h = int(c.CAMERA_IMAGE_HEIGHT)
    cam_rate = int(c.CAMERA_UPDATE_RATE_HZ)
    max_lin = f'{c.ROBOT_MAX_LINEAR_VEL:.2f}'
    max_ang = f'{c.ROBOT_MAX_ANGULAR_VEL:.2f}'

    return f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <model name="{worker_id}">
    <pose>0 0 0 0 0 0</pose>

    <!-- Base Footprint (projection on ground) -->
    <link name="base_footprint">
      <pose>0 0 0 0 0 0</pose>
    </link>

    <!-- Base Link -->
    <link name="base_link">
      <pose>0 0 0.010 0 0 0</pose>
      <inertial>
        <pose>-0.032 0 0.070 0 0 0</pose>
        <mass>1.0</mass>
        <inertia>
          <ixx>0.002833</ixx>
          <iyy>0.002833</iyy>
          <izz>0.003267</izz>
        </inertia>
      </inertial>
      <collision name="base_collision">
        <pose>-0.032 0 0.070 0 0 0</pose>
        <geometry>
          <box>
            <size>0.140 0.140 0.120</size>
          </box>
        </geometry>
      </collision>
      <visual name="base_visual">
        <pose>-0.032 0 0.070 0 0 0</pose>
        <geometry>
          <box>
            <size>0.140 0.140 0.120</size>
          </box>
        </geometry>
        <material>
          <ambient>0.18 0.20 0.24 1.0</ambient>
          <diffuse>0.24 0.26 0.30 1.0</diffuse>
        </material>
      </visual>
    </link>

    <joint name="base_joint" type="fixed">
      <parent>base_footprint</parent>
      <child>base_link</child>
    </joint>

    <!-- Left Wheel -->
    <link name="wheel_left_link">
      <pose>0 0.080 0.033 -1.57079632679 0 0</pose>
      <inertial>
        <mass>0.1</mass>
        <inertia>
          <ixx>0.00003</ixx>
          <iyy>0.00003</iyy>
          <izz>0.00005</izz>
        </inertia>
      </inertial>
      <collision name="wheel_left_collision">
        <geometry>
          <cylinder>
            <radius>0.033</radius>
            <length>0.018</length>
          </cylinder>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.0</mu>
              <mu2>1.0</mu2>
              <slip1>0.0</slip1>
              <slip2>0.0</slip2>
            </ode>
          </friction>
          <contact>
            <ode>
              <kp>1000000.0</kp>
              <kd>100.0</kd>
              <min_depth>0.001</min_depth>
              <max_vel>0.01</max_vel>
            </ode>
          </contact>
        </surface>
      </collision>
      <visual name="wheel_left_visual">
        <geometry>
          <cylinder>
            <radius>0.033</radius>
            <length>0.018</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.1 0.1 0.1 1.0</ambient>
          <diffuse>0.1 0.1 0.1 1.0</diffuse>
        </material>
      </visual>
    </link>

    <joint name="wheel_left_joint" type="revolute">
      <parent>base_link</parent>
      <child>wheel_left_link</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit>
          <lower>-1e16</lower>
          <upper>1e16</upper>
        </limit>
        <dynamics>
          <damping>0.001</damping>
          <friction>0.0</friction>
        </dynamics>
      </axis>
    </joint>

    <!-- Right Wheel -->
    <link name="wheel_right_link">
      <pose>0 -0.080 0.033 -1.57079632679 0 0</pose>
      <inertial>
        <mass>0.1</mass>
        <inertia>
          <ixx>0.00003</ixx>
          <iyy>0.00003</iyy>
          <izz>0.00005</izz>
        </inertia>
      </inertial>
      <collision name="wheel_right_collision">
        <geometry>
          <cylinder>
            <radius>0.033</radius>
            <length>0.018</length>
          </cylinder>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.0</mu>
              <mu2>1.0</mu2>
              <slip1>0.0</slip1>
              <slip2>0.0</slip2>
            </ode>
          </friction>
          <contact>
            <ode>
              <kp>1000000.0</kp>
              <kd>100.0</kd>
              <min_depth>0.001</min_depth>
              <max_vel>0.01</max_vel>
            </ode>
          </contact>
        </surface>
      </collision>
      <visual name="wheel_right_visual">
        <geometry>
          <cylinder>
            <radius>0.033</radius>
            <length>0.018</length>
          </cylinder>
        </geometry>
        <material>
          <ambient>0.1 0.1 0.1 1.0</ambient>
          <diffuse>0.1 0.1 0.1 1.0</diffuse>
        </material>
      </visual>
    </link>

    <joint name="wheel_right_joint" type="revolute">
      <parent>base_link</parent>
      <child>wheel_right_link</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit>
          <lower>-1e16</lower>
          <upper>1e16</upper>
        </limit>
        <dynamics>
          <damping>0.001</damping>
          <friction>0.0</friction>
        </dynamics>
      </axis>
    </joint>

    <!-- Caster Wheel (Back Support) -->
    <link name="caster_back_link">
      <pose>-0.081 0 0.005 0 0 0</pose>
      <inertial>
        <mass>0.05</mass>
        <inertia>
          <ixx>0.00001</ixx>
          <iyy>0.00001</iyy>
          <izz>0.00001</izz>
        </inertia>
      </inertial>
      <collision name="caster_collision">
        <geometry>
          <sphere>
            <radius>0.005</radius>
          </sphere>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>0.0</mu>
              <mu2>0.0</mu2>
            </ode>
          </friction>
          <contact>
            <ode>
              <kp>1000000.0</kp>
              <kd>100.0</kd>
              <min_depth>0.001</min_depth>
              <max_vel>0.01</max_vel>
            </ode>
          </contact>
        </surface>
      </collision>
      <visual name="caster_visual">
        <geometry>
          <sphere>
            <radius>0.005</radius>
          </sphere>
        </geometry>
        <material>
          <ambient>0.3 0.3 0.3 1.0</ambient>
          <diffuse>0.3 0.3 0.3 1.0</diffuse>
        </material>
      </visual>
    </link>

    <joint name="caster_back_joint" type="fixed">
      <parent>base_link</parent>
      <child>caster_back_link</child>
    </joint>

    <!-- 120-Degree Constrained-FoV RGB-D Camera (MARVEL Sensor) -->
    <link name="camera_link">
      <pose>0.050 0 0.160 0 0 0</pose>
      <inertial>
        <mass>0.080</mass>
        <inertia>
          <ixx>0.00005</ixx>
          <iyy>0.00005</iyy>
          <izz>0.00005</izz>
        </inertia>
      </inertial>
      <collision name="camera_collision">
        <geometry>
          <box>
            <size>0.030 0.090 0.030</size>
          </box>
        </geometry>
      </collision>
      <visual name="camera_visual">
        <geometry>
          <box>
            <size>0.030 0.090 0.030</size>
          </box>
        </geometry>
        <material>
          <!-- Neutral dark slate so RGB box color detector never sees false positives -->
          <ambient>0.14 0.17 0.22 1.0</ambient>
          <diffuse>0.18 0.22 0.28 1.0</diffuse>
        </material>
      </visual>

      <sensor name="rgbd_camera" type="rgbd_camera">
        <pose>0 0 0 0 0 0</pose>
        <topic>/{worker_id}/camera</topic>
        <ignition_frame_id>{worker_id}/camera_optical_frame</ignition_frame_id>
        <update_rate>{cam_rate}</update_rate>
        <always_on>1</always_on>
        <visualize>true</visualize>
        <camera>
          <horizontal_fov>{hfov_rad}</horizontal_fov>
          <image>
            <width>{img_w}</width>
            <height>{img_h}</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.12</near>
            <far>6.0</far>
          </clip>
          <depth_camera>
            <clip>
              <near>0.12</near>
              <far>5.5</far>
            </clip>
          </depth_camera>
        </camera>
      </sensor>
    </link>

    <joint name="camera_joint" type="fixed">
      <parent>base_link</parent>
      <child>camera_link</child>
    </joint>

    <!-- Fortress Differential Drive System Plugin -->
    <plugin filename="ignition-gazebo-diff-drive-system"
            name="ignition::gazebo::systems::DiffDrive">
      <left_joint>wheel_left_joint</left_joint>
      <right_joint>wheel_right_joint</right_joint>
      <wheel_separation>0.160</wheel_separation>
      <wheel_radius>0.033</wheel_radius>
      <max_linear_acceleration>1.2</max_linear_acceleration>
      <min_linear_acceleration>-1.2</min_linear_acceleration>
      <max_angular_acceleration>2.2</max_angular_acceleration>
      <min_angular_acceleration>-2.2</min_angular_acceleration>
      <max_linear_velocity>{max_lin}</max_linear_velocity>
      <min_linear_velocity>-{max_lin}</min_linear_velocity>
      <max_angular_velocity>{max_ang}</max_angular_velocity>
      <min_angular_velocity>-{max_ang}</min_angular_velocity>
      <topic>/{worker_id}/cmd_vel</topic>
      <odom_topic>/{worker_id}/odom</odom_topic>
      <tf_topic>/{worker_id}/tf</tf_topic>
      <frame_id>{worker_id}/odom</frame_id>
      <child_frame_id>{worker_id}/base_footprint</child_frame_id>
      <odom_publish_frequency>20</odom_publish_frequency>
    </plugin>

    <!-- Fortress Joint State Publisher Plugin -->
    <plugin filename="ignition-gazebo-joint-state-publisher-system"
            name="ignition::gazebo::systems::JointStatePublisher">
      <topic>/{worker_id}/joint_states</topic>
      <joint_name>wheel_left_joint</joint_name>
      <joint_name>wheel_right_joint</joint_name>
    </plugin>

  </model>
</sdf>
"""


def get_burger_urdf(worker_id: str) -> str:
    """Generate URDF XML string for robot_state_publisher with RGB-D camera TF frames."""
    color_map = {
        'worker_1': ('0.0 0.9 0.2 1.0', 'worker1_green'),
        'worker_2': ('1.0 0.85 0.0 1.0', 'worker2_yellow'),
        'worker_3': ('0.0 0.8 1.0 1.0', 'worker3_cyan'),
    }
    chassis_rgba, chassis_name = color_map.get(worker_id, ('0.5 0.5 0.5 1.0', 'default_grey'))

    return f"""<?xml version="1.0" ?>
<robot name="{worker_id}">

  <link name="{worker_id}/base_footprint"/>

  <link name="{worker_id}/base_link">
    <visual>
      <origin xyz="-0.032 0 0.070" rpy="0 0 0"/>
      <geometry>
        <box size="0.140 0.140 0.120"/>
      </geometry>
      <material name="{chassis_name}">
        <color rgba="{chassis_rgba}"/>
      </material>
    </visual>
  </link>

  <joint name="base_joint" type="fixed">
    <parent link="{worker_id}/base_footprint"/>
    <child link="{worker_id}/base_link"/>
    <origin xyz="0 0 0.010" rpy="0 0 0"/>
  </joint>

  <link name="{worker_id}/wheel_left_link">
    <visual>
      <origin xyz="0 0 0" rpy="-1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="0.033" length="0.018"/>
      </geometry>
      <material name="wheel_dark_grey">
        <color rgba="0.15 0.15 0.15 1.0"/>
      </material>
    </visual>
  </link>

  <joint name="wheel_left_joint" type="continuous">
    <parent link="{worker_id}/base_link"/>
    <child link="{worker_id}/wheel_left_link"/>
    <origin xyz="0 0.080 0.023" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>

  <link name="{worker_id}/wheel_right_link">
    <visual>
      <origin xyz="0 0 0" rpy="-1.57079632679 0 0"/>
      <geometry>
        <cylinder radius="0.033" length="0.018"/>
      </geometry>
      <material name="wheel_dark_grey">
        <color rgba="0.15 0.15 0.15 1.0"/>
      </material>
    </visual>
  </link>

  <joint name="wheel_right_joint" type="continuous">
    <parent link="{worker_id}/base_link"/>
    <child link="{worker_id}/wheel_right_link"/>
    <origin xyz="0 -0.080 0.023" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>

  <link name="{worker_id}/caster_back_link"/>

  <joint name="caster_back_joint" type="fixed">
    <parent link="{worker_id}/base_link"/>
    <child link="{worker_id}/caster_back_link"/>
    <origin xyz="-0.081 0 -0.005" rpy="0 0 0"/>
  </joint>

  <!-- 120-degree RGB-D camera bar (Z = 0.010 + 0.150 = 0.160 matching SDF) -->
  <link name="{worker_id}/camera_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.030 0.090 0.030"/>
      </geometry>
      <material name="camera_slate">
        <color rgba="0.18 0.22 0.28 1.0"/>
      </material>
    </visual>
  </link>

  <joint name="camera_joint" type="fixed">
    <parent link="{worker_id}/base_link"/>
    <child link="{worker_id}/camera_link"/>
    <origin xyz="0.050 0 0.150" rpy="0 0 0"/>
  </joint>

  <!-- Optical frame (Z forward, X right, Y down) -->
  <link name="{worker_id}/camera_optical_frame"/>

  <joint name="camera_optical_joint" type="fixed">
    <parent link="{worker_id}/camera_link"/>
    <child link="{worker_id}/camera_optical_frame"/>
    <origin xyz="0 0 0" rpy="-1.57079632679 0 -1.57079632679"/>
  </joint>

  <!-- Gazebo Fortress default sensor frame fallback -->
  <link name="{worker_id}/camera_link/rgbd_camera"/>

  <joint name="camera_sensor_joint" type="fixed">
    <parent link="{worker_id}/camera_link"/>
    <child link="{worker_id}/camera_link/rgbd_camera"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>

</robot>
"""
