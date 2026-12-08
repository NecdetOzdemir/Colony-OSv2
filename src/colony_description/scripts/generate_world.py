#!/usr/bin/env python3
"""Colony-OS Warehouse World SDF Generator.

Deterministically builds warehouse.sdf directly from colony_config.config so
Gazebo collision walls, obstacle dividers, Home Base visual pad, and Python
planning/validation geometry stay 100% synchronized.
"""

import argparse
import os
from colony_config import config as c


def render_warehouse_sdf() -> str:
    """Return full Gazebo Fortress SDF 1.8 XML for the MARVEL exploration arena."""
    wx_min, wx_max = c.WAREHOUSE_X_BOUNDS
    wy_min, wy_max = c.WAREHOUSE_Y_BOUNDS
    width = wx_max - wx_min
    height = wy_max - wy_min
    wall_t = 0.2
    wall_h = 1.5
    wall_z = wall_h / 2.0

    dz_x, dz_y = c.DELIVERY_ZONE_CENTER
    dz_sx, dz_sy = c.DELIVERY_ZONE_SIZE

    obstacle_blocks = []
    for obs in c.OBSTACLES:
        ox_min, ox_max = obs['x_bounds']
        oy_min, oy_max = obs['y_bounds']
        cx = (ox_min + ox_max) / 2.0
        cy = (oy_min + oy_max) / 2.0
        sx = ox_max - ox_min
        sy = oy_max - oy_min
        obs_id = obs['id']
        obstacle_blocks.append(
            f"""    <model name="{obs_id}">
      <static>true</static>
      <pose>{cx:.3f} {cy:.3f} {wall_z:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>{sx:.3f} {sy:.3f} {wall_h:.3f}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>{sx:.3f} {sy:.3f} {wall_h:.3f}</size></box></geometry>
          <material>
            <ambient>0.26 0.29 0.34 1.0</ambient>
            <diffuse>0.28 0.31 0.36 1.0</diffuse>
            <specular>0.2 0.2 0.2 1.0</specular>
          </material>
        </visual>
      </link>
    </model>"""
        )

    obstacles_xml = '\n\n'.join(obstacle_blocks)
    outer_x_span = width + 2.0 * wall_t

    return f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <world name="warehouse">
    <!-- =================================================================== -->
    <!-- PHYSICS & SIMULATION SETTINGS                                       -->
    <!-- =================================================================== -->
    <physics name="2ms" type="dart">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>500</real_time_update_rate>
      <dart>
        <solver>
          <solver_type>dantzig</solver_type>
        </solver>
      </dart>
    </physics>

    <!-- Essential Ignition Fortress System Plugins -->
    <plugin filename="ignition-gazebo-physics-system"
            name="ignition::gazebo::systems::Physics" />
    <plugin filename="ignition-gazebo-user-commands-system"
            name="ignition::gazebo::systems::UserCommands" />
    <plugin filename="ignition-gazebo-scene-broadcaster-system"
            name="ignition::gazebo::systems::SceneBroadcaster" />
    <plugin filename="ignition-gazebo-sensors-system"
            name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <gravity>0 0 -9.8</gravity>

    <!-- =================================================================== -->
    <!-- LIGHTING (Even indoor lighting for RGB-D camera box segmentation)   -->
    <!-- =================================================================== -->
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 20 0 0 0</pose>
      <diffuse>0.85 0.85 0.85 1</diffuse>
      <specular>0.15 0.15 0.15 1</specular>
      <direction>-0.3 0.1 -0.95</direction>
    </light>

    <light type="directional" name="ambient_fill">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 15 0 0 0</pose>
      <diffuse>0.55 0.55 0.55 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <direction>0.3 -0.1 -0.95</direction>
    </light>

    <!-- =================================================================== -->
    <!-- FLOOR ({width:.1f}m x {height:.1f}m MARVEL Exploration Arena)       -->
    <!-- =================================================================== -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>{width + 6.0:.1f} {height + 6.0:.1f}</size>
            </plane>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>100</mu>
                <mu2>50</mu2>
              </ode>
            </friction>
          </surface>
        </collision>
        <visual name="warehouse_floor_visual">
          <pose>0 0 0.001 0 0 0</pose>
          <geometry>
            <box>
              <size>{width:.1f} {height:.1f} 0.002</size>
            </box>
          </geometry>
          <material>
            <ambient>0.78 0.80 0.83 1.0</ambient>
            <diffuse>0.78 0.80 0.83 1.0</diffuse>
            <specular>0.1 0.1 0.1 1.0</specular>
          </material>
        </visual>
      </link>
    </model>

    <!-- =================================================================== -->
    <!-- HOME BASE / DELIVERY ZONE (Visual only, no collision)               -->
    <!-- =================================================================== -->
    <model name="delivery_zone">
      <static>true</static>
      <pose>{dz_x:.2f} {dz_y:.2f} 0.003 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry>
            <box>
              <size>{dz_sx:.2f} {dz_sy:.2f} 0.002</size>
            </box>
          </geometry>
          <material>
            <ambient>0.0 0.65 0.85 0.9</ambient>
            <diffuse>0.0 0.65 0.85 0.9</diffuse>
            <specular>0.2 0.2 0.2 1.0</specular>
          </material>
        </visual>
      </link>
    </model>

    <!-- =================================================================== -->
    <!-- OUTER WALLS (Interior: X in [{wx_min:.1f}, {wx_max:.1f}], Y in [{wy_min:.1f}, {wy_max:.1f}]) -->
    <!-- =================================================================== -->
    <model name="outer_walls">
      <static>true</static>
      <link name="link">
        <collision name="north_wall_col">
          <pose>0.0 {wy_max + wall_t / 2.0:.2f} {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{outer_x_span:.2f} {wall_t:.2f} {wall_h:.2f}</size></box></geometry>
        </collision>
        <visual name="north_wall_vis">
          <pose>0.0 {wy_max + wall_t / 2.0:.2f} {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{outer_x_span:.2f} {wall_t:.2f} {wall_h:.2f}</size></box></geometry>
          <material>
            <ambient>0.62 0.65 0.70 1.0</ambient>
            <diffuse>0.62 0.65 0.70 1.0</diffuse>
          </material>
        </visual>

        <collision name="south_wall_col">
          <pose>0.0 {wy_min - wall_t / 2.0:.2f} {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{outer_x_span:.2f} {wall_t:.2f} {wall_h:.2f}</size></box></geometry>
        </collision>
        <visual name="south_wall_vis">
          <pose>0.0 {wy_min - wall_t / 2.0:.2f} {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{outer_x_span:.2f} {wall_t:.2f} {wall_h:.2f}</size></box></geometry>
          <material>
            <ambient>0.62 0.65 0.70 1.0</ambient>
            <diffuse>0.62 0.65 0.70 1.0</diffuse>
          </material>
        </visual>

        <collision name="east_wall_col">
          <pose>{wx_max + wall_t / 2.0:.2f} 0.0 {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{wall_t:.2f} {height:.2f} {wall_h:.2f}</size></box></geometry>
        </collision>
        <visual name="east_wall_vis">
          <pose>{wx_max + wall_t / 2.0:.2f} 0.0 {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{wall_t:.2f} {height:.2f} {wall_h:.2f}</size></box></geometry>
          <material>
            <ambient>0.62 0.65 0.70 1.0</ambient>
            <diffuse>0.62 0.65 0.70 1.0</diffuse>
          </material>
        </visual>

        <collision name="west_wall_col">
          <pose>{wx_min - wall_t / 2.0:.2f} 0.0 {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{wall_t:.2f} {height:.2f} {wall_h:.2f}</size></box></geometry>
        </collision>
        <visual name="west_wall_vis">
          <pose>{wx_min - wall_t / 2.0:.2f} 0.0 {wall_z:.2f} 0 0 0</pose>
          <geometry><box><size>{wall_t:.2f} {height:.2f} {wall_h:.2f}</size></box></geometry>
          <material>
            <ambient>0.62 0.65 0.70 1.0</ambient>
            <diffuse>0.62 0.65 0.70 1.0</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- =================================================================== -->
    <!-- INTERIOR ROOM DIVIDERS & OBSTACLES (Synced with colony_config)      -->
    <!-- =================================================================== -->
{obstacles_xml}

  </world>
</sdf>
"""


def write_warehouse_sdf(output_path: str) -> str:
    """Write rendered warehouse.sdf to output_path."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(render_warehouse_sdf())
    print(f'Generated world SDF: {output_path}')
    return output_path


if __name__ == '__main__':
    default_out = os.path.abspath(
        os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'worlds', 'warehouse.sdf')
    )
    parser = argparse.ArgumentParser(description='Generate Colony-OS MARVEL warehouse.sdf.')
    parser.add_argument('--output', default=default_out, help='Target SDF path.')
    args = parser.parse_args()
    write_warehouse_sdf(args.output)
