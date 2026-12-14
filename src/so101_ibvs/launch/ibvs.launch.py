"""Visual-servoing nodes. Works on any robot that offers the same topics."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory("so101_ibvs")
    common = [os.path.join(share, "config", "ibvs.yaml"),
              {"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}]
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("frontend", default_value="aliked_lightglue"),
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="so101_ibvs", executable="matcher", name="ibvs_matcher", output="screen",
             parameters=common + [{"frontend": LaunchConfiguration("frontend")}]),
        Node(package="so101_ibvs", executable="servo", name="ibvs_servo", output="screen",
             parameters=common),
        Node(package="so101_ibvs", executable="viz", name="ibvs_viz", parameters=common),
        Node(package="rviz2", executable="rviz2", arguments=["-d", os.path.join(share, "config", "ibvs.rviz")],
             parameters=common, condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
