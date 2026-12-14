"""Gazebo, robot, controllers and bridges (no visual servoing)."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler,
                            SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup = get_package_share_directory("so101_bringup")
    description = get_package_share_directory("so101_description")
    controllers = os.path.join(bringup, "config", "controllers.yaml")
    sim_time = {"use_sim_time": True}

    robot_description = ParameterValue(Command([
        "xacro ", os.path.join(description, "urdf", "so101.urdf.xacro"),
        " sim:=true controllers_file:=", controllers]), value_type=str)

    resources = os.pathsep.join(filter(None, [
        os.path.dirname(description), os.path.join(bringup, "models"),
        os.environ.get("GZ_SIM_RESOURCE_PATH", "")]))

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={
            "gz_args": [os.path.join(bringup, "worlds", "tabletop.sdf"), " -r -v 2",
                        PythonExpression(["'' if '", LaunchConfiguration("gui"),
                                          "' == 'true' else ' -s --headless-rendering'"
                                          " if '", LaunchConfiguration("egl"), "' == 'true' else ' -s'"])],
            "on_exit_shutdown": "true",
        }.items())

    spawn = Node(package="ros_gz_sim", executable="create", output="screen",
                 arguments=["-topic", "robot_description", "-name", "so101"])
    spawn_controllers = Node(package="controller_manager", executable="spawner", output="screen",
                             arguments=["joint_state_broadcaster", "arm_position_controller",
                                        # The 5 s defaults are too short on a busy machine.
                                        "--switch-timeout", "60", "--service-call-timeout", "60"],
                             parameters=[sim_time])

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="Show the Gazebo window"),
        DeclareLaunchArgument("egl", default_value="false",
                              description="Render through EGL when there is no display at all"),
        DeclareLaunchArgument("observer", default_value="true",
                              description="Bridge the third-person camera"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resources),
        gazebo,
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[sim_time, {"robot_description": robot_description}]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
             parameters=[sim_time, {"config_file": os.path.join(bringup, "config", "bridge.yaml")}]),
        Node(package="ros_gz_image", executable="image_bridge", name="wrist_image_bridge",
             arguments=["/camera/image_raw"], parameters=[sim_time]),
        Node(package="ros_gz_image", executable="image_bridge", name="observer_image_bridge",
             arguments=["/observer/image_raw"], parameters=[sim_time],
             condition=IfCondition(LaunchConfiguration("observer"))),
        spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[spawn_controllers])),
    ])
