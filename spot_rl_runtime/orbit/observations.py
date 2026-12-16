# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

import math
from operator import sub

import numpy as np
from bosdyn.api import robot_state_pb2
from orbit.orbit_configuration import OrbitConfig
from orbit.orbit_constants import ordered_joint_names_orbit
from spatialmath import UnitQuaternion
from spot.constants import ordered_joint_names_bosdyn
from utils.dict_tools import dict_to_list, find_ordering, reorder

# single-obstacle landing policy: values it was trained with
OBSTACLE_RADIUS = 0.30
OBSTACLE_MAX_DISTANCE = 2.8
NO_OBSTACLE = (3.0, 0.0)


def get_base_linear_velocity(state: robot_state_pb2.RobotStateStreamResponse):
    """calculate linear velocity of spots base in the base frame from data
    available in spots state update.  note spot gives velocity in odom frame
    so we need to rotate it to current estimated pose of the base

    arguments
    state -- proto msg from spot containing data on the robots state
    """
    msg = state.kinematic_state.velocity_of_body_in_odom.linear

    odom_r_base_msg = state.kinematic_state.odom_tform_body.rotation
    scalar = odom_r_base_msg.w
    vector = [odom_r_base_msg.x, odom_r_base_msg.y, odom_r_base_msg.z]
    odom_r_base = UnitQuaternion(scalar, vector)

    velocity_odom = [msg.x, msg.y, msg.z]
    velocity_base = odom_r_base.inv() * velocity_odom

    return velocity_base.tolist()


def get_base_angular_velocity(state: robot_state_pb2.RobotStateStreamResponse):
    """calculate angular velocity of spots base in the base frame from data
    available in spots state update.  note spot gives velocity in odom frame
    so we need to rotate it to current estimated pose of the base

    arguments
    state -- proto msg from spot containing data on the robots state
    """
    msg = state.kinematic_state.velocity_of_body_in_odom.angular

    odom_r_base_msg = state.kinematic_state.odom_tform_body.rotation
    scalar = odom_r_base_msg.w
    vector = [odom_r_base_msg.x, odom_r_base_msg.y, odom_r_base_msg.z]
    odom_r_base = UnitQuaternion(scalar, vector)

    angular_velocity_odom = [msg.x, msg.y, msg.z]
    angular_velocity_base = odom_r_base.inv() * angular_velocity_odom

    return angular_velocity_base.tolist()


def get_projected_gravity(state: robot_state_pb2.RobotStateStreamResponse):
    """calculate direction of gravity in spots base frame
        the assumption here is that the odom frame Z axis is opposite gravity
        this is the case if spots body is parallel to the floor when turned on

    arguments
    state -- proto msg from spot containing data on the robots state
    """
    odom_r_base_msg = state.kinematic_state.odom_tform_body.rotation

    scalar = odom_r_base_msg.w
    vector = [odom_r_base_msg.x, odom_r_base_msg.y, odom_r_base_msg.z]
    odom_r_base = UnitQuaternion(scalar, vector)

    gravity_odom = [0, 0, -1]
    gravity_base = odom_r_base.inv() * gravity_odom
    return gravity_base.tolist()


def get_joint_positions(state: robot_state_pb2.RobotStateStreamResponse, config: OrbitConfig):
    """get joint position from spots state update a reformat for orbit by
    reordering to match orbits expectation and shifting so 0 position is the
    same as was used in training

    arguments
    state -- proto msg from spot containing data on the robots state
    config -- dataclass with values loaded from orbits training data
    """

    spot_to_orbit = find_ordering(ordered_joint_names_bosdyn, ordered_joint_names_orbit)
    pos = reorder(state.joint_states.position, spot_to_orbit)
    default_joints = dict_to_list(config.default_joints, ordered_joint_names_orbit)
    pos = list(map(sub, pos, default_joints))
    return pos


def get_joint_velocity(state: robot_state_pb2.RobotStateStreamResponse):
    """get joint velocity from spots state update a reformat for orbit by
    reordering to match orbits expectation

    arguments
    state -- proto msg from spot containing data on the robots state
    """
    spot_to_orbit = find_ordering(ordered_joint_names_bosdyn, ordered_joint_names_orbit)
    vel = reorder(state.joint_states.velocity, spot_to_orbit)
    return vel


def get_obstacle_position(state: robot_state_pb2.RobotStateStreamResponse, obstacles_odom):
    """position of the nearest obstacle relative to spot, as observed by the obstacle landing policy

    x is along spots heading and y to its left, both on the floor plane. the heading is the swing-twist yaw,
    which unlike the euler yaw is well defined in the handstand (90 deg pitch)

    arguments
    state -- proto msg from spot containing data on the robots state
    obstacles_odom -- array (n, 3), rows [x, y, radius] in the odom frame. the radius is not used: the policy
                      assumes OBSTACLE_RADIUS

    return [dx, dy] (m), or NO_OBSTACLE if there is no obstacle within OBSTACLE_MAX_DISTANCE
    """
    obstacles = np.asarray(obstacles_odom, dtype=float).reshape(-1, 3)
    if len(obstacles) == 0:
        return list(NO_OBSTACLE)

    odom_t_base = state.kinematic_state.odom_tform_body
    x = obstacles[:, 0] - odom_t_base.position.x
    y = obstacles[:, 1] - odom_t_base.position.y
    distance = np.hypot(x, y)
    nearest = int(np.argmin(distance))
    if distance[nearest] > OBSTACLE_MAX_DISTANCE:
        return list(NO_OBSTACLE)

    yaw = 2.0 * math.atan2(odom_t_base.rotation.z, odom_t_base.rotation.w)
    c, s = math.cos(yaw), math.sin(yaw)
    x, y = float(x[nearest]), float(y[nearest])
    return [c * x + s * y, -s * x + c * y]
