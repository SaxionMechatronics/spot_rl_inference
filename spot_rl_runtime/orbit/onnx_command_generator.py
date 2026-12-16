# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

import os
from dataclasses import dataclass
from operator import add, mul
from threading import Event
from typing import List, NamedTuple

import numpy as np
import onnxruntime as ort
import orbit.observations as ob
from bosdyn.api import robot_command_pb2
from bosdyn.api.robot_command_pb2 import JointControlStreamRequest
from bosdyn.api.robot_state_pb2 import RobotStateStreamResponse
from bosdyn.util import seconds_to_timestamp, set_timestamp_from_now, timestamp_to_sec
from orbit.orbit_configuration import OrbitConfig
from orbit.orbit_constants import ordered_joint_names_orbit
from spot.constants import DEFAULT_K_Q_P, DEFAULT_K_QD_P, ordered_joint_names_bosdyn
from utils.dict_tools import dict_to_list, find_ordering, reorder


@dataclass
class OnnxControllerContext:
    """data class to hold runtime data needed by the controller"""

    event = Event()
    latest_state = None
    obstacles_odom = None
    odom_tform_world = None
    count = 0


class StateHandler:
    """Class to be used as callback for state stream to put state date
    into the controllers context
    """

    def __init__(self, context: OnnxControllerContext) -> None:
        self._context = context

    def __call__(self, state: RobotStateStreamResponse):
        """make class a callable and handle incoming state stream when called

        arguments
        state -- proto msg from spot containing most recent data on the robots state"""
        self._context.latest_state = state
        self._context.event.set()


class PolicyStep(NamedTuple):
    """one policy step, for logging"""

    step: int  # sent to spot as the user_command_key of the command
    state_time: float  # acquisition time of the state the policy observed (s, robot clock)
    inputs: List[float]  # exactly what went into the policy, 45 or 47 values
    joint_command: List[float]  # joint targets sent to spot (rad), bosdyn order


N_LOGGED_INPUTS = 47
LOG_COLUMNS = (
    ["t", "odom_x", "odom_y", "odom_z", "qw", "qx", "qy", "qz", "vision_x", "vision_y", "vision_z", "landing"]
    # measured by spot at time t
    + [f"pos_{name}" for name in ordered_joint_names_bosdyn]
    + [f"load_{name}" for name in ordered_joint_names_bosdyn]
    # last command spot had received at time t
    + ["received_step", "received_t"]
    # last policy step computed at time t
    + ["step", "step_state_t"]
    + [f"cmd_{name}" for name in ordered_joint_names_bosdyn]
    + [f"in_{name}" for name in ("vx", "vy", "vz", "wx", "wy", "wz", "gx", "gy", "gz")]
    + [f"in_pos_{name}" for name in ordered_joint_names_orbit]
    + [f"in_vel_{name}" for name in ordered_joint_names_orbit]
    + [f"in_action_{name}" for name in ordered_joint_names_orbit]
    + ["in_obstacle_x", "in_obstacle_y"]
)
NO_STEP = [0, float("nan")] + [float("nan")] * (12 + N_LOGGED_INPUTS)


class OdomRecorder:
    """Callback for the state stream that records one row of LOG_COLUMNS per state while recording is True:
    body pose, measured joints, and the inputs and command of the latest policy step

    values that do not exist are nan: the policy columns before the first step, and the obstacle inputs while the
    policy in control does not take them"""

    def __init__(self, command_generator=None) -> None:
        self.rows = []
        self.recording = False
        self._command_generator = command_generator

    def __call__(self, state: RobotStateStreamResponse):
        """record one sample

        arguments
        state -- proto msg from spot containing most recent data on the robots state"""
        if not self.recording:
            return
        ks = state.kinematic_state
        p, q = ks.odom_tform_body.position, ks.odom_tform_body.rotation
        v = ks.vision_tform_body.position
        landing = self._command_generator.landing if self._command_generator is not None else False
        joints, received = state.joint_states, state.last_command
        self.rows.append([timestamp_to_sec(ks.acquisition_timestamp),
                          p.x, p.y, p.z, q.w, q.x, q.y, q.z,
                          v.x, v.y, v.z, int(landing),
                          *joints.position[:12], *joints.load[:12],
                          received.user_command_key, timestamp_to_sec(received.received_timestamp),
                          *self._policy_columns()])

    def _policy_columns(self) -> List[float]:
        """the latest policy step as a list of fixed length"""
        latest = self._command_generator.latest_step if self._command_generator is not None else None
        if latest is None:
            return NO_STEP
        missing = [float("nan")] * (N_LOGGED_INPUTS - len(latest.inputs))
        return [latest.step, latest.state_time, *latest.joint_command, *latest.inputs, *missing]

    def save(self, path: os.PathLike):
        """write the recorded samples to a csv file"""
        if not self.rows:
            print("no odometry recorded")
            return
        np.savetxt(path, np.array(self.rows), delimiter=",", comments="", fmt="%.6f",
                   header=",".join(LOG_COLUMNS))
        print(f"saved {len(self.rows)} samples to {path}")


def print_observations(observations: List[float]):
    """debug function to print out the observation data used as model input

    arguments
    observations -- list of float values ready to be passed into the model
    """
    print("base_linear_velocity:", observations[0:3])
    print("base_angular_velocity:", observations[3:6])
    print("projected_gravity:", observations[6:9])
    print("joint_positions", observations[9:21])
    print("joint_velocity", observations[21:33])
    print("last_action", observations[33:45])
    if len(observations) > 45:
        print("obstacle", observations[45:47])


def check_switch_compatible(config: OrbitConfig, land_config: OrbitConfig):
    """raise if the landing policy cannot take over from the main policy mid-stream

    gains are only sent with the first command of the stream, and actions are mapped to joint targets
    with one scale and offset, so both policies must have been trained with the same values
    """
    mismatched = [
        name
        for name in ("kp", "kd", "default_joints", "action_scale")
        if getattr(config, name) != getattr(land_config, name)
    ]
    if mismatched:
        raise ValueError(
            "landing policy was trained with different "
            + ", ".join(mismatched)
            + " than the main policy; it cannot take over mid-stream"
        )


def takes_obstacle(land_session: ort.InferenceSession) -> bool:
    """whether the landing policy observes the obstacle position after the 45 common observations"""
    n_inputs = land_session.get_inputs()[0].shape[1]
    if n_inputs not in (45, 47):
        raise ValueError(f"landing policy has {n_inputs} inputs; expected 45, or 47 with the obstacle position")
    return n_inputs == 47


class OnnxCommandGenerator:
    """class to be used as generator for spots command stream that executes
    an onnx model and converts the output to a spot command

    optionally holds a second (landing) policy: request_land() hands control to it from the next command on.
    the switch keeps the command stream, gains, start-up ramp and last action, so the landing policy's first
    observation holds the main policy's last action, as in training. a landing policy with 47 inputs also gets the
    position of the nearest obstacle in the context's obstacles_odom"""

    def __init__(
        self,
        context: OnnxControllerContext,
        config: OrbitConfig,
        policy_file_name: os.PathLike,
        verbose: bool,
        land_policy_file_name: os.PathLike = None,
        land_config: OrbitConfig = None,
    ):
        self._context = context
        self._config = config
        self._inference_session = ort.InferenceSession(policy_file_name)
        self._last_action = [0] * 12
        self._count = 1
        self._init_pos = None
        self._init_load = None
        self.verbose = verbose

        self._land_session = None
        self._land_takes_obstacle = False
        if land_policy_file_name is not None:
            check_switch_compatible(config, land_config)
            self._land_session = ort.InferenceSession(land_policy_file_name)
            self._land_takes_obstacle = takes_obstacle(self._land_session)
        self._landing = False
        self.latest_step = None  # PolicyStep, replaced as a whole because the state stream thread reads it

    @property
    def can_land(self) -> bool:
        """whether a landing policy is loaded"""
        return self._land_session is not None

    @property
    def needs_obstacles(self) -> bool:
        """whether the landing policy needs the obstacle scan"""
        return self._land_takes_obstacle

    @property
    def landing(self) -> bool:
        """whether the landing policy is in control"""
        return self._landing

    def request_land(self):
        """hand control to the landing policy from the next command on"""
        if self._land_session is None:
            raise RuntimeError("no landing policy loaded")
        self._landing = True

    def __call__(self):
        """makes class a callable and computes model output for latest controller context

        return proto message to be used in spots command stream
        """

        # cache initial joint position when command stream starts
        if self._init_pos is None:
            self._init_pos = self._context.latest_state.joint_states.position
            self._init_load = self._context.latest_state.joint_states.load

        # extract observation data from latest spot state data
        landing = self._landing  # read once, request_land() is called from another thread
        state = self._context.latest_state
        input_list = self.collect_inputs(state, self._config)
        if landing and self._land_takes_obstacle:
            input_list += ob.get_obstacle_position(state, self._context.obstacles_odom)
        if self.verbose:
            print_observations(input_list)

        # execute model from onnx file
        session = self._land_session if landing else self._inference_session
        input = [np.array(input_list).astype("float32")]
        output = session.run(None, {"obs": input})[0].tolist()[0]
        if self.verbose:
            print("[DEBUG] raw policy output:", [f"{v:+.4f}" for v in output])

        # post process model output apply action scaling and return to spots
        # joint order and offset
        test_scale = min(0.1 * self._count, 1)

        scaled_output = list(map(mul, [self._config.action_scale] * 12, output))
        test_scaled = list(map(mul, [test_scale] * 12, scaled_output))

        default_joints = dict_to_list(self._config.default_joints, ordered_joint_names_orbit)
        shifted_output = list(map(add, test_scaled, default_joints))

        orbit_to_spot = find_ordering(ordered_joint_names_orbit, ordered_joint_names_bosdyn)
        reordered_output = reorder(shifted_output, orbit_to_spot)
        if self.verbose:
            joint_cmds = dict(zip(ordered_joint_names_bosdyn, [
                              f"{v:+.4f}" for v in reordered_output]))
            print(f"[DEBUG] joint pos cmd (spot order): {joint_cmds}")
            print(f"[DEBUG] ramp scale: {test_scale:.2f}, step: {self._count}")
            print("---")

        # generate proto message from target joint positions
        proto = self.create_proto(reordered_output)

        # cache data for history and logging
        self.latest_step = PolicyStep(
            self._count, timestamp_to_sec(state.joint_states.acquisition_timestamp), input_list, reordered_output)
        self._last_action = output
        self._count += 1
        self._context.count += 1

        return proto

    def collect_inputs(self, state: JointControlStreamRequest, config: OrbitConfig):
        """extract observation data from spots current state and format for onnx

        arguments
        state -- proto msg with spots latest state
        config -- model configuration data from orbit

        return list of float values ready to be passed into the model
        """
        observations = []
        observations += ob.get_base_linear_velocity(state)
        observations += ob.get_base_angular_velocity(state)
        observations += ob.get_projected_gravity(state)
        observations += ob.get_joint_positions(state, config)
        observations += ob.get_joint_velocity(state)
        observations += self._last_action
        return observations

    def create_proto(self, pos_command: List[float]):
        """generate a proto msg for spot with a given pos_command

        arguments
        pos_command -- list of joint positions see spot.constants for order

        return proto message to send in spots command stream
        """
        update_proto = robot_command_pb2.JointControlStreamRequest()
        set_timestamp_from_now(update_proto.header.request_timestamp)
        update_proto.header.client_name = "rl_example_client"

        k_q_p = dict_to_list(self._config.kp, ordered_joint_names_bosdyn)
        k_qd_p = dict_to_list(self._config.kd, ordered_joint_names_bosdyn)

        N_DOF = len(pos_command)
        pos_cmd = [0] * N_DOF
        vel_cmd = [0] * N_DOF
        load_cmd = [0] * N_DOF

        for joint_ind in range(N_DOF):
            pos_cmd[joint_ind] = pos_command[joint_ind]
            vel_cmd[joint_ind] = 0
            load_cmd[joint_ind] = 0

        # Fill in gains the first dt
        if self._count == 1:
            update_proto.joint_command.gains.k_q_p.extend(k_q_p)
            update_proto.joint_command.gains.k_qd_p.extend(k_qd_p)

        update_proto.joint_command.position.extend(pos_cmd)
        update_proto.joint_command.velocity.extend(vel_cmd)
        update_proto.joint_command.load.extend(load_cmd)

        observation_time = self._context.latest_state.joint_states.acquisition_timestamp
        end_time = seconds_to_timestamp(timestamp_to_sec(observation_time) + 0.1)
        update_proto.joint_command.end_time.CopyFrom(end_time)

        # Let it extrapolate the command a little
        update_proto.joint_command.extrapolation_duration.nanos = int(5 * 1e6)

        # Set user key for latency tracking
        update_proto.joint_command.user_command_key = self._count
        return update_proto

    def create_proto_hold(self):
        """generate a proto msg that holds spots current pose useful for debugging

        return proto message to send in spots command stream
        """
        update_proto = robot_command_pb2.JointControlStreamRequest()
        update_proto.Clear()
        set_timestamp_from_now(update_proto.header.request_timestamp)
        update_proto.header.client_name = "rl_example_client"

        k_q_p = DEFAULT_K_Q_P[0:12]
        k_qd_p = DEFAULT_K_QD_P[0:12]

        N_DOF = 12
        pos_cmd = [0] * N_DOF
        vel_cmd = [0] * N_DOF
        load_cmd = [0] * N_DOF

        for joint_ind in range(N_DOF):
            pos_cmd[joint_ind] = self._init_pos[joint_ind]
            vel_cmd[joint_ind] = 0
            load_cmd[joint_ind] = self._init_load[joint_ind]

        # Fill in gains the first dt
        if self._count == 1:
            update_proto.joint_command.gains.k_q_p.extend(k_q_p)
            update_proto.joint_command.gains.k_qd_p.extend(k_qd_p)

        update_proto.joint_command.position.extend(pos_cmd)
        update_proto.joint_command.velocity.extend(vel_cmd)
        update_proto.joint_command.load.extend(load_cmd)

        observation_time = self._context.latest_state.joint_states.acquisition_timestamp
        end_time = seconds_to_timestamp(timestamp_to_sec(observation_time) + 0.1)
        update_proto.joint_command.end_time.CopyFrom(end_time)

        # Let it extrapolate the command a little
        update_proto.joint_command.extrapolation_duration.nanos = int(5 * 1e6)

        # Set user key for latency tracking
        update_proto.joint_command.user_command_key = self._count
        return update_proto
