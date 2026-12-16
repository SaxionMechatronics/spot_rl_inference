# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

import time
from threading import Thread
from typing import Callable, List, Sequence

import bosdyn.client
import bosdyn.client.lease
import bosdyn.client.util
from bosdyn import geometry
from bosdyn.api.robot_command_pb2 import JointControlStreamRequest
from bosdyn.api.robot_state_pb2 import RobotStateStreamResponse
from bosdyn.api.local_grid_pb2 import LocalGridResponse
from bosdyn.client.robot_command import (
    RobotCommandBuilder,
    RobotCommandClient,
    RobotCommandStreamingClient,
    blocking_stand,
)
from bosdyn.client.robot_state import RobotStateClient, RobotStateStreamingClient
from bosdyn.client.frame_helpers import BODY_FRAME_NAME, ODOM_FRAME_NAME, get_a_tform_b
from bosdyn.client.math_helpers import Quat, SE3Pose
from spot.obstacle_map import ObstacleMap
from bosdyn.client.local_grid import LocalGridClient


class Spot:
    """wrapper around bosdyn API"""

    def __init__(self, config) -> None:
        """setup spot sdk, connect to robot and confirm estop

        arguments
        config -- arguments for connecting to spot must contain hostname
        """

        self._started_streaming = False
        self._power_off_after_stream = True
        self._activate_thread_stopping = False
        self._command_stream_stopping = False
        self._state_stream_stopping = False
        self._local_grid_stream_stopping = False

        self._activate_thread = None
        self._command_thread = None
        self._state_thread = None
        self._local_grid_thread = None

        bosdyn.client.util.setup_logging(config.verbose)

        self.sdk = bosdyn.client.create_standard_sdk("JointControlClient")

        # Register the non standard api clients
        self.sdk.register_service_client(RobotCommandStreamingClient)
        self.sdk.register_service_client(RobotStateStreamingClient)
        self.robot = self.sdk.create_robot(config.hostname)
        bosdyn.client.util.authenticate(self.robot)
        self.robot.time_sync.wait_for_sync()
        assert not self.robot.is_estopped(), "Robot is estopped. Please use an external E-Stop client."

    def __del__(self):
        """clean up active streams and threads if spot goes out of scope or is deleted"""
        self.stop_command_stream()
        self.stop_state_stream()

    def lease_keep_alive(self):
        """acquire lease and keep it alive as long as return is in scope
        use this function in a with statement around other commands

        return scoped lease
        """
        lease_client = self.robot.ensure_client(
            bosdyn.client.lease.LeaseClient.default_service_name)
        return bosdyn.client.lease.LeaseKeepAlive(lease_client, must_acquire=True, return_at_exit=True)

    def power_on(self):
        """Turn on power to robot's motors."""
        self.robot.logger.info("Powering on robot... This may take several seconds.")
        self.robot.power_on(timeout_sec=20)
        if not self.robot.is_powered_on():
            raise RuntimeError("Robot power on failed.")
        self.robot.logger.info("Robot powered on.")

    def power_off(self):
        """Safely power off the robot (sit then power down). No-op if already off."""
        if self.robot.is_powered_on():
            self.robot.power_off(cut_immediately=False, timeout_sec=20)

    def stand(self, body_height: float = 0.0):
        """Tell spot to stand and block until it is standing

        arguments
        body_height -- controls height of standing as delta from default or 0.525m

        """
        self._command_client = self.robot.ensure_client(RobotCommandClient.default_service_name)
        # Stand the robot
        params = RobotCommandBuilder.mobility_params(
            body_height, footprint_R_body=geometry.EulerZXY())

        blocking_stand(self._command_client, 10, 1.0, params)

    def start_state_stream(self, on_state_update: Callable[[RobotStateStreamResponse], None]):
        """The robot state streaming client will allow us to get the robot's joint and imu information.

        arguments
        on_state_update -- Callable that will be called at ~333Hz with latest state data

        """
        self.robot_state_streaming_client = self.robot.ensure_client(
            RobotStateStreamingClient.default_service_name)
        self._state_thread = Thread(target=self._handle_state_stream, args=[on_state_update])
        self._state_thread.start()

    def stop_state_stream(self):
        """stop listening to state stream updates this will also tell spot to stop sending them"""
        if self._state_thread is not None:
            self._state_stream_stopping = True
            self._state_thread.join()

    def start_local_grid_stream(
        self,
        on_local_grid_update: Callable[[List[LocalGridResponse]], None],
        grid_types: Sequence[str] = ("obstacle_distance",),
        rate_hz: float = 10.0,
    ):
        """Poll the robot's local grids in a background thread.
        There is no streaming RPC for local grids, so we call get_local_grids at rate_hz.

        arguments
        on_local_grid_update -- Callable called at ~rate_hz with the list of LocalGridResponse
                                messages as returned by the robot (one per requested type)
        grid_types -- local grid type names to request
        rate_hz -- polling rate
        """
        self.local_grid_client = self.robot.ensure_client(LocalGridClient.default_service_name)
        self._local_grid_stream_stopping = False
        self._local_grid_thread = Thread(
            target=self._handle_local_grid_stream,
            args=[on_local_grid_update, list(grid_types), rate_hz])
        self._local_grid_thread.start()

    def stop_local_grid_stream(self):
        """stop polling local grids"""
        if self._local_grid_thread is not None:
            self._local_grid_stream_stopping = True
            self._local_grid_thread.join()
            self._local_grid_thread = None

    def start_command_stream(
        self, command_policy: Callable[[None], JointControlStreamRequest], timing_policy: Callable[[None], None]
    ):
        """create command streamt to send joint level commands to spot

            command stream will repeatedly call timing_policy to block until a command should be sent
            and then call command_policy to create one command

        arguments
        command_policy -- Callable that will create one joint command
        timing_policy -- Callable that blocks until the next time a command should be generated

        """
        # Async activate once streaming has started
        self._activate_thread = Thread(target=self.activate)
        self._activate_thread.start()

        self._command_thread = Thread(target=self._run_command_stream, args=[
                                      command_policy, timing_policy])
        self._command_thread.start()

    def stop_command_stream(self, power_off: bool = True):
        """Stop sending joint commands robot will revert to bosdyns standing controller

        arguments
        power_off -- safely power off (sit, then off) once the stream has ended; pass False to keep the robot
                     powered, e.g. to hand over to a stand command
        """
        self._power_off_after_stream = power_off
        if self._command_thread is not None:
            self._command_stream_stopping = True
            self._command_thread.join()

        if self._activate_thread is not None:
            self._activate_thread_stopping = True
            self._activate_thread.join()

    def _handle_state_stream(self, on_state_update: Callable[[RobotStateStreamResponse], None]):
        """private function to be run in state stream thread
            listens for state steam events and calls users callback

        arguments
        on_state_update -- callback supplied to start_state_stream
        """
        for state in self.robot_state_streaming_client.get_robot_state_stream():
            on_state_update(state)

            if self._state_stream_stopping:
                return

    def _handle_local_grid_stream(
        self,
        on_local_grid_update: Callable[[List[LocalGridResponse]], None],
        grid_types: List[str],
        rate_hz: float,
    ):
        """private function to be run in local grid thread
            polls get_local_grids at rate_hz and passes the raw responses to the users callback

        arguments
        on_local_grid_update -- callback supplied to start_local_grid_stream
        grid_types -- local grid type names to request
        rate_hz -- polling rate
        """
        period = 1.0 / rate_hz
        while not self._local_grid_stream_stopping:
            t0 = time.monotonic()
            try:
                responses = self.local_grid_client.get_local_grids(grid_types)
            except bosdyn.client.Error as e:
                # RpcError: communication problem; ResponseError (from common_header_errors):
                # the robot answered with an error in the response header
                self.robot.logger.warning(f"Local grid request failed: {e}")
            else:
                on_local_grid_update(responses)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _run_command_stream(
        self, command_policy: Callable[[None], JointControlStreamRequest], timing_policy: Callable[[None], None]
    ):
        """private function to be run in command stream thread handles opening grpc
            stream

        arguments
        command_policy -- callback supplied to start_command_stream to create commands
        timing_policy -- callback supplied to start_command_stream to control timing
        """

        self._command_streaming_client = self.robot.ensure_client(
            RobotCommandStreamingClient.default_service_name)

        try:
            self.robot.logger.info("Starting command stream")
            res = self._command_streaming_client.send_joint_control_commands(
                self._command_stream_loop(command_policy, timing_policy)
            )
            print(res)
        finally:
            self._activate_thread_stopping = True

            if self._activate_thread:
                self._activate_thread.join()

        if not self._power_off_after_stream:
            self.robot.logger.info("Command stream ended, robot stays powered on.")
            return

        # Power the robot off. By specifying "cut_immediately=False", a safe power off command
        # is issued to the robot. This will attempt to sit the robot before powering off.
        self.robot.power_off(cut_immediately=False, timeout_sec=20)
        assert not self.robot.is_powered_on(), "Robot power off failed."
        self.robot.logger.info("Robot safely powered off.")

    def _command_stream_loop(
        self, command_policy: Callable[[None], JointControlStreamRequest], timing_policy: Callable[[None], None]
    ):
        """coroutine needed for command stream. repeatedly calls timing_policty
        to block until next dt and then yields the result of command_policy once

        arguments
        command_policy -- callback supplied to start_command_stream to create commands
        timing_policy -- callback supplied to start_command_stream to control timing
        """

        while not self._command_stream_stopping:
            if timing_policy():
                yield command_policy()
                self._started_streaming = True
            else:
                print("timing policy timeout")
                return
        print("stopping is True")

    # Method to activate full body joint control through RobotCommand
    def activate(self):
        self._command_client = self.robot.ensure_client(RobotCommandClient.default_service_name)

        # Wait for streaming to start
        while not self._started_streaming:
            time.sleep(0.001)

            if self._activate_thread_stopping:
                return

        # Activate joint control
        self.robot.logger.info("Activating joint control")
        joint_command = RobotCommandBuilder.joint_command()

        try:
            self._command_client.robot_command(joint_command)
        finally:
            # Signal everything else to stop too
            self._activate_thread_stopping = True

    def _collect_obstacle_grids(self, obstacle_map: ObstacleMap, scan_time: float, first_grid_timeout: float):
        """poll obstacle_distance grids into obstacle_map: wait up to first_grid_timeout for the first one,
        then keep adding for scan_time seconds. return True if at least one grid was added"""

        def on_grids(responses):
            for resp in responses:
                if resp.status == 1 and resp.local_grid_type_name == "obstacle_distance":  # STATUS_OK
                    obstacle_map.add(resp)

        self.start_local_grid_stream(on_grids, grid_types=("obstacle_distance",))
        try:
            # wait for the first (fresh) grid, then scan_time more for the map to fill in
            t_end = time.monotonic() + first_grid_timeout
            while obstacle_map.grids_added == 0 and time.monotonic() < t_end:
                time.sleep(0.05)
            if obstacle_map.grids_added == 0:
                return False
            time.sleep(scan_time)
        finally:
            self.stop_local_grid_stream()
        return True

    def get_obstacle_map(self, scan_time: float = 3.0):
        """Map the obstacles around spot from where it stands.

        Spot stays in place. For scan_time seconds every new obstacle_distance grid is
        merged into one map (an obstacle must show up in at least 2 grids, which filters
        out noise). Also fixes the world frame at spot's current pose:
        spot = (0, 0), x axis = spot's heading, z up.

        arguments
        scan_time -- how long to collect grids (s)

        return (obstacles_odom, odom_tform_world)
            obstacles_odom -- array (n, 3), rows [x, y, radius] in the odom frame
            odom_tform_world -- SE3Pose of the world frame in odom
        """
        obstacle_map = ObstacleMap()
        if not self._collect_obstacle_grids(obstacle_map, scan_time, first_grid_timeout=5.0):
            raise RuntimeError("No obstacle_distance grid received from spot.")

        obstacles_odom = obstacle_map.obstacles()
        self.last_obstacle_map = obstacle_map

        # world frame = spot's current pose on the floor plane
        state_client = self.robot.ensure_client(RobotStateClient.default_service_name)
        snapshot = state_client.get_robot_state().kinematic_state.transforms_snapshot
        odom_tform_body = get_a_tform_b(snapshot, ODOM_FRAME_NAME, BODY_FRAME_NAME)
        odom_tform_world = SE3Pose(odom_tform_body.x, odom_tform_body.y, 0.0,
                                   Quat.from_yaw(odom_tform_body.rotation.to_yaw()))

        print(f"Obstacle map: merged {obstacle_map.grids_added} grids, "
              f"found {len(obstacles_odom)} obstacles (odom frame):")
        for x, y, r in obstacles_odom:
            print(f"  x={x:+.2f} y={y:+.2f} r={r:.2f}")
        return obstacles_odom, odom_tform_world

    def scan_obstacles_in_handstand(self, scan_time: float = 1.0, first_grid_timeout: float = 1.0):
        """Scan the obstacles again from the handstand, right before landing.

        Uses spot's own obstacle_distance local grid, like get_obstacle_map, but only grids acquired
        after this call started count: if spot's perception stops updating in the handstand, the
        robot keeps returning the last grid from before it, and that must not pass as a new scan.
        Never raises on a failed scan (the robot is balancing on its front legs): returns None instead
        and the caller lands with the scan it already has. Takes at most first_grid_timeout + scan_time.

        arguments
        scan_time -- how long to collect grids once the first fresh one arrived (s)
        first_grid_timeout -- give up if no fresh grid arrives within this time (s)

        return obstacles_odom -- array (n, 3), rows [x, y, radius] in the odom frame, or None if no fresh
                                 grid arrived
        """
        # grid acquisition times are in robot time: convert the start of the scan with the time sync
        # (started in __init__) so grids from before the scan can be told apart
        t_start = time.time()
        robot_t_start = self.robot.time_sync.robot_timestamp_from_local_secs(t_start)
        obstacle_map = ObstacleMap(min_acquisition_time=robot_t_start.seconds + robot_t_start.nanos * 1e-9)
        self.last_handstand_obstacle_map = obstacle_map
        try:
            got_grids = self._collect_obstacle_grids(obstacle_map, scan_time, first_grid_timeout)
        except bosdyn.client.Error as e:
            # e.g. the local grid client cannot be created; failed polls are already logged by the poll thread
            print(f"Handstand obstacle scan failed: {e}")
            return None

        print(f"Handstand obstacle scan: {obstacle_map.grids_added} fresh grids, {obstacle_map.grids_stale} stale "
              f"grids skipped, {time.time() - t_start:.2f} s")
        if not got_grids:
            print("Handstand obstacle scan: no fresh obstacle_distance grid, spot's perception does not seem to "
                  "update in the handstand")
            return None
        obstacles_odom = obstacle_map.obstacles()
        print(f"Handstand obstacle scan: found {len(obstacles_odom)} obstacles (odom frame):")
        for x, y, r in obstacles_odom:
            print(f"  x={x:+.2f} y={y:+.2f} r={r:.2f}")
        return obstacles_odom
