# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.

import argparse
import sys
from pathlib import Path
# from visualize_scan import plot_scan
import bosdyn.client.util
import numpy as np
import orbit.observations as ob
import orbit.orbit_configuration
from orbit.onnx_command_generator import (
    OnnxCommandGenerator,
    OdomRecorder,
    OnnxControllerContext,
    StateHandler,
)
from spot.mock_spot import MockSpot
from spot.obstacle_map import save_obstacles
from spot.spot import Spot
from utils.event_divider import EventDivider


def check_obstacles(command_generator, obstacles_odom):
    """check the scan against what the obstacle landing policy was trained for; raises if there is no scan"""
    if not command_generator.needs_obstacles:
        return
    if obstacles_odom is None:
        raise RuntimeError(
            "this landing policy needs the obstacle scan; it must not start without one")
    for x, y, r in obstacles_odom:
        if r > ob.OBSTACLE_RADIUS + 0.05:
            print(f"WARNING: obstacle at odom ({x:+.2f}, {y:+.2f}) has radius {r:.2f} m; the landing policy "
                  f"assumes {ob.OBSTACLE_RADIUS:.2f} m and may land on its edge")


def main():
    """Command line interface. change that is ok"""
    parser = argparse.ArgumentParser()
    bosdyn.client.util.add_base_arguments(parser)
    parser.add_argument("--policy_file_path", type=Path)
    parser.add_argument("-m", "--mock", action="store_true")
    parser.add_argument(
        "--land_policy_file_path",
        type=Path,
        default=None,
        help="directory with the landing policy.onnx and env_cfg.json; enables landing from the handstand",
    )
    parser.add_argument(
        "--handstand_scan",
        action="store_true",
        help="scan the obstacles again from the handstand, right before landing (spot's obstacle_distance grid); "
             "adds what it finds to the scan from before the handstand",
    )
    options = parser.parse_args()

    conf_file = options.policy_file_path / "env_cfg.json"
    policy_file = options.policy_file_path / "policy.onnx"

    context = OnnxControllerContext()
    config = orbit.orbit_configuration.load_configuration(conf_file)
    print(config)

    state_handler = StateHandler(context)
    print(options.verbose)
    land_policy_file, land_config = None, None
    if options.land_policy_file_path is not None:
        land_config = orbit.orbit_configuration.load_configuration(
            options.land_policy_file_path / "env_cfg.json")
        land_policy_file = options.land_policy_file_path / "policy.onnx"

    command_generator = OnnxCommandGenerator(
        context, config, policy_file, options.verbose, land_policy_file_name=land_policy_file, land_config=land_config
    )

    odom_recorder = OdomRecorder(command_generator)

    def on_state(state):
        state_handler(state)
        odom_recorder(state)

    # 333 Hz state update / 6 => ~56 Hz control updates
    timeing_policy = EventDivider(context.event, 6)

    if options.mock:
        spot = MockSpot()
    else:
        spot = Spot(options)

    handstand_obstacles_odom = None

    with spot.lease_keep_alive():
        try:
            spot.power_on()
            spot.stand(0.0)
            spot.start_state_stream(on_state)
            context.obstacles_odom, context.odom_tform_world = spot.get_obstacle_map()
            # plot_scan(spot.last_obstacle_map, context.obstacles_odom, context.odom_tform_world,
            #           save_path="scan.png")

            check_obstacles(command_generator, context.obstacles_odom)

            if not command_generator.can_land:
                input("Press Enter to start policy...")
                odom_recorder.recording = True
                spot.start_command_stream(command_generator, timeing_policy)
                input("Press Enter to stop...")
                return True

            input("Press Enter to start the handstand...")
            odom_recorder.recording = True
            spot.start_command_stream(command_generator, timeing_policy)

            input("Press Enter to land...")
            if options.handstand_scan:
                print("scanning obstacles from the handstand...")
                handstand_obstacles_odom = spot.scan_obstacles_in_handstand()
                if handstand_obstacles_odom is not None and len(handstand_obstacles_odom):
                    context.obstacles_odom = np.vstack(
                        [context.obstacles_odom, handstand_obstacles_odom])
                    check_obstacles(command_generator, handstand_obstacles_odom)
            command_generator.request_land()
            if command_generator.needs_obstacles:
                dx, dy = ob.get_obstacle_position(context.latest_state, context.obstacles_odom)
                print(f"nearest obstacle: {dx:+.2f} m forward, {dy:+.2f} m left"
                      if (dx, dy) != ob.NO_OBSTACLE else "no obstacle in range")
            print("landing policy in control")

            # hand over from joint control to spot's own stand
            input("Press Enter to stand (once the robot has landed)...")
            spot.stop_command_stream(power_off=False)
            spot.stand(0.0)
            input("Press Enter to sit and power off...")
            return True

        except KeyboardInterrupt:
            print("killed with ctrl-c")

        finally:
            print("stop command stream")
            spot.stop_command_stream()
            print("stop state stream")
            spot.stop_state_stream()
            odom_recorder.save("odom_log.csv")
            save_obstacles("obstacles.csv", context.obstacles_odom, context.odom_tform_world)
            if handstand_obstacles_odom is not None:
                save_obstacles("obstacles_handstand.csv",
                               handstand_obstacles_odom, context.odom_tform_world)
            print("powering off")
            spot.power_off()
            print("all stopped")


if __name__ == "__main__":
    if not main():
        sys.exit(1)
