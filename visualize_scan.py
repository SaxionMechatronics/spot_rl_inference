# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""Test the obstacle scan: stand spot up, map the obstacles, power off and plot the result.

usage: python visualize_scan.py ROBOT_IP [--scan_time 3] [--save scan.png]
"""

import argparse

import bosdyn.client.util
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from spot.spot import Spot


def to_world(odom_tform_world, x, y):
    """odom (x, y) arrays -> world (x, y) arrays"""
    M = odom_tform_world.inverse().to_matrix()
    return M[0, 0] * x + M[0, 1] * y + M[0, 3], M[1, 0] * x + M[1, 1] * y + M[1, 3]


def plot_scan(obstacle_map, obstacles_odom, odom_tform_world, save_path=None, show=True):
    """plot the merged obstacle map and the obstacles in the world frame (spot at 0, 0)

    arguments
    save_path -- also save the plot to this file (e.g. "scan.png")
    show -- open a window; this blocks until the window is closed
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # map cells seen as obstacle, shaded by how many grids saw them
    if obstacle_map is not None and obstacle_map.origin is not None:
        my, mx = np.nonzero(obstacle_map.hits)
        res = obstacle_map.resolution
        x = obstacle_map.origin[0] + (mx + 0.5) * res
        y = obstacle_map.origin[1] + (my + 0.5) * res
        wx, wy = to_world(odom_tform_world, x, y)
        sc = ax.scatter(wx, wy, c=obstacle_map.hits[my, mx], s=4, marker="s", cmap="Greys",
                        vmin=0, vmax=max(obstacle_map.grids_added, 1))
        fig.colorbar(sc, ax=ax, shrink=0.7, label="grids that saw an obstacle here")

    # obstacles as circles
    if len(obstacles_odom):
        ox, oy = to_world(odom_tform_world, obstacles_odom[:, 0], obstacles_odom[:, 1])
        for i, (cx, cy, r) in enumerate(zip(ox, oy, obstacles_odom[:, 2])):
            ax.add_patch(Circle((cx, cy), r, fill=False, color="tab:red", lw=2))
            ax.plot(cx, cy, "x", color="tab:red")
            ax.annotate(f"{i}: ({cx:+.2f}, {cy:+.2f}) r={r:.2f}", (cx, cy),
                        textcoords="offset points", xytext=(8, 8), fontsize=8, color="tab:red",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    # spot at the origin, arrow along its heading (world x)
    ax.add_patch(plt.Rectangle((-0.55, -0.25), 1.1, 0.5, fill=False, color="tab:blue", lw=2))
    ax.arrow(0, 0, 0.6, 0, width=0.03, color="tab:blue", length_includes_head=True)
    ax.text(0, -0.4, "Spot", color="tab:blue", ha="center")

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("world x (m) - spot's heading")
    ax.set_ylabel("world y (m) - spot's left")
    n_grids = obstacle_map.grids_added if obstacle_map is not None else 0
    ax.set_title(f"Obstacle scan: {len(obstacles_odom)} obstacles from {n_grids} grids")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"saved {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    bosdyn.client.util.add_base_arguments(parser)
    parser.add_argument("--scan_time", type=float, default=3.0)
    parser.add_argument("--save", type=str, default=None, help="also save the plot to this file")
    options = parser.parse_args()

    spot = Spot(options)
    with spot.lease_keep_alive():
        try:
            spot.power_on()
            spot.stand(0.0)
            obstacles_odom, odom_tform_world = spot.get_obstacle_map(scan_time=options.scan_time)
        finally:
            spot.power_off()

    plot_scan(spot.last_obstacle_map, obstacles_odom, odom_tform_world, options.save)
    return True


if __name__ == "__main__":
    main()
