# Copyright (c) 2024 Boston Dynamics AI Institute LLC. All rights reserved.
"""Obstacle map from spot's obstacle_distance local grid.

ObstacleMap merges many obstacle_distance grids into one map of the floor in the odom
frame and turns it into obstacles [x, y, radius]. The grid decoding functions
(get_numpy_data_type, expand_data_by_rle_count, unpack_grid) are from the Spot SDK
visualizer example.
"""

import os

import numpy as np
from bosdyn.api import local_grid_pb2
from bosdyn.client.frame_helpers import ODOM_FRAME_NAME, get_a_tform_b
from scipy import ndimage


# --- local grid decoding, from the Spot SDK visualizer example ---


def get_numpy_data_type(local_grid_proto):
    """Convert the cell format of the local grid proto to a numpy data type."""
    if local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_UINT16:
        return np.uint16
    elif local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_INT16:
        return np.int16
    elif local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_UINT8:
        return np.uint8
    elif local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_INT8:
        return np.int8
    elif local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_FLOAT64:
        return np.float64
    elif local_grid_proto.cell_format == local_grid_pb2.LocalGrid.CELL_FORMAT_FLOAT32:
        return np.float32
    else:
        return None


def expand_data_by_rle_count(local_grid_proto, data_type=np.int16):
    """Expand local grid data to full bytes data using the RLE count."""
    cells_pz = np.frombuffer(local_grid_proto.local_grid.data, dtype=data_type)
    cells_pz_full = []
    # For each value of rle_counts, we expand the cell data at the matching index
    # to have that many repeated, consecutive values.
    for i in range(0, len(local_grid_proto.local_grid.rle_counts)):
        for j in range(0, local_grid_proto.local_grid.rle_counts[i]):
            cells_pz_full.append(cells_pz[i])
    return np.array(cells_pz_full)


def unpack_grid(local_grid_proto):
    """Unpack the local grid proto."""
    # Determine the data type for the bytes data.
    data_type = get_numpy_data_type(local_grid_proto.local_grid)
    if data_type is None:
        print('Cannot determine the dataformat for the local grid.')
        return None
    # Decode the local grid.
    if local_grid_proto.local_grid.encoding == local_grid_pb2.LocalGrid.ENCODING_RAW:
        full_grid = np.frombuffer(local_grid_proto.local_grid.data, dtype=data_type)
    elif local_grid_proto.local_grid.encoding == local_grid_pb2.LocalGrid.ENCODING_RLE:
        full_grid = expand_data_by_rle_count(local_grid_proto, data_type=data_type)
    else:
        # Return nothing if there is no encoding type set.
        return None
    # Apply the offset and scaling to the local grid.
    if local_grid_proto.local_grid.cell_value_scale == 0:
        return full_grid
    full_grid_float = full_grid.astype(np.float64)
    full_grid_float *= local_grid_proto.local_grid.cell_value_scale
    full_grid_float += local_grid_proto.local_grid.cell_value_offset
    return full_grid_float


class ObstacleMap:
    """Merge many obstacle_distance grids into one map of the floor in the odom frame.

    Used for the scan before the handstand: while spot stands still, every new grid is
    added, and obstacles() returns everything seen across them. A map cell counts
    as an obstacle once it was inside an obstacle in at least min_hits different grids,
    which filters out one-off noise.
    """

    def __init__(self, resolution: float = 0.05, size: float = 12.0, min_acquisition_time: float = None):
        """
        arguments
        resolution -- map cell size (m)
        size -- map width and height (m), centred on the first grid added
        min_acquisition_time -- if set, skip grids acquired before this robot time (s); used in the
                                handstand to ignore the last grid from before it, which the robot may
                                keep returning if its perception stops updating
        """
        self.resolution = resolution
        self.n = int(round(size / resolution))
        self.hits = np.zeros((self.n, self.n), dtype=np.int32)  # [iy, ix]
        self.origin = None  # odom (x, y) of map cell (0, 0)'s corner
        self.grids_added = 0
        self.grids_stale = 0  # skipped because older than min_acquisition_time
        self.min_acquisition_time = min_acquisition_time
        self._last_time = None

    def add(self, local_grid_response: local_grid_pb2.LocalGridResponse) -> bool:
        """add one obstacle_distance grid. returns False if skipped (duplicate, stale or undecodable)"""
        local_grid = local_grid_response.local_grid
        t = (local_grid.acquisition_time.seconds, local_grid.acquisition_time.nanos)
        if t == self._last_time:
            return False  # same grid returned twice, don't count it again
        if self.min_acquisition_time is not None and t[0] + t[1] * 1e-9 < self.min_acquisition_time:
            # remember it, so the same stale grid returned on every poll is only counted once
            self._last_time = t
            self.grids_stale += 1  # counts each distinct stale grid once
            return False
        dist = unpack_grid(local_grid_response)
        if dist is None:
            return False
        self._last_time = t

        nx, ny = local_grid.extent.num_cells_x, local_grid.extent.num_cells_y
        res = local_grid.extent.cell_size
        dist = dist.reshape(ny, nx)

        odom_tform_grid = get_a_tform_b(
            local_grid.transforms_snapshot, ODOM_FRAME_NAME, local_grid.frame_name_local_grid_data)
        M = odom_tform_grid.to_matrix()

        if self.origin is None:
            # centre the map on the centre of the first grid
            cx = M[0, 0] * nx * res / 2 + M[0, 1] * ny * res / 2 + M[0, 3]
            cy = M[1, 0] * nx * res / 2 + M[1, 1] * ny * res / 2 + M[1, 3]
            half = self.n * self.resolution / 2
            self.origin = (cx - half, cy - half)

        # obstacle cell centres: grid frame -> odom -> map cell
        iy, ix = np.nonzero(dist <= 0.0)
        gx, gy = (ix + 0.5) * res, (iy + 0.5) * res
        ox = M[0, 0] * gx + M[0, 1] * gy + M[0, 3]
        oy = M[1, 0] * gx + M[1, 1] * gy + M[1, 3]
        mx = np.floor((ox - self.origin[0]) / self.resolution).astype(int)
        my = np.floor((oy - self.origin[1]) / self.resolution).astype(int)
        inside = (mx >= 0) & (mx < self.n) & (my >= 0) & (my < self.n)

        # count each map cell at most once per grid
        hit = np.zeros_like(self.hits, dtype=bool)
        hit[my[inside], mx[inside]] = True
        self.hits += hit
        self.grids_added += 1
        return True

    def obstacles(self, min_hits: int = 2, min_cells: int = 1) -> np.ndarray:
        """obstacles in the merged map, as rows [x, y, radius] in odom.

        arguments
        min_hits -- a map cell is an obstacle if seen as one in at least this many grids
        min_cells -- ignore objects smaller than this many map cells
        """
        if self.origin is None:
            return np.zeros((0, 3))
        occupied = self.hits >= min(min_hits, self.grids_added)
        labels, n = ndimage.label(occupied, structure=np.ones((3, 3)))
        res = self.resolution
        objects = []
        for k in range(1, n + 1):
            my, mx = np.nonzero(labels == k)
            if len(mx) < min_cells:
                continue
            x = self.origin[0] + (mx + 0.5) * res
            y = self.origin[1] + (my + 0.5) * res
            cx, cy = x.mean(), y.mean()
            r = np.max(np.hypot(x - cx, y - cy)) + res / np.sqrt(2.0)
            objects.append((cx, cy, r))
        return np.array(objects).reshape(-1, 3)


def to_world(odom_tform_world, x, y):
    """odom (x, y) arrays -> world (x, y) arrays"""
    M = odom_tform_world.inverse().to_matrix()
    return M[0, 0] * x + M[0, 1] * y + M[0, 3], M[1, 0] * x + M[1, 1] * y + M[1, 3]


def save_obstacles(path: os.PathLike, obstacles_odom, odom_tform_world):
    """write the scanned obstacles to a csv file, in both the odom and the world frame

    the pose of the world frame in odom goes in a second file next to it
    (<stem>_odom_tform_world.csv), so odom_log.csv can be put in the world frame too

    arguments
    obstacles_odom -- array (n, 3), rows [x, y, radius] in the odom frame
    odom_tform_world -- SE3Pose of the world frame in odom
    """
    if obstacles_odom is None or odom_tform_world is None:
        print("no obstacle scan to save")
        return
    obstacles_odom = np.asarray(obstacles_odom, dtype=float).reshape(-1, 3)
    world_x, world_y = to_world(odom_tform_world, obstacles_odom[:, 0], obstacles_odom[:, 1])
    rows = np.column_stack([obstacles_odom, world_x, world_y])
    np.savetxt(path, rows, delimiter=",", comments="", fmt="%.6f",
               header="odom_x,odom_y,radius,world_x,world_y")

    root, _ = os.path.splitext(path)
    p, q = odom_tform_world, odom_tform_world.rot
    np.savetxt(f"{root}_odom_tform_world.csv", np.array([[p.x, p.y, p.z, q.w, q.x, q.y, q.z]]),
               delimiter=",", comments="", fmt="%.6f", header="x,y,z,qw,qx,qy,qz")
    print(f"saved {len(rows)} obstacles to {path}")
