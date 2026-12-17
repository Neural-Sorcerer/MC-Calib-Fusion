"""
Graph
=====

Links things (boards, cameras, objects, camera groups) that were seen together.

Example: camera 0 and camera 1 saw the same board, camera 1 and camera 2 saw another one.
Then camera 0 and camera 2 are also linked, and their relative pose is a chain: 0 <- 1 <- 2.
"""
from __future__ import annotations

# === Standard Libraries ===
import heapq

# === Third-Party Libraries ===
import numpy as np

# === Local ===
from mc_calib.geometry.poses import average_poses


__all__ = ["Graph", "link_by_relative_poses"]


class Graph:
    """Undirected graph with weighted edges."""

    def __init__(self) -> None:
        """Initialize an empty graph."""
        self.edges: dict[int, dict[int, float]] = {}  # vertex -> {neighbor: weight}

    def add_vertex(self, vertex: int) -> None:
        """Add a vertex, nothing happens if it already exists."""
        self.edges.setdefault(vertex, {})

    def add_edge(self, vertex_1: int, vertex_2: int, weight: float) -> None:
        """Add an edge, missing vertices are created."""
        self.add_vertex(vertex_1)
        self.add_vertex(vertex_2)
        self.edges[vertex_1][vertex_2] = weight
        self.edges[vertex_2][vertex_1] = weight

    def connected_components(self) -> list[list[int]]:
        """Return the sorted vertices of each connected part of the graph."""
        components = []
        visited = set()
        for start in sorted(self.edges):
            if start in visited:
                continue
            component, queue = {start}, [start]
            while queue:
                new_vertices = set(self.edges[queue.pop()]) - component
                component |= new_vertices
                queue.extend(new_vertices)
            visited |= component
            components.append(sorted(component))
        return components

    def shortest_path(self, start: int, end: int) -> list[int]:
        """
        Find the path with the smallest sum of weights (Dijkstra algorithm).

        Args:
            start: First vertex
            end: Last vertex

        Returns:
            Vertices from start to end, empty list if there is no path
        """
        queue = [(0.0, start, [start])]
        visited = set()
        while queue:
            distance, vertex, path = heapq.heappop(queue)
            if vertex == end:
                return path
            if vertex in visited:
                continue
            visited.add(vertex)
            for neighbor, weight in self.edges.get(vertex, {}).items():
                if neighbor not in visited:
                    heapq.heappush(queue, (distance + weight, neighbor, path + [neighbor]))
        return []


def link_by_relative_poses(
    vertices: list[int],
    relative_poses: dict[tuple[int, int], list[np.ndarray]],
    quaternion_averaging: bool,
) -> list[dict[int, np.ndarray]]:
    """
    Join things that were seen together and express their poses in one coordinate system.

    Args:
        vertices: Indexes of all things, also of those that were never seen with the others
        relative_poses: (a, b) -> all measurements of the 4x4 pose a_from_b. Both (a, b) and (b, a) are needed
        quaternion_averaging: How to average the measurements, see `average_poses`

    Returns:
        For each connected part: index -> 4x4 pose ref_from_index. The smallest index is the reference
    """
    # More measurements -> smaller weight -> the path prefers this pair
    graph = Graph()
    for vertex in vertices:
        graph.add_vertex(vertex)
    for (a, b), poses in relative_poses.items():
        graph.add_edge(a, b, weight=1 / len(poses))

    mean_poses = {pair: average_poses(poses, quaternion_averaging) for pair, poses in relative_poses.items()}

    linked = []
    for component in graph.connected_components():
        poses_in_ref = {}
        for vertex in component:
            path = graph.shortest_path(component[0], vertex)
            ref_from_vertex = np.eye(4)
            for a, b in zip(path[:-1], path[1:]):
                ref_from_vertex = ref_from_vertex @ mean_poses[a, b]
            poses_in_ref[vertex] = ref_from_vertex
        linked.append(poses_in_ref)
    return linked
