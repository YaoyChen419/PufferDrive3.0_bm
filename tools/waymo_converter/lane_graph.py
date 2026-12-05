"""Start-to-start shortest distances on the exported longitudinal lane graph."""

import heapq
import math


def _search(roads, start):
    distances = {start: 0.0}
    predecessors = {}
    pending = [(0.0, start)]
    while pending:
        distance, parent = heapq.heappop(pending)
        if distance != distances[parent]:
            continue
        length, successors = roads[parent]
        for child in successors:
            candidate = distance + length
            if candidate < distances.get(child, math.inf):
                distances[child] = candidate
                predecessors[child] = parent
                heapq.heappush(pending, (candidate, child))
    return distances, predecessors


def shortest_paths(roads, start):
    distances, predecessors = _search(roads, start)
    paths = {}
    for goal in distances:
        path = [goal]
        while path[-1] != start:
            path.append(predecessors[path[-1]])
        paths[goal] = tuple(reversed(path))
    return distances, paths


def dense_graph(roads, lane_ids):
    distances = []
    for start in lane_ids:
        row, _ = _search(roads, start)
        distances.extend(row.get(goal, math.inf) for goal in lane_ids)
    return {"n": len(lane_ids), "lane_ids": lane_ids, "distances": distances}
