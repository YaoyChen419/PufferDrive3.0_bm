"""Structural checks and map coverage summaries for static Drive outputs."""

from collections import Counter
import math


def _ratio(count, total):
    return count / total if total else None


def _union_length(intervals):
    end = total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def boundary_coverage(canonical, projection, index):
    exported = {item.source_feature_id: projection["roads"][item.road_idx]["type"] for item in index.roads}
    sides = []
    for lane in canonical.lanes:
        if lane.lane_id not in exported or not lane.is_vehicle_spawnable:
            continue
        arc = lane.cumulative_length_xy_m
        for name, relations in (("left", lane.left_boundaries), ("right", lane.right_boundaries)):
            linked, edge, unresolved = [], [], []
            for segment in relations:
                start = segment.lane_range.start_index
                end = segment.lane_range.end_index
                kind = exported.get(segment.boundary_id)
                if kind is None or start is None or end is None or not 0 <= start <= end < len(arc):
                    unresolved.append({"boundary_id": str(segment.boundary_id) if segment.boundary_id is not None else None,
                                       "start_index": start, "end_index": end})
                    continue
                interval = (arc[start], arc[end])
                linked.append(interval)
                if kind in (21, 22):
                    edge.append(interval)
            sides.append(dict(lane_id=str(lane.lane_id), side=name, length_m=arc[-1],
                              linked_boundary_m=_union_length(linked), linked_road_edge_m=_union_length(edge),
                              unresolved_references=unresolved))
    length = sum(side["length_m"] for side in sides)
    linked_m = sum(side["linked_boundary_m"] for side in sides)
    edge_m = sum(side["linked_road_edge_m"] for side in sides)
    return dict(
        metric="Lane-side XY arc length directly linked to an exported source boundary",
        physical_edge_metric="Subset linked to an exported RoadEdge (outside edge or median); interior lane sides need not have RoadEdge",
        vehicle_lane_sides=len(sides), lane_side_m=length, linked_boundary_m=linked_m, linked_road_edge_m=edge_m,
        linked_boundary_fraction=_ratio(linked_m, length), linked_road_edge_fraction=_ratio(edge_m, length),
        sides_without_linked_boundary=sum(not s["linked_boundary_m"] for s in sides),
        sides_without_linked_road_edge=sum(not s["linked_road_edge_m"] for s in sides),
        unresolved_reference_count=sum(len(s["unresolved_references"]) for s in sides),
        lanes=sides,
    )


def validate_bin(data):
    roads, traffic = data["roads"], data["traffic"]
    lanes = {r["id"] for r in roads if 0 <= r["type"] <= 9}
    for position, road in enumerate(roads):
        if road["id"] != position or road["S"] < 2:
            raise ValueError(f"Invalid road record at {position}")
        for column in ("x", "y", "z", "headings"):
            if len(road[column]) != road["S"] or not all(map(math.isfinite, road[column])):
                raise ValueError(f"Non-finite or invalid road {position} column {column}")
        if any(a == b for a, b in zip(zip(road["x"], road["y"]), zip(road["x"][1:], road["y"][1:]))):
            raise ValueError(f"Zero-length segment in road {position}")
        if position in lanes:
            if not all(i in lanes for i in (*road["entry_lanes"], *road["exit_lanes"])):
                raise ValueError(f"Invalid successor or predecessor in road {position}")
            arc = road["cum_lengths"]
            if (not math.isfinite(road["speed_limit"]) or road["speed_limit"] < 0
                    or len(arc) != road["S"] or not all(map(math.isfinite, arc))
                    or arc[0] != 0 or arc[-1] != road["length"]
                    or any(a >= b for a, b in zip(arc, arc[1:]))):
                raise ValueError(f"Invalid speed limit or arc length in road {position}")
    for position, value in enumerate(traffic):
        if (value["id"] != position or not value["controlled_lanes"]
                or not all(i in lanes for i in value["controlled_lanes"])
                or len(value["stop_line"]) != 6
                or value["stop_line"][:2] == value["stop_line"][3:5]
                or not all(map(math.isfinite, (*value["stop_line"], value["heading"])))):
            raise ValueError(f"Invalid traffic control record at {position}")
    graph = data["lane_graph"]
    n = graph["n"]
    if set(graph["lane_ids"]) != lanes or len(lanes) != n or len(graph["distances"]) != n * n:
        raise ValueError("Invalid lane graph shape or lane references")
    # Positive infinity is the native non-reachability sentinel.
    if any(math.isnan(d) or d < 0 for d in graph["distances"]) or any(
            graph["distances"][i*n+i] != 0 for i in range(n)):
        raise ValueError("Invalid lane graph distance")
    if (data["has_zone_section"] and not data["has_width_section"]) or (
            data["has_width_section"] and not data["has_phase_section"]):
        raise ValueError("Optional BIN sections must be a contiguous prefix")


def _valid_range(value, points):
    start, end = value.start_index, value.end_index
    return start is not None and end is not None and 0 <= start <= end < len(points)


def conversion_report(canonical, projection, index, notes, bin_size):
    lanes = {lane.lane_id: lane for lane in canonical.lanes}
    existing = [projection["roads"][i] for i in index.graph_road_indices]
    successors = [(lane.lane_id, other) for lane in lanes.values() for other in lane.successor_lanes]
    predecessors = [(other, lane.lane_id) for lane in lanes.values() for other in lane.predecessor_lanes]
    neighbors = [(lane, item) for lane in lanes.values() for item in (*lane.left_neighbors, *lane.right_neighbors)]
    valid_neighbors = sum(
        item.lane_id in lanes and _valid_range(item.self_range, lane.centerline)
        and _valid_range(item.neighbor_range, lanes[item.lane_id].centerline) for lane, item in neighbors
    )
    graph = projection["lane_graph"]
    n = graph["n"]
    speed_valid = sum(lane.speed_limit_mps is not None for lane in lanes.values())
    exported_speed_valid = sum(road["speed_limit"] > 0 for road in existing)
    point_count = sum(road["S"] for road in projection["roads"])
    lane_points = sum(road["S"] for road in existing)
    road_count = len(projection["roads"])
    graph_bytes = 4 * n * n
    # Payload estimate excludes heap allocator overhead, padded structs, grid and cache arrays.
    native_arrays = (graph_bytes + 4 * (n + road_count) + point_count * 16 + lane_points * 8
                     + 4 * sum(len(r["entry_lanes"]) + len(r["exit_lanes"]) for r in existing))
    return dict(
        source_lanes=len(lanes), source_lane_types=dict(Counter(str(l.lane_type) for l in lanes.values())),
        exported_lanes=n, exported_spawnable_lanes=sum(r["type"] in (1, 2) for r in existing),
        degenerate_source_lanes=sum(not l.cumulative_length_xy_m or l.cumulative_length_xy_m[-1] == 0
                                    for l in lanes.values()),
        source_duplicate_lane_xy_points=sum(a[:2] == b[:2] for l in lanes.values()
                                            for a, b in zip(l.centerline, l.centerline[1:])),
        source_successor_references=len(successors),
        source_successor_valid_fraction=_ratio(sum(b in lanes for _, b in successors), len(successors)),
        source_predecessor_references=len(predecessors),
        source_predecessor_valid_fraction=_ratio(sum(a in lanes for a, _ in predecessors), len(predecessors)),
        exported_connections=sum(len(r["exit_lanes"]) for r in existing),
        source_neighbors=len(neighbors), source_neighbor_valid_fraction=_ratio(valid_neighbors, len(neighbors)),
        source_boundaries=dict(Counter(b.kind for b in canonical.boundaries)),
        no_boundary_geometry_invented=True,
        exported_road_lines=sum(10 <= r["type"] <= 19 for r in projection["roads"]),
        exported_road_edges=sum(r["type"] in (21, 22) for r in projection["roads"]),
        exported_traffic_controls=len(projection["traffic"]),
        speed_limit=dict(source_known=speed_valid, source_unknown=len(lanes)-speed_valid,
                         source_known_fraction=_ratio(speed_valid, len(lanes)),
                         exported_known=exported_speed_valid, exported_unknown=n-exported_speed_valid,
                         exported_unknown_fraction=_ratio(n-exported_speed_valid, n),
                         bin_unknown=0, native_fallback_mps=15.0),
        graph_nodes=n, graph_unreachable=sum(math.isinf(x) for x in graph["distances"]),
        graph_unreachable_fraction=_ratio(sum(math.isinf(x) for x in graph["distances"]), n*n),
        bin_bytes=bin_size, native_graph_matrix_bytes=graph_bytes,
        native_core_array_payload_bytes=native_arrays,
        native_memory_estimate_scope="coordinate arrays, lane widths and arcs, adjacency lists, and lane graph only",
        optional_bin_sections=[],
        **notes,
    )
