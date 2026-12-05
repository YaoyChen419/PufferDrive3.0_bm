"""Build diagnostic lane routes on a copy of a native BIN for rule-only rollouts."""
import heapq
import json
import numpy as np
from data_utils.mirror_map_bin import read_bin, write_bin


def add_rule_routes(source, destination, report_path):
    data = read_bin(source)
    lanes = {r["id"]: r for r in data["roads"] if 0 <= r["type"] <= 9 and r["S"] >= 2}
    starts, deltas, ids = [], [], []
    for idx, road in lanes.items():
        xy = np.column_stack((road["x"], road["y"]))
        d = np.diff(xy, axis=0)
        valid = np.linalg.norm(d, axis=1) > 1e-5
        starts.extend(xy[:-1][valid])
        deltas.extend(d[valid])
        ids.extend([idx] * int(valid.sum()))
    p, d, ids = np.asarray(starts), np.asarray(deltas), np.asarray(ids)
    if not len(p):
        raise ValueError("No usable lane segments")
    norm2 = (d*d).sum(axis=1)
    directions = d / np.sqrt(norm2)[:, None]

    def candidates(xy, yaw):
        rel = xy - p
        t = np.clip((rel*d).sum(axis=1)/norm2, 0, 1)
        dist = np.linalg.norm(rel-t[:,None]*d, axis=1)
        align = directions @ np.array([np.cos(yaw), np.sin(yaw)])
        score = dist + 2*(1-align)
        found = {}
        for j in np.argsort(score):
            if dist[j] > 5 or align[j] < .5:
                continue
            idx = int(ids[j])
            if idx not in found:
                found[idx] = float(score[j])
            if len(found) == 5:
                break
        return found

    def path(a, b):
        q = [(0., a, (a,))]
        visited = set()
        while q:
            cost, i, route = heapq.heappop(q)
            if i in visited:
                continue
            visited.add(i)
            if i == b:
                return cost, list(route)
            for j in lanes[i]["exit_lanes"]:
                if j in lanes and j not in visited:
                    heapq.heappush(q, (cost + max(.01, lanes[j]["length"]), j, route+(j,)))
        return None

    rows = []
    for a in data["agents"]:
        if a["type"] != 1:
            continue
        col = a["cols"]
        valid = np.flatnonzero(col["valid"])
        if not len(valid) or valid[0] != 0:
            rows.append(dict(agent=a["id"], status="not_valid_at_start"))
            continue
        i, j = int(valid[0]), int(valid[-1])
        start = candidates(np.array([col["x"][i], col["y"][i]]), col["h"][i])
        goal = candidates(np.array([col["x"][j], col["y"][j]]), col["h"][j])
        best = None
        for s, ss in start.items():
            for g, gs in goal.items():
                result = path(s, g)
                if result is None:
                    continue
                cost, route = result
                rank = ss + gs + .01*cost
                if best is None or rank < best[0]:
                    best = rank, route
        if best is not None:
            route = best[1]
            status = "connected_goal"
        elif start:
            route = [min(start, key=start.get)]
            status = "start_lane_only_goal_unreachable"
        else:
            rows.append(dict(agent=a["id"], status="no_start_lane"))
            continue
        a["route"] = route
        a["route_gt_len"] = len(route)
        rows.append(dict(agent=a["id"], status=status, route=route))
    write_bin(data, destination)
    report_path.write_text(json.dumps(rows, indent=2))
    print("Route diagnostic:", {s: sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})})
    return rows
