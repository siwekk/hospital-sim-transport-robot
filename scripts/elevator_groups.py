"""Elevator groups of the Freiburg network and their use by the recorded requests.

Groups are connected components of ELEVATOR edges; the dataset gives the number of
cars of each group in the edge attribute num_resources. Each recorded request is
routed on the network by shortest distance (the router of the simulator) and its
elevator rides are assigned to groups.

Usage: python -I scripts/elevator_groups.py ../../data/raw/freiburg_logistics out.json
"""

from __future__ import annotations

import csv
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import networkx as nx

NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def load(raw: Path) -> tuple[nx.DiGraph, dict[str, int], dict[int, int]]:
    root = ET.parse(raw / "Network.graphml").getroot()
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("g:key", NS)}
    graph = nx.DiGraph()
    data = root.find("g:graph", NS)
    for node in data.findall("g:node", NS):
        attrs = {keys[d.get("key")]: d.text for d in node.findall("g:data", NS)}
        graph.add_node(node.get("id"), level=int(attrs["level"]))
    elevator = nx.Graph()
    cars: dict[str, int] = {}
    for edge in data.findall("g:edge", NS):
        attrs = {keys[d.get("key")]: d.text for d in edge.findall("g:data", NS)}
        s, t = edge.get("source"), edge.get("target")
        graph.add_edge(s, t, distance_m=float(attrs.get("distance", 0.0)),
                       path_type=attrs["path_type"])
        if attrs["path_type"] == "ELEVATOR":
            elevator.add_edge(s, t)
            if "num_resources" in attrs:
                cars[s] = cars[t] = int(attrs["num_resources"])
    group_of: dict[str, int] = {}
    group_cars: dict[int, int] = {}
    components = sorted(nx.connected_components(elevator), key=lambda c: sorted(c)[0])
    for gid, comp in enumerate(components):
        for node in comp:
            group_of[node] = gid
        group_cars[gid] = max(cars.get(n, 1) for n in comp)
    return graph, group_of, group_cars


def rides(graph: nx.DiGraph, group_of: dict[str, int], path: list[str]) -> list[tuple[int, int]]:
    """Elevator rides of a path as (group, floors)."""
    out: list[tuple[int, int]] = []
    previous = False
    for left, right in pairwise(path):
        edge = graph[left][right]
        is_elevator = edge["path_type"] == "ELEVATOR"
        if is_elevator:
            floors = max(1, abs(graph.nodes[left]["level"] - graph.nodes[right]["level"]))
            if previous:
                g, f = out[-1]
                out[-1] = (g, f + floors)
            else:
                out.append((group_of[left], floors))
        previous = is_elevator
    return out


def main() -> None:
    raw, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    graph, group_of, group_cars = load(raw)
    with (raw / "Orders.csv").open(encoding="utf-8") as handle:
        pairs = Counter((r["start_node_id"], r["end_node_id"]) for r in csv.DictReader(handle))
    ride_count: Counter[int] = Counter()
    pair_rides: dict[str, list[tuple[int, int]]] = {}
    for (o, d), n in pairs.items():
        path = nx.shortest_path(graph, o, d, weight="distance_m")
        r = rides(graph, group_of, path)
        pair_rides[f"{o}|{d}"] = r
        for g, _ in r:
            ride_count[g] += n
    total = sum(ride_count.values())
    groups = [{"group": g, "cars": group_cars[g], "rides": ride_count.get(g, 0),
               "share": ride_count.get(g, 0) / total} for g in sorted(group_cars)]
    groups.sort(key=lambda x: -x["rides"])
    cum = 0.0
    for row in groups:
        cum += row["share"]
        row["cumulative"] = cum
    summary = {
        "groups": len(group_cars), "cars": sum(group_cars.values()),
        "requests": sum(pairs.values()), "pairs": len(pairs), "rides": total,
        "groups_used": sum(1 for g in groups if g["rides"] > 0),
        "cars_in_used_groups": sum(g["cars"] for g in groups if g["rides"] > 0),
        "table": groups,
    }
    out_path.write_text(json.dumps({"summary": summary, "group_of": group_of,
                                    "group_cars": group_cars, "pair_rides": pair_rides},
                                   indent=0), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "table"}, indent=1))
    for row in groups[:12]:
        print(row)


if __name__ == "__main__":
    main()
