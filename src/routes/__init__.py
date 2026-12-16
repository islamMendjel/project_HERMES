"""Registry of WAD-verified Ultimate Doom speedrun routes."""

from __future__ import annotations

from typing import Dict, List

from routes.base import RouteSpec, SpeedrunTeacher, Waypoint, WaypointTracker
from routes.e1m1 import E1M1_ROUTE
from routes.e1m2 import E1M2_ROUTE
from routes.e1m3 import E1M3_ROUTE
from routes.e1m4 import E1M4_ROUTE
from routes.e1m5 import E1M5_ROUTE
from routes.e1m6 import E1M6_ROUTE
from routes.e1m7 import E1M7_ROUTE
from routes.e1m8 import E1M8_ROUTE
from routes.e1m9 import E1M9_ROUTE

ROUTE_REGISTRY: Dict[str, RouteSpec] = {
    "E1M1": E1M1_ROUTE,
    "E1M2": E1M2_ROUTE,
    "E1M3": E1M3_ROUTE,
    "E1M4": E1M4_ROUTE,
    "E1M5": E1M5_ROUTE,
    "E1M6": E1M6_ROUTE,
    "E1M7": E1M7_ROUTE,
    "E1M8": E1M8_ROUTE,
    "E1M9": E1M9_ROUTE,
}


def get_route(map_name: str) -> RouteSpec:
    key = map_name.strip().upper()
    if key not in ROUTE_REGISTRY:
        available = ", ".join(sorted(ROUTE_REGISTRY.keys()))
        raise KeyError(f"Unknown map '{map_name}'. Available routes: {available}")
    return ROUTE_REGISTRY[key]


def list_routes() -> List[str]:
    return sorted(ROUTE_REGISTRY.keys())


__all__ = [
    "RouteSpec",
    "SpeedrunTeacher",
    "Waypoint",
    "WaypointTracker",
    "get_route",
    "list_routes",
]
