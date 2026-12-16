"""DOOM.WAD E1M1 ('Hangar') direct UV-Speed / Pacifist route."""

from __future__ import annotations

from routes.base import RouteSpec, Waypoint

E1M1_ROUTE = RouteSpec(
    map_name="E1M1",
    waypoints=[
        # Spawn room -> main corridor -> Door 1 centerline approach
        Waypoint(1100.0, -3080.0, radius=68.0, sr40_ok=True),
        Waypoint(1264.0, -2960.0, radius=68.0, sr40_ok=True),
        Waypoint(1296.0, -2540.0, radius=64.0, sr40_ok=True),
        Waypoint(1456.0, -2496.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(1640.0, -2496.0, radius=48.0, sr40_ok=False, near_door_or_exit=True),
        # Computer Room: early turn before x=2112 computer console wall
        Waypoint(1840.0, -2540.0, radius=72.0, sr40_ok=True),
        Waypoint(1980.0, -2632.0, radius=72.0, sr40_ok=False),
        Waypoint(2760.0, -2640.0, radius=72.0, sr40_ok=True),
        # Straight down Nukage East Hall -> Main Imp Door (3008, -4024)
        Waypoint(2940.0, -2780.0, radius=72.0, sr40_ok=False),
        Waypoint(2976.0, -3944.0, radius=48.0, sr40_ok=True, near_door_or_exit=True),
        Waypoint(3008.0, -4120.0, radius=48.0, sr40_ok=False, near_door_or_exit=True),
        # Imp Room -> Exit Door (3008, -4640) -> Exit Switch (2912, -4768)
        Waypoint(3024.0, -4560.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(3008.0, -4744.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(2932.0, -4768.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
    ],
    door_and_exit_coords=[
        (1544.0, -2496.0),
        (3008.0, -4024.0),
        (3008.0, -4640.0),
        (2912.0, -4768.0),
    ],
    map_center=(2000.0, -3600.0),
    map_scale=(1000.0, 1200.0),
    pacifist=True,
    max_steps=900,
)
