"""DOOM.WAD E1M2 ('Nuclear Plant') UV-Speed / Pacifist route."""

from __future__ import annotations

from routes.base import RouteSpec, Waypoint

E1M2_ROUTE = RouteSpec(
    map_name="E1M2",
    waypoints=[
        # Start (-32, -240) -> Main Hall -> Door 1 (840, 0)
        Waypoint(120.0, -60.0, radius=48.0, sr40_ok=True),
        Waypoint(760.0, 0.0, radius=44.0, sr40_ok=True, near_door_or_exit=True),
        Waypoint(920.0, -20.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        # Stairs up to Red Keycard (1136, 336)
        Waypoint(1200.0, -100.0, radius=48.0, sr40_ok=False),
        Waypoint(1420.0, -40.0, radius=48.0, sr40_ok=False),
        Waypoint(1440.0, 260.0, radius=48.0, sr40_ok=True),
        Waypoint(1136.0, 336.0, radius=36.0, sr40_ok=False),
        # Back down stairs -> Door 1 -> Main Hall -> Red Door (-728, 384)
        Waypoint(1440.0, 260.0, radius=48.0, sr40_ok=False),
        Waypoint(1420.0, -40.0, radius=48.0, sr40_ok=False),
        Waypoint(1160.0, -80.0, radius=48.0, sr40_ok=False),
        Waypoint(920.0, -20.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(760.0, 0.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(360.0, 60.0, radius=56.0, sr40_ok=True),
        Waypoint(-340.0, 84.0, radius=60.0, sr40_ok=True),
        Waypoint(-640.0, 320.0, radius=48.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-728.0, 320.0, radius=36.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-728.0, 424.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        # West corridor along y=424 -> North staircase (centered) -> drop to (-1384, 1944)
        Waypoint(-1496.0, 424.0, radius=52.0, sr40_ok=False),
        Waypoint(-1704.0, 472.0, radius=48.0, sr40_ok=False),
        Waypoint(-1704.0, 984.0, radius=52.0, sr40_ok=False),
        Waypoint(-1480.0, 1016.0, radius=48.0, sr40_ok=False),
        Waypoint(-1480.0, 1528.0, radius=56.0, sr40_ok=True),
        Waypoint(-1384.0, 1944.0, radius=48.0, sr40_ok=False),
        # Press tag=12 switch (-1536, 2112) -> diagonal doorway (-1400, 2088) -> (-1344, 2132) -> Exit
        Waypoint(-1536.0, 1944.0, radius=32.0, sr40_ok=False),
        Waypoint(-1536.0, 2016.0, radius=20.0, sr40_ok=False),
        Waypoint(-1536.0, 2092.0, radius=14.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-1456.0, 2032.0, radius=24.0, sr40_ok=False),
        Waypoint(-1400.0, 2088.0, radius=24.0, sr40_ok=False),
        Waypoint(-1344.0, 2132.0, radius=28.0, sr40_ok=False),
        Waypoint(-1344.0, 2256.0, radius=40.0, sr40_ok=False),
        Waypoint(-1192.0, 2264.0, radius=52.0, sr40_ok=True),
        Waypoint(-720.0, 2336.0, radius=44.0, sr40_ok=True, near_door_or_exit=True),
        Waypoint(-560.0, 2336.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-352.0, 2336.0, radius=36.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-272.0, 2336.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
    ],
    door_and_exit_coords=[
        (840.0, 0.0),
        (-728.0, 384.0),
        (-1536.0, 2112.0),
        (-648.0, 2336.0),
        (-352.0, 2336.0),
        (-256.0, 2336.0),
    ],
    map_center=(-200.0, 1000.0),
    map_scale=(1600.0, 1400.0),
    pacifist=True,
    max_steps=1800,
)
