"""DOOM.WAD E1M4 ('Command Control') UV-Speed / Pacifist route."""

from __future__ import annotations

from routes.base import RouteSpec, Waypoint

E1M4_ROUTE = RouteSpec(
    map_name="E1M4",
    waypoints=[
        # Start (2032, 1120) -> Door 1 (1848, 1152) -> Main Hall -> Blue Keycard (160, 800)
        Waypoint(1900.0, 1152.0, radius=36.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(1740.0, 1152.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(1550.0, 1152.0, radius=48.0, sr40_ok=False),
        Waypoint(1550.0, 800.0, radius=48.0, sr40_ok=False),
        Waypoint(1152.0, 800.0, radius=48.0, sr40_ok=True),
        Waypoint(832.0, 800.0, radius=44.0, sr40_ok=False),
        Waypoint(768.0, 560.0, radius=32.0, sr40_ok=False),
        Waypoint(768.0, 464.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(768.0, 384.0, radius=36.0, sr40_ok=False, wait_z_above=112.0),
        Waypoint(768.0, 260.0, radius=44.0, sr40_ok=False),
        Waypoint(500.0, 260.0, radius=48.0, sr40_ok=True),
        Waypoint(336.0, 672.0, radius=24.0, sr40_ok=False),
        Waypoint(240.0, 672.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(160.0, 774.0, radius=24.0, sr40_ok=False),
        # Exit South door (32, 432) -> West to (-576, 672) -> South at x=-672 -> Blue Door (-832, -288)
        Waypoint(32.0, 512.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(32.0, 368.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-272.0, 672.0, radius=56.0, sr40_ok=False),
        Waypoint(-576.0, 672.0, radius=44.0, sr40_ok=False),
        Waypoint(-672.0, 448.0, radius=44.0, sr40_ok=False),
        Waypoint(-672.0, -370.0, radius=36.0, sr40_ok=False),
        Waypoint(-770.0, -370.0, radius=32.0, sr40_ok=False),
        Waypoint(-796.0, -288.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-960.0, -288.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        # West slime room -> Yellow Keycard (-1248, 1280) -> stairs -> Yellow Door (-1008, 1568)
        Waypoint(-1088.0, -168.0, radius=44.0, sr40_ok=False),
        Waypoint(-1104.0, 320.0, radius=48.0, sr40_ok=False),
        Waypoint(-1056.0, 720.0, radius=48.0, sr40_ok=False),
        Waypoint(-960.0, 768.0, radius=40.0, sr40_ok=False),
        Waypoint(-1216.0, 924.0, radius=44.0, sr40_ok=False),
        Waypoint(-1248.0, 1280.0, radius=36.0, sr40_ok=False),
        Waypoint(-1392.0, 1408.0, radius=40.0, sr40_ok=False),
        Waypoint(-1152.0, 1488.0, radius=40.0, sr40_ok=False),
        Waypoint(-1088.0, 1460.0, radius=24.0, sr40_ok=False),
        Waypoint(-1088.0, 1524.0, radius=14.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-1008.0, 1520.0, radius=28.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-1008.0, 1660.0, radius=40.0, sr40_ok=False, near_door_or_exit=True),
        # Climb stairs (-704, 1888) -> (-800, 1888) -> full-speed SR40 jump gap (-1024..-1216) -> Exit Door (-1464, 1888) -> Exit (-1600, 1888)
        Waypoint(-660.0, 1888.0, radius=32.0, sr40_ok=False),
        Waypoint(-800.0, 1888.0, radius=32.0, sr40_ok=True),
        Waypoint(-1380.0, 1888.0, radius=36.0, sr40_ok=True, near_door_or_exit=True),
        Waypoint(-1540.0, 1888.0, radius=36.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(-1584.0, 1888.0, radius=24.0, sr40_ok=False, near_door_or_exit=True),
    ],
    door_and_exit_coords=[
        (1848.0, 1152.0),
        (768.0, 448.0),
        (32.0, 432.0),
        (-48.0, -384.0),
        (-832.0, -288.0),
        (-1088.0, 1544.0),
        (-1008.0, 1568.0),
        (-1464.0, 1888.0),
        (-1600.0, 1888.0),
    ],
    map_center=(200.0, 800.0),
    map_scale=(1800.0, 1200.0),
    pacifist=False,
    max_steps=1800,
)
