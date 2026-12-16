"""DOOM.WAD E1M8 ('Phobos Anomaly') Boss Speedrun route."""

from __future__ import annotations

from routes.base import RouteSpec, Waypoint

E1M8_ROUTE = RouteSpec(
    map_name="E1M8",
    waypoints=[
        # 0..2: Start (-128, -224) -> Switch (-64, -224) -> safe barrel clear -> wide sprint through barrel hallway
        Waypoint(-80.0, -224.0, radius=24.0, sr40_ok=False, near_door_or_exit=True, no_attack=True),
        Waypoint(220.0, -224.0, radius=44.0, sr40_ok=True, no_attack=True),
        Waypoint(416.0, -40.0, radius=48.0, sr40_ok=True, no_attack=True),
        # 3..4: North to Door (416, 616)
        Waypoint(416.0, 520.0, radius=44.0, sr40_ok=False, near_door_or_exit=True, no_attack=True),
        Waypoint(416.0, 720.0, radius=44.0, sr40_ok=False, near_door_or_exit=True),
        # 10..17: Grab Medikit/Green Armor (416, 800..928) -> Shotgun+Shells (-160..-64, 864) -> Lift (416, 2368)
        Waypoint(416.0, 800.0, radius=36.0, sr40_ok=False),
        Waypoint(416.0, 928.0, radius=40.0, sr40_ok=False),
        Waypoint(-160.0, 864.0, radius=40.0, sr40_ok=False),
        Waypoint(-64.0, 864.0, radius=40.0, sr40_ok=False),
        Waypoint(416.0, 928.0, radius=48.0, sr40_ok=False),
        Waypoint(416.0, 2100.0, radius=32.0, sr40_ok=False),
        Waypoint(416.0, 2368.0, radius=32.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(416.0, 2560.0, radius=44.0, sr40_ok=False, wait_z_above=0.0),
        # 18..21: Dynamic Baron of Hell Arena circle-strafe loop (breaks out when +2 kills achieved!)
        Waypoint(180.0, 2640.0, radius=64.0, sr40_ok=True),
        Waypoint(180.0, 3160.0, radius=64.0, sr40_ok=True),
        Waypoint(650.0, 3160.0, radius=64.0, sr40_ok=True),
        Waypoint(650.0, 2640.0, radius=64.0, sr40_ok=True),
        # 22..25: Sprint through lowered tag=666 wall -> Stairs (320, 4416) -> Teleporter (448, 5120)
        Waypoint(416.0, 3800.0, radius=56.0, sr40_ok=False),
        Waypoint(320.0, 4380.0, radius=36.0, sr40_ok=False, near_door_or_exit=True),
        Waypoint(448.0, 4700.0, radius=48.0, sr40_ok=False),
        Waypoint(448.0, 5120.0, radius=32.0, sr40_ok=False, near_door_or_exit=True),
    ],
    door_and_exit_coords=[
        (-64.0, -224.0),
        (480.0, 384.0),
        (416.0, 616.0),
        (416.0, 2432.0),
        (320.0, 4416.0),
    ],
    map_center=(416.0, 2500.0),
    map_scale=(1200.0, 3000.0),
    pacifist=False,
    max_steps=3600,
    use_reactive_aim=True,
    aim_depth=0.48,
    boss_loop=(13, 16, 2),
)
