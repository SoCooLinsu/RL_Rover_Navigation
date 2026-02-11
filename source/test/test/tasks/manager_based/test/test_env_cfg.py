# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.envs.mdp import JointEffortActionCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.sim import RigidBodyMaterialCfg
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
import isaaclab.terrains as terrain_gen

from . import mdp

##
# Pre-defined configs
##

from test.robots.jetbot import JETBOT_CONFIG
from test.robots.rover import ROVER_CONFIG

##
# Scene definition
##

LUNAR_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(5.0, 5.0),
    num_rows=16,
    num_cols=16,
    border_width=10.0,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    color_scheme="height",
    sub_terrains={
        "random_uniform": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.4,
            noise_range=(0.01, 0.05), # 난이도에 따른 높이 변화 범위
            noise_step=0.005,
            downsampled_scale=0.1
        ),

        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.3,     # 전체의 30% 비중
            slope_range=(0.02, 0.2), # 난이도에 따른 경사도 변화
            platform_width=0.5   # 정상의 평평한 구역 크기
        ),

        "wave_terrain": terrain_gen.HfWaveTerrainCfg(
            proportion=0.3,
            amplitude_range=(0.05, 0.10),
            num_waves=2.0,
        ),
    },
)

LUNAR_MATERIAL_CFG = RigidBodyMaterialCfg(
    static_friction=0.86,
    dynamic_friction=0.70,
    restitution=0.0,
    friction_combine_mode="max",
    restitution_combine_mode="max",
)


@configclass
class TestSceneCfg(InteractiveSceneCfg):
    """Scene configuration with ground, robot, and obstacles."""


    terrain = TerrainImporterCfg(
        prim_path= "/World",
        terrain_type = 'usd',
        usd_path = r"C:\test\source\test\test\tasks\manager_based\test\Terrain.usd",
        env_spacing = 1.0,
        collision_group=-1,
    )

    # 조명 추가
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=500.0),
    )

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Rover",
        spawn=ROVER_CONFIG.spawn,
        debug_vis = False,
        actuator_value_resolution_debug_print=True,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.15),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators=ROVER_CONFIG.actuators,
    )
    
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Rover/Rover/.*", history_length=3, track_air_time=True)

    # contact_sensor_base = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Rover/Rover/base_link",
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_1", "{ENV_REGEX_NS}/Obstacle_2", "{ENV_REGEX_NS}/Obstacle_3"],
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_2"],
    #     update_period=0.0,
    #     history_length=3,
    # )
    # contact_sensor_rocker_l = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Rover/Rover/Rocker_L",
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_1", "{ENV_REGEX_NS}/Obstacle_2", "{ENV_REGEX_NS}/Obstacle_3"],
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_2"],
    #     update_period=0.0,
    #     history_length=3,
    # )
    # contact_sensor_rocker_r = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Rover/Rover/Rocker_R",
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_1", "{ENV_REGEX_NS}/Obstacle_2", "{ENV_REGEX_NS}/Obstacle_3"],
    #     # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_2"],
    #     update_period=0.0,
    #     history_length=3,
    # )

    height_scan_sensor = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Rover/Rover/base_link",
        mesh_prim_paths=["/World/terrain/Terrain/moon"],
        # mesh_prim_paths=["/World/ground"],
        pattern_cfg=patterns.GridPatternCfg(
            resolution=0.1,
            size=(1.5, 1.5),
            ordering = 'yx'
        ),
        offset=RayCasterCfg.OffsetCfg(
            pos=(0.0, 0.0, 2.0),
            rot=(1.0, 0.0, 0.0, 0.0)
        ),
        max_distance = 4.0,
        debug_vis = False,
        ray_alignment="yaw",
    )
    
    '''
    obstacle_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_1",
        spawn=sim_utils.CylinderCfg(
            radius=0.3,
            height=0.5,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.25)),
    )
    
    obstacle_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_2",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.2)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.25)),
    )
    
    # 장애물 3 - 원기둥
    obstacle_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_3",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.25)),
    )

    # 장애물 4 - 박스
    obstacle_4 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_4",
        spawn=sim_utils.CuboidCfg(
            size=(0.4, 0.4, 1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.2)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(3.0, 0.0, 0.5)),
    )
    '''


@configclass
class ActionsCfg:
    """Jetbot Action Configuration"""
    # Torque
    robot = JointEffortActionCfg(
        asset_name="robot",
        joint_names=["Wheel_joint_.*"],
        scale=0.3432,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # MLP total input Node : 268
        # (1) goal position (Polar coordinate) (2 inputs)
        radial = ObsTerm(func=mdp.distance_to_target_obs, params={"command_name": "pose_command"}, scale=1 / 6.0)
        angular = ObsTerm(func=mdp.angle_to_target_obs, params={"command_name": "pose_command"}, scale=1 / torch.pi)
        # (2) Heading error (1 input)
        heading_error = ObsTerm(func=mdp.angle_diff_obs, params={"command_name": "pose_command"}, scale=1 / torch.pi)
        # (3) Gravity (3 inputs)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        # (4) Current Rocker joint Position (rocker_l, rocker_r) (2 inputs)
        rocker_position = ObsTerm(func=mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Rocker_joint_.*"])}, scale=3 / torch.pi)
        # (5) Current wheel velocity (fl, rl fr rr) (4 inputs)
        wheel_velocities = ObsTerm(func=mdp.joint_vel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Wheel_joint_.*"])}, scale=1 / 4.8171)
        # (6) Grid map (16x16 = 256 inputs)
        # occupancy_map = ObsTerm(func=mdp.occupancy_grid_map_obs)
        height_grid_map = ObsTerm(func=mdp.rover_height_scan, params={"sensor_cfg": SceneEntityCfg("height_scan_sensor"), "offset": 0.0566,}, scale=1 / 2.0)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    '''
    rand_obstacle_1 = EventTerm(
        func=mdp.reset_root_state_uniform_obstacle,
        mode="reset",
        params={
            "pose_range": {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("obstacle_1"),
        },
    )

    rand_obstacle_2 = EventTerm(
        func=mdp.reset_root_state_uniform_obstacle,
        mode="reset",
        params={
            "pose_range": {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("obstacle_2"),
        },
    )

    rand_obstacle_3 = EventTerm(
        func=mdp.reset_root_state_uniform_obstacle,
        mode="reset",
        params={
            "pose_range": {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("obstacle_3"),
        },
    )
    '''

    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_terrain,
        mode="reset",
        params={
            "pose_range": {"x": (-2.0, 2.0), "y": (-2.0, 2.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


#Params
success_params = {"command_name": "pose_command", "threshold": 0.1, 'heading_threshold': 5, 'vel_threshold': 20}


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Reward 1 : progress
    progress_Rew = RewTerm(func=mdp.progress_reward, weight=2.0)
    # Reward 2 : heading reward
    # angle_Rew = RewTerm(func=mdp.angle_to_goal_reward, weight=1.0, params={"command_name": "pose_command"})
    # Reward 3 : slow
    # stop_Rew = RewTerm(func=mdp.stopping_reward, weight=1.0, params={"command_name": "pose_command", "threshold": 0.2})
    # Reward 4 : reaching the goal
    success_Rew = RewTerm(func=mdp.is_success, weight=72.0, params=success_params)
    # Penalty 1 : Collision
    collision_Rew = RewTerm(func=mdp.illegal_contact, weight=-36.0, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0})
    # Penalty 2 : Time_out
    timeout_Rew = RewTerm(func=mdp.time_out, weight=-36.0)

    # yawrate_Rew = RewTerm(func=mdp.wheel_velocity_difference_penalty, weight=-0.005)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Collision
    # collision = DoneTerm(func=mdp.is_collision, params={"threshold": 1.0})
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0},
    )
    # (3) Success
    success_Term = DoneTerm(func=mdp.is_success, params=success_params)


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    pose_command = mdp.UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(1000.0, 1000.0),
        debug_vis=True,
        ranges=mdp.UniformPose2dCommandCfg.Ranges(pos_x=(-2.0, 2.0), pos_y=(-2.0, 2.0), heading=(-torch.pi, torch.pi)),
    )


##
# Environment configuration
##


@configclass
class TestEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: TestSceneCfg = TestSceneCfg(num_envs=2048, env_spacing=1.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 5
        self.episode_length_s = 45
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.gravity = (0.0, 0.0, -1.62)
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True
        self.sim.physx.velocity_iterations = 1
