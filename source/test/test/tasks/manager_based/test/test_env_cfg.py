# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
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
from isaaclab.terrains import TerrainImporterCfg, TerrainGeneratorCfg
import isaaclab.terrains as terrain_gen

from . import mdp

##
# Pre-defined configs
##

from test.robots.jetbot import JETBOT_CONFIG

##
# Scene definition
##

CUSTOM_ROUGH_TERRAIN_CFG = TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.3,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.3,
            slope_range=(0.0, 0.1745),  # 0 ~ 10 degrees
            platform_width=2.0,
            border_width=0.25,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.0, 0.03),  # max 0.3m
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "wave_terrain": terrain_gen.HfWaveTerrainCfg(
            proportion=0.2,
            amplitude_range=(0.0, 0.1),  # max 0.3m amplitude
            num_waves=4,
            border_width=0.25,
        ),
    },
)


@configclass
class TestSceneCfg(InteractiveSceneCfg):
    """Scene configuration with ground, robot, and obstacles."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    
    # 조명 추가
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )

    # Jetbot 로봇
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=JETBOT_CONFIG.spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.05),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators=JETBOT_CONFIG.actuators,
    )

    contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/chassis",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_1", "{ENV_REGEX_NS}/Obstacle_2", "{ENV_REGEX_NS}/Obstacle_3"],
        # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_2"],
        update_period=0.0,
        history_length=3,
    )
    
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

    '''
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
        joint_names=["left_wheel_joint", "right_wheel_joint"],
        scale=1.0,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # MLP total input Node : 261
        # (1) goal position (Polar coordinate) (2 inputs)
        radial = ObsTerm(func=mdp.distance_to_target_obs, params={"command_name": "pose_command"}, scale=1 / 6.0)
        angular = ObsTerm(func=mdp.angle_to_target_obs, params={"command_name": "pose_command"}, scale=1 / torch.pi)
        # (2) Heading error (1 input)
        heading_error = ObsTerm(func=mdp.angle_diff_obs, params={"command_name": "pose_command"}, scale=1 / torch.pi)
        # (3) Current wheel velo (left, right) (2 inputs)
        wheel_velocities = ObsTerm(func=mdp.joint_vel, scale=0.05)
        # (4) occupancy map (16x16 = 256 inputs)
        occupancy_map = ObsTerm(func=mdp.occupancy_grid_map_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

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

    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_avoid,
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
success_params = {"command_name": "pose_command", "threshold": 0.1, 'heading_threshold': 0.1, 'vel_threshold': 1.0}


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Reward 1 : progress
    progress_Rew = RewTerm(func=mdp.progress_reward, weight=1.0)
    # Reward 2 : heading reward
    angle_Rew = RewTerm(func=mdp.angle_to_goal_reward, weight=1.0, params={"command_name": "pose_command"})
    # Reward 3 : slow
    stop_Rew = RewTerm(func=mdp.stopping_reward, weight=1.0, params={"command_name": "pose_command", "threshold": 0.2})
    # Reward 4 : reaching the goal
    success_Rew = RewTerm(func=mdp.is_success, weight=220.0, params=success_params)
    # Penalty 1 : Collision
    collision_Rew = RewTerm(func=mdp.is_collision, weight=-36.0, params={"threshold": 1.0})
    # Penalty 2 : Time_out
    timeout_Rew = RewTerm(func=mdp.time_out, weight=-36.0)

    # yawrate_Rew = RewTerm(func=mdp.wheel_velocity_difference_penalty, weight=-0.005)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Collision with obstacles
    collision = DoneTerm(func=mdp.is_collision, params={"threshold": 1.0})
    # (3) Success
    success_Term = DoneTerm(func=mdp.is_success, params=success_params)


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    pose_command = mdp.UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(100.0, 100.0),
        debug_vis=True,
        ranges=mdp.UniformPose2dCommandCfg.Ranges(pos_x=(-2.0, 2.0), pos_y=(-2.0, 2.0), heading=(-torch.pi, torch.pi)),
    )


##
# Environment configuration
##


@configclass
class TestEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: TestSceneCfg = TestSceneCfg(num_envs=2048, env_spacing=4.0)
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
        self.episode_length_s = 20
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True
        self.sim.physx.velocity_iterations = 1
