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

from . import mdp

##
# Pre-defined configs
##

from test.robots.jetbot import JETBOT_CONFIG

##
# Scene definition
##


@configclass
class TestSceneCfg(InteractiveSceneCfg):
    """Scene configuration with ground, robot, and obstacles."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )
    
    # 조명 추가 (바닥이 더 밝게 보이도록)
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )

    # Jetbot 로봇
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=JETBOT_CONFIG.spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(-1.0, 0.0, 0.05),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators=JETBOT_CONFIG.actuators,
    )

    contact_sensor = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/chassis",
        # filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_1", "{ENV_REGEX_NS}/Obstacle_2", "{ENV_REGEX_NS}/Obstacle_3", "{ENV_REGEX_NS}/Obstacle_4"],
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Obstacle_2"],
        update_period=0.0,
        history_length=3,
    )

    # TestSceneCfg 클래스 내부에 추가
    goal = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Goal",
        spawn=sim_utils.SphereCfg(
            radius=0.1,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=None,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.1)),
    )
    '''
    # 장애물 1 - 원기둥
    obstacle_1 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_1",
        spawn=sim_utils.CylinderCfg(
            radius=0.4,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )
    '''
    # 장애물 2 - 박스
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
    '''
    # 장애물 3 - 원기둥
    obstacle_3 = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Obstacle_3",
        spawn=sim_utils.CylinderCfg(
            radius=0.2,
            height=1.0,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.8)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, 1.0, 0.5)),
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
        joint_names=["left_wheel_joint", "right_wheel_joint"],
        scale=1.0,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # MLP total input Node : 260
        # (1) goal position (2 dimensions)
        goal_pos = ObsTerm(func=mdp.get_relative_goal_pos)
        # (2) Current wheel velo (left, right)
        wheel_velocities = ObsTerm(func=mdp.joint_vel, scale=0.05)
        # (2) occupancy map (16x16 = 256 dimensions)
        occupancy_map = ObsTerm(func=mdp.occupancy_grid_map)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (0, 0.4), "y": (-1, 1), "yaw": (-3.14, 3.14)},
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

    reset_goal = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.4, 0), "y": (-1, 1), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
            "asset_cfg": SceneEntityCfg("goal"),
        },
    )

    rand_obstacle = EventTerm(
        func=mdp.randomize_obstacle_2_presence,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("obstacle_2"),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Reward 1 : progress
    progress_Rew = RewTerm(func=mdp.progress_reward, weight=1.0)
    # Reward 2 : reaching the goal
    success_Rew = RewTerm(func=mdp.is_success, weight=60.0, params={"threshold": 0.2})
    # Penalty 1 : Collision
    collision_Rew = RewTerm(func=mdp.is_collision, weight=-36.0, params={"threshold": 1.0})
    # Penalty 2 : Time_out
    timeout_Rew = RewTerm(func=mdp.time_out, weight=-36.0)


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Collision with obstacles
    collision = DoneTerm(func=mdp.is_collision, params={"threshold": 1.0})
    # (3) Success
    success_Term = DoneTerm(func=mdp.is_success, params={"threshold": 0.2})


##
# Environment configuration
##


@configclass
class TestEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: TestSceneCfg = TestSceneCfg(num_envs=4096, env_spacing=3.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 5
        self.episode_length_s = 8
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 100
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True
        self.sim.physx.velocity_iterations = 1
