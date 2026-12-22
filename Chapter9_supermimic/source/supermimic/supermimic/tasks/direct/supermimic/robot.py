"""Complete30DOF Tienkung2Pro metadata and lazy PhysX articulation config."""
from pathlib import Path
import os,json
from supermimic.paths import PROJECT_ROOT as DEFAULT_PROJECT_ROOT
def get_project_root(root=None):return Path(root or os.environ.get('SUPERMIMIC_ROOT',str(DEFAULT_PROJECT_ROOT))).expanduser().resolve()
PROJECT_ROOT=get_project_root()
URDF_PATH=str(PROJECT_ROOT/'data/raw/robot_description/Tienkung2Pro/urdf/Tienkung2.0_pro_urdf.urdf')
USD_PATH=str(PROJECT_ROOT/'data/assets/Tienkung2Pro/Tienkung2Pro.usd')
SPEC=json.loads((PROJECT_ROOT/'data/assets/Tienkung2Pro/kinematic_spec.json').read_text())
JOINT_NAMES=SPEC['dof_names'];G1_JOINT_NAMES=JOINT_NAMES;NUM_J=len(JOINT_NAMES);TRACKED_BODIES=SPEC['tracked_bodies']
def default_joint_pos_list():return list(SPEC['default_joint_pos'])
def action_scale(name):
 i=JOINT_NAMES.index(name);return .25*SPEC['effort_limits'][i]/SPEC['stiffness'][i]
def joint_indices_in_articulation(names):
 if len(names)!=NUM_J or set(names)!=set(JOINT_NAMES):raise ValueError(f'Tienkung2Pro joint mismatch: {names}')
 return [list(names).index(n) for n in JOINT_NAMES]
def get_tg2_cfg(root=None,prim_path='/World/envs/env_.*/Robot'):
 from isaaclab.assets import ArticulationCfg
 from isaaclab.actuators import ImplicitActuatorCfg
 import isaaclab.sim as sim_utils
 return ArticulationCfg(prim_path=prim_path,spawn=sim_utils.UsdFileCfg(
  usd_path=str(get_project_root(root)/'data/assets/Tienkung2Pro/Tienkung2Pro.usd'),activate_contact_sensors=True,
  rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,linear_damping=0.,angular_damping=0.,max_depenetration_velocity=1.),
  articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False,fix_root_link=False,solver_position_iteration_count=8,solver_velocity_iteration_count=4)),
  init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,1.),rot=(1.,0.,0.,0.),joint_pos=dict(zip(JOINT_NAMES,default_joint_pos_list())),joint_vel={'.*':0.}),soft_joint_pos_limit_factor=.9,
  actuators={'body':ImplicitActuatorCfg(joint_names_expr=['.*'],stiffness=dict(zip(JOINT_NAMES,SPEC['stiffness'])),damping=dict(zip(JOINT_NAMES,SPEC['damping'])),effort_limit_sim=dict(zip(JOINT_NAMES,SPEC['effort_limits'])),velocity_limit_sim=dict(zip(JOINT_NAMES,SPEC['velocity_limits'])),armature=0.)})
get_g1_cfg=get_tg2_cfg
