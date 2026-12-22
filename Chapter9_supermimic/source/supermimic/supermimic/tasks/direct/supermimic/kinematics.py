"""Differentiable exact USD-joint FK for Tienkung2Pro (URDF hinge coordinates)."""
import torch
from .robot import SPEC,TRACKED_BODIES
from .rotations import so3_exp,quat_to_mat,axis_angle_to_mat
class TienkungKinematics:
    def __init__(self,device,tracked=TRACKED_BODIES):
        self.device=device;self.body_names=SPEC['body_names'];self.num_bodies=len(self.body_names)
        self.tracked_idx=[self.body_names.index(n) for n in tracked]
        self.q_lo=torch.tensor(SPEC['lower_limits'],device=device,dtype=torch.float32)
        self.q_hi=torch.tensor(SPEC['upper_limits'],device=device,dtype=torch.float32)
        self.edges=[]
        pending=list(SPEC['joints']);seen={SPEC['root_body']}
        while pending:
            found=False
            for j in list(pending):
                if j['parent'] not in seen:continue
                item=dict(j)
                for key in ['local_pos0','local_pos1']:
                    item[key]=torch.tensor(j[key],device=device,dtype=torch.float32)
                for n in [0,1]:
                    item['R'+str(n)]=quat_to_mat(torch.tensor(j[f'local_rot{n}_wxyz'],device=device,dtype=torch.float32))
                item['axis_tensor']=torch.tensor(j['axis_vector'],device=device,dtype=torch.float32)
                self.edges.append(item);seen.add(j['child']);pending.remove(j);found=True
            if not found:raise ValueError('Invalid body tree')
    def forward(self,p,R,v,w,q,qd,all_bodies=False):
        values={SPEC['root_body']:(p,R,v,w)}
        for j in self.edges:
            pp,rp,vp,wp=values[j['parent']]
            r0=rp@j['R0']; inds=j['dof_indices']; offset=(rp@j['local_pos0'].unsqueeze(-1)).squeeze(-1)
            if j['type']=='fixed':
                rc=r0@j['R1'].T;wc=wp
            elif j['type']=='hinge':
                rot=axis_angle_to_mat(j['axis_tensor'],q[...,inds[0]])
                rc=r0@rot@j['R1'].T
                wc=wp+(r0@j['axis_tensor'].unsqueeze(-1)).squeeze(-1)*qd[...,inds[0]:inds[0]+1]
            else:
                rot=so3_exp(q[...,inds]);rc=r0@rot@j['R1'].T
                # PhysX spherical generalized velocities are joint angular velocities;
                # frame convention verified by integration/finite-difference validation.
                wc=wp+(r0@rot@qd[...,inds].unsqueeze(-1)).squeeze(-1)
            off1=(rc@j['local_pos1'].unsqueeze(-1)).squeeze(-1)
            pc=pp+offset-off1
            vc=vp+torch.cross(wp,offset,dim=-1)-torch.cross(wc,off1,dim=-1)
            values[j['child']]=(pc,rc,vc,wc)
        names=self.body_names if all_bodies else [self.body_names[i] for i in self.tracked_idx]
        return tuple(torch.stack([values[n][i] for n in names],-3 if i==1 else -2) for i in range(4))
G1Kinematics=TienkungKinematics
