"""单批次方法验证，结果只描述实现与规模，不作群体推断。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis.mechanistic_features import load_official,target_loader,OFFICIAL_NAME,ConditionStats,schema_for,mapped_condition,woodbury_decomposition
from analysis.npi_perturbation import forward_impulse_ec_pair,_revin_channel_scale_np
from analysis.interpretability import fixed_revin
from analysis.virtual_perturbation import perturb_history

p=argparse.ArgumentParser();p.add_argument('--data_root',type=Path,required=True);p.add_argument('--out_dir',type=Path,required=True);p.add_argument('--device',default='cuda:1');ns=p.parse_args()
model,args,bundle,_=load_official(OFFICIAL_NAME,'HC',ns.device,8,ns.data_root)
loader,owner,_,_=target_loader(OFFICIAL_NAME,'MDD','test',8,ns.data_root)
batch=next(iter(loader));x=batch['x'].to(ns.device);y=batch['future'].to(ns.device)
condition=mapped_condition(batch['subj_id'],owner.base_dataset.condition_table,ConditionStats.from_dict(schema_for(args.condition_group),bundle['stats']),'仅共享人口学',ns.device)
with torch.no_grad():
 pred,aux=model(x,condition=condition);fixed=aux['norm_stats'];scale=_revin_channel_scale_np(model,fixed)
 matrix=np.stack([forward_impulse_ec_pair(model,x,fixed,condition,None,scale,i)[0][:,:,:4].mean(-1) for i in range(116)],axis=2)
 eig=np.linalg.eigvals(matrix);base=woodbury_decomposition(pred,y,aux['L'],aux['sigma'])['dm2_net'].mean(1)
 rows=[]
 for roi in [6,24,30]:
  for kind in ['平移','缩放','Slow5缩放','Slow4缩放']:
   for delta in [-1.,-.5,.5,1.]:
    changed=perturb_history(x,fixed,[roi],kind,delta)
    with fixed_revin(model,fixed): pp,aa=model(changed,condition=condition)
    dist=woodbury_decomposition(pp,y,aa['L'],aa['sigma'])['dm2_net'].mean(1)
    rows.append(dict(ROI=roi+1,类型=kind,剂量=delta,网络距离变化=(base-dist).mean().item()))
 pd.DataFrame(rows).to_csv(ns.out_dir/'表格/小规模验证_虚拟扰动.csv',index=False)
 pd.DataFrame([dict(锚点数=len(x),最大实部均值=np.real(eig).max(1).mean(),谱半径均值=np.abs(eig).max(1).mean())]).to_csv(ns.out_dir/'表格/小规模验证_Jacobian谱.csv',index=False)
