"""基础概率模型频带删除与 DMD 信度门控汇总。"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis.pathology_dynamics import anchor_cube,icc_absolute

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[]
for source in ('HC','MDD'):
 for cohort in ('HC','MDD'):
  folder=a.input/f'{source}权重_{cohort}'
  files=sorted(folder.glob('批次_*.npz'))
  if len(files)!=(55 if cohort=='HC' else 63): raise ValueError(f'批次不完整 {folder}')
  chunks=[np.load(f) for f in files]
  ids=np.concatenate([d['subjects'] for d in chunks]); vals=np.concatenate([np.column_stack([d['Slow5'],d['Slow4'],d['dmd'][:,0,:],d['dmd'][:,1:,:].mean(1),d['osc']]) for d in chunks])
  subjects,cube=anchor_cube(ids,vals)
  for j,name in enumerate(['Slow5_NLL','Slow5_PSD','Slow4_NLL','Slow4_PSD','真实_DMD频率','真实_DMD模长','系综_DMD频率','系综_DMD模长','振子频率','振子rho']):
   x=cube[:,:,j].mean(1); rng=np.random.default_rng(2024); idx=rng.integers(0,len(x),(1000,len(x))); ci=np.quantile(x[idx].mean(1),[.025,.975]);rows.append(dict(权重=source,队列=cohort,指标=name,n=len(subjects),均值=x.mean(),下限=ci[0],上限=ci[1],ICC=icc_absolute(cube)[j]))
for d in chunks:d.close()
df=pd.DataFrame(rows);df.to_csv(a.out/'表格/小波删除与DMD_被试汇总.csv',index=False)
plt.rcParams.update({'font.family':'Noto Sans CJK JP','pdf.fonttype':42,'font.size':9})
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for col,metric in enumerate(('NLL','PSD')):
 d=df[df.指标.str.endswith('_'+metric)].reset_index(drop=True)
 for i,row in d.iterrows():
  ax[col].errorbar(row['均值'],i,xerr=[[row['均值']-row['下限']],[row['上限']-row['均值']]],fmt='o',color={'HC':'#77ad78','MDD':'#c98986'}[row['队列']],capsize=2)
 ax[col].axvline(0,color='gray',ls='--',lw=.8);ax[col].set_yticks(range(len(d)),[f"{r.权重}权重 → {r.队列}  {r.指标.split('_')[0]}" for _,r in d.iterrows()]);ax[col].invert_yaxis();ax[col].set_xlabel('相对基线变化');ax[col].set_title('NLL' if col==0 else '采样 PSD 形状相关')
fig.suptitle('频带删除的预测变化与被试 Bootstrap 95% 区间')
fig.savefig(a.out/'图片/图8_小波频带删除与预测变化.pdf');fig.savefig('/tmp/nt1215wave.png',dpi=120)
