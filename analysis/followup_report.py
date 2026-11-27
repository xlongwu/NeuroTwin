"""后续阶段状态与结果汇总；只从真实存在的公开汇总表绘制PDF，不补造结果。"""
import argparse
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'neurotwin-followup-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import ROOT
from analysis.interpretability import DEFAULT_OUT
from analysis.aal_atlas import load_analysis_atlas


def read_table(out,name):
    path=out/'表格'/name
    if not path.exists(): return None
    # 缺少有效marker时的空表是已声明的负结果，和文件损坏/读取异常区分。
    if path.stat().st_size<=4: return pd.DataFrame()
    return pd.read_csv(path)


def markdown(frame):
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','|'+'|'.join(['---']*len(frame.columns))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in frame.itertuples(index=False,name=None)])


def plots(out):
    plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'font.size':9,
                         'pdf.fonttype':42,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    p1=read_table(out,'常模偏离组间检验.csv')
    if p1 is not None and not p1.empty:
        regions=['全脑','DMN','FN','SN','LN','DAN','SMN','VN']
        markers=['历史_lag1','历史_ACW50','相位reliability','oscillation_gate','PSD形状偏离','FC偏离']
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#dddddd')
        for ax,(model,source) in zip(axes.flat,[(m,c) for m in ('P0',) for c in ('HC','MDD')]):
            sub=p1[(p1['模型']==model)&(p1['来源权重队列']==source)]
            sub=sub[sub['分析层级']=='标记常模']
            matrix=sub.pivot(index='标记',columns='脑区或网络',values='偏相关r').reindex(index=markers,columns=regions)
            im=ax.imshow(matrix,cmap=cmap,vmin=-1,vmax=1,aspect='auto')
            ax.set(xticks=range(len(regions)),xticklabels=regions,yticks=range(len(markers)),yticklabels=markers,
                   title=f'{model} · {source}权重 · HC-train参照')
        fig.colorbar(im,ax=list(axes.flat),label='MDD相对HC的调整偏相关r；灰色为门槛未过/不可估计',shrink=.8)
        fig.savefig(out/'图片/跨权重常模偏离网络效应.pdf',bbox_inches='tight');plt.close(fig)
    p4=read_table(out,'P4_线性探针与独立临床预测.csv')
    if p4 is not None and not p4.empty and '相对静态FC差值' in p4:
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for ax,(model,source) in zip(axes.flat,[(m,c) for m in ('P0',) for c in ('HC','MDD')]):
            sub=p4[(p4['模型']==model)&(p4['来源权重队列']==source)&(p4['目标']=='HAMD')&
                   p4['协变量调整'].fillna(False)&(p4['状态']=='完成')]
            if sub.empty: ax.set_visible(False);continue
            positions=np.arange(len(sub))
            ax.hlines(positions,sub['基线差值CI下限'],sub['基线差值CI上限'],color='#3988c1',lw=1.5)
            ax.scatter(sub['相对静态FC差值'],positions,c='#111111',s=16,zorder=3)
            ax.axvline(0,ls='--',c='#999999',lw=.8)
            ax.set(yticks=positions,yticklabels=sub['特征'],xlabel='相对同病例静态FC基线的r差值及95%配对bootstrap CI',
                   title=f'{model} · {source}权重 · 独立test HAMD')
            ax.invert_yaxis()
        fig.savefig(out/'图片/独立临床预测与静态FC基线差值.pdf',bbox_inches='tight');plt.close(fig)
    curves=read_table(out,'扰动幅度响应曲线.csv')
    if curves is not None and not curves.empty:
        identity=json.loads((out/'中间产物/阶段一/P0_HC/身份_标记.json').read_text())
        atlas=load_analysis_atlas(Path(identity['真实数据目录']).parents[2]/'AAL116.xlsx')
        order=atlas.sort_values('对应网络',kind='stable')['micro命名'].tolist()
        for model in ('P0',):
            for kind in ('平移','缩放','相位置乱'):
                select=curves[(curves['模型']==model)&(curves['类型']==kind)&(curves['指标']=='短程绝对响应')&curves['输入单元'].isin(order)]
                maximum=select['被试等权均值'].max()
                fig,axes=plt.subplots(1,4,figsize=(11,12),layout='constrained')
                for ax,(source,target) in zip(axes,[(s,t) for s in ('HC','MDD') for t in ('HC','MDD')]):
                    sub=select[(select['来源权重队列']==source)&(select['目标队列']==target)]
                    matrix=sub.pivot(index='输入单元',columns='δ',values='被试等权均值').reindex(order)
                    im=ax.imshow(matrix,aspect='auto',cmap='Blues',vmin=0,vmax=maximum)
                    ax.set(xticks=range(4),xticklabels=matrix.columns,yticks=range(0,116,4),yticklabels=np.asarray(order)[::4],
                           xlabel='RevIN δ',title=f'{source}权重→{target}')
                    ax.tick_params(axis='y',labelsize=6)
                fig.colorbar(im,ax=list(axes),label='H1–8全脑绝对响应（原模型校准尺度）',shrink=.5)
                fig.savefig(out/'图片'/f'{model}_{kind}_跨权重标准化扰动景观.pdf',bbox_inches='tight');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    ns=parser.parse_args();out=ns.out_dir.resolve()
    state_path=out/'说明/后续阶段运行状态.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'当前阶段':'尚未启动后续队列','任务':{},'HMM':'待安装授权'}
    names={'I2':'I2_线性探针与独立临床预测.csv','P1组差':'常模偏离组间检验.csv','P1临床':'常模偏离临床关联.csv',
           'P2_LEiDA组差':'LEiDA_状态动力学组间检验.csv','P2_HMM组差':'HMM_状态动力学组间检验.csv',
           'I3':'跨权重虚拟扰动组间检验.csv','P4':'P4_线性探针与独立临床预测.csv'}
    counts=[]
    for name,path in names.items():
        frame=read_table(out,path)
        if frame is None:
            counts.append({'分析':name,'归档行数':0,'有p的检验数':0,'BH显著数':0,'状态':'尚无该结果，未视为完成'})
            continue
        p=frame['p'].notna().sum() if 'p' in frame else 0
        q=(frame['q']<.05).sum() if 'q' in frame else 0
        counts.append({'分析':name,'归档行数':len(frame),'有p的检验数':int(p),'BH显著数':int(q),
                       '状态':'见任务退出状态及逐行门槛；部分写出不等于全量完成'})
    tasks=pd.DataFrame([{'任务':name,'状态':v['状态']} for name,v in state.get('任务',{}).items()])
    summary=markdown(pd.DataFrame(counts))
    task_table=markdown(tasks) if not tasks.empty else '第一阶段尚未全量归档；后续任务正在等待依赖。'
    scope=state.get('授权依据','后续队列覆盖I2/I3/P1/P2与P4；P5未启动')
    text=f'''# 可解释与病理分析后续阶段（2026-11-17）

当前状态：**{state['当前阶段']}**。本报告由真实结果表生成，不将排队、实现完成或部分批次解释为分析完成。

本轮范围：{scope}。

## 实际任务与结果

{task_table}

{summary}

HMM分支：{state.get('HMM','尚未检测')}。缺依赖时不使用Gaussian EM替代MAR-HMM，也不声称完成双方法验证。P4中缺少相应状态特征的行明确记为依赖未就绪。

GLHMM依赖安装、版本及真实接口检查记录见[隔离环境检查](../../results/可解释与病理分析_20261117/说明/GLHMM隔离环境检查.json)；接口检查使用模拟序列，不属于正式分析结果。1.1.2的Viterbi串行接口存在维度错误，调用侧使用CPU并行分支，将库实际返回的one-hot路径转换为状态编号。

## 分析口径

- 四份登记权重分别作用于HC/MDD两队列；每个目标队列使用自身登记train/val/test，源权重条件统计量逐位冻结。HC不存在的临床字段保留缺失。训练/验证特征仅用于参照、探针和状态拟合；独立test只评价，全部合法被试8锚点。
- 诊断与常模采用仅共享人口学条件，避免疾病新增字段的缺失模式暴露队列。临床输入同时屏蔽HAMD/HAMA；临床前后人口学/站点调整并列。常模主参照只在HC-train估计线性均值及自由度校正残差尺度，未知参照站点不强行赋z。HC-val/test负控与ICC门槛都保留。
- 诊断使用常模特征时，每个内外训练折重新拟合该折HC参照，再变换验证折/独立test；临床MDD探针的HC参照与被预测被试独立。所有填补、缩放、PCA64及岭alpha（0.1/1/10/100）均在训练折内选择，5折外层、3折内层，普通目标按站点分组。站点本身的阳性探针按类分层，避免将新站点当成训练已知类别。
- 个体时间/区间/状态标记按预定的test八锚点ICC≥0.5质控后才进入验证性读出，诊断任务合并两队列计算无评分的重复信度；常模临床输入还要求HC负控通过。质量门槛不使用test HAMD/HAMA评分。高维FC/A_eff及折内生成的诊断表示用于预测读出，不据此认定单条边或单个参数为可靠病理标记。
- 独立test预测器固定后进行10000次标签置换：临床/诊断保持站点；站点探针必须全test置换，因为站点内的站点标签恒定。该p检验的是独立test关联，不伪称对整个拟合流程重新训练置换。随机标签控制完整重复相同复杂度的嵌套CV；静态FC基线使用相同病例与协变量折，报告配对bootstrap差值CI，不以高于chance替代优于基线。
- LEiDA/HMM仅用真实train学习状态，val用于选择及重复稳定性，test冻结解码；K=8–12、每K10次初始化，报告ARI与64/96TR窗长、状态数敏感性。MAR-HMM为train PCA20后的lag-1模型，按变分自由能选解，Viterbi路径估计停留/切换；LEiDA解析求相位锁定矩阵主向量并做k-means。短窗滤波/Hilbert边界和锚点重叠均是限制。
- I3为所有116ROI+7网络、三型×四档δ（±0.5/±1）全量test模型内扰动。RevIN固定原历史统计量；相位代理严格保谱。H1–8报告波形响应，H17–32报告PSD/FC/区间变化；完整R矩阵单独计算ICC。网络不对称性按每输入ROI归一化，同时保留原始响应。反事实模板只来自对方队列train实际观测，HC未观测的临床字段保持缺失，不能解释为健康评分或真实治疗。
- 空间检验匹配AAL SPM12非连续标签，已修正原表第25/26分区Med/Mid英文转写。Moran singleton谱随机化保留质心倒距离权重下的自相关；预定方向为绝对队列响应差异在DMN/前扣带先验内富集，不筛显著ROI再做空间检验。前扣带只是sgACC代理，不构成TMS疗效验证。

## 复现与限制

接续入口为 `python -m analysis.continue_analysis --point_device cuda:0 --probability_device cuda:1`，需从持久会话运行。脚本不安装依赖、不修改神经网络、权重、损失及正式配置；临床/个体数据只写被git排除的中间产物。论文图沿用plot参考的矩阵、点区间结构与低饱和配色，仅保留PDF，表格单独保存。后续PDF尚需在实际生成后进行视觉品评；计算结束不等于已经完成逐图人工核对。

沿用主seed2024；状态模型的10次初始化从该主随机源派生。横断面静息态结果只能支持观察性关联和模型内响应；不作病理因果、疾病进展、临床标志物或真实治疗响应声明。所有ICC不达0.5、负控失败、依赖缺失和阴性检验均保留，不通过换口径追求阳性。

嵌套CV针对固定表征的读出模型；正式权重曾使用自身train数据，不能把这一CV称为整个NeuroTwin重新训练后的完全独立验证。预测主结论以固定独立test为依据。

方法补充来源：[HMM-MAR作者推荐的Python工具](https://github.com/OHBA-analysis/HMM-MAR)、[GLHMM MAR模型](https://glhmm.readthedocs.io/en/latest/key_concepts.html)、[Moran空间随机化](https://pmc.ncbi.nlm.nih.gov/articles/PMC7058611/)、[Nilearn AAL索引说明](https://nilearn.github.io/stable/modules/description/aal.html)。原分析方案及文献仍见[方案](../方案计划/可解释与病理分析方案_20261117.md)。
'''
    path=ROOT/'废弃方案与文件/docs/分析结果/可解释与病理分析_后续阶段_20261117.md'
    temp=path.with_suffix('.tmp.md');temp.write_text(text,encoding='utf-8');temp.replace(path)
    plots(out)


if __name__=='__main__': main()
