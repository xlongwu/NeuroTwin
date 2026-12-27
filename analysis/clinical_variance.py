"""MDD 站点分组 5×3 CV，HC 冻结权重、全程仅共享人口学，不将严重度传入孪生。"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV,GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
import shap
from analysis.clinical_probes import nested_ridge
from analysis.clinical_stratification import phenotypes

FIELDS = ['Age','Sex','Education_Years','Mean_FD_Jenkinson','Effective_TR_sec',
          'FirstEpisode','OnMedication','IllnessDuration_Months','HAMD17_Total','HAMA_Total']


def features(out,root):
    frames, static, dynamics, probes = [], [], [], []
    for split in ('train','val','test'):
        path = out/'中间产物/特征'/f'正式概率方案_HC权重_MDD_仅共享人口学_{split}'
        with np.load(path/'被试特征.npz') as d:
            meta = phenotypes(d['subjects'],root)
            frames.append(meta.assign(split=split))
            static.append(d['真实历史FC'])
            dynamics.append(np.column_stack([d[k] for k in ('标记_NLL','标记_SVR','标记_局灶方差',
                                        '标记_结构化方差','osc_rho_z','osc_freq_z_hz')]))
            probes.append(np.column_stack([d['标记_'+k].mean(1) for k in ('NLL','SVR','局灶方差','结构化方差')]))
    meta = pd.concat(frames,ignore_index=True)
    if meta.Subject_ID.duplicated().any():
        raise ValueError('独立划分交叉')
    return meta,np.vstack(static),np.vstack(dynamics),np.vstack(probes)


def paired(y,pred,base,site):
    rng = np.random.default_rng(2024)
    blocks = [np.flatnonzero(site==s) for s in np.unique(site)]
    diff = (base-y)**2-(pred-y)**2
    draws = np.hstack([rng.choice(b,(1000,len(b))) for b in blocks])
    scores = diff[draws].mean(1)/y[draws].var(1)
    return np.percentile(scores,[2.5,97.5])


def prediction(meta,static,dynamics,out):
    rows = []
    for label in FIELDS[-2:]:
        y = meta[label].to_numpy()
        train = (meta.split!='test').values&np.isfinite(y)
        test = (meta.split=='test').values&np.isfinite(y)
        sites = meta.site.values
        rng = np.random.default_rng(2024)
        fake = y[train].copy()
        for s in np.unique(sites[train]):
            idx = sites[train]==s
            fake[idx] = rng.permutation(fake[idx])
        for name,x in [('静态FC',static),('概率与振子',dynamics),('联合',np.column_stack([static,dynamics]))]:
            def fit(target):
                return nested_ridge(x[train],target,x[test],sites[train],'continuous',
                                    meta.loc[train,['Age','Sex']].values,meta.loc[test,['Age','Sex']].values,sites[test],False)
            pred,_,oof,target,alpha = fit(y[train])
            null = fit(fake)[0]
            if name=='静态FC':
                base = pred
            for group,sel in [('全量',test),('TR2秒',test&meta.Is_TR_2s.values),
                              ('低头动',test&(meta.Mean_FD_Jenkinson.values<=.2))]:
                keep = sel[test]
                actual = y[sel]
                r2 = r2_score(actual,pred[keep])
                lo,hi = paired(actual,pred[keep],base[keep],sites[sel])
                rows.append(dict(评分=label,特征=name,口径=group,训练验证数=train.sum(),测试数=sel.sum(),
                                 alpha=alpha,折外R2=r2_score(target,oof),测试R2=r2,
                                 对FC增量=r2-r2_score(actual,base[keep]),下限=lo,上限=hi,
                                 站点内乱序训练R2=r2_score(actual,null[keep])))
            print(label,name,flush=True)
    pd.DataFrame(rows).to_csv(out/'表格/临床预测_站点嵌套交叉验证.csv',index=False)


def variance(meta,probes,out):
    rows = []
    train = np.flatnonzero(meta.split!='test')
    test = np.flatnonzero(meta.split=='test')
    sites = meta.site.values
    x = meta[FIELDS].values
    for key,y in zip(('NLL','SVR','局灶方差','结构化方差'),probes.T):
        for domain,m in [('采集与人口学',5),('含临床',10)]:
            def solve(ids):
                pipe = make_pipeline(SimpleImputer(strategy='median'),
                                    GradientBoostingRegressor(n_estimators=60,learning_rate=.05,random_state=2024))
                grid = GridSearchCV(pipe,{'gradientboostingregressor__max_depth':[1,2]},
                                    scoring='neg_mean_squared_error',cv=GroupKFold(3))
                return grid.fit(x[ids,:m],y[ids],groups=sites[ids]).best_estimator_
            pred = np.empty(len(train))
            for a,b in GroupKFold(5).split(train,groups=sites[train]):
                pred[b] = solve(train[a]).predict(x[train[b],:m])
            fit = solve(train)
            score = fit.score(x[test,:m],y[test])
            if m==5:
                baseline = score
            values = fit[0].transform(x[test,:m])
            sv = shap.TreeExplainer(fit[1]).shap_values(values)
            importance = permutation_importance(fit[1],values,y[test],random_state=2024,n_repeats=30)
            for i,col in enumerate(FIELDS[:m]):
                rows.append(dict(目标=key,特征集=domain,变量=col,折外R2=r2_score(y[train],pred),
                                 测试R2=score,临床增量=score-baseline,平均绝对SHAP=abs(sv[:,i]).mean(),
                                 置换重要性=importance.importances_mean[i]))
    pd.DataFrame(rows).to_csv(out/'表格/多域归因_独立测试集SHAP与置换重要性.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root',type=Path,required=True)
    parser.add_argument('--out_dir',type=Path,required=True)
    ns = parser.parse_args()
    meta,fc,dyn,probes = features(ns.out_dir,ns.data_root)
    variance(meta,probes,ns.out_dir)
    prediction(meta,fc,dyn,ns.out_dir)
