"""线性探针与独立临床预测：复杂度匹配随机标签控制及嵌套CV评价。

train+val内站点分组嵌套CV；最终模型不读取test标签拟合任何参数。
test置换检验固定已训练预测器，检验独立test中的条件关联，不伪称全流程重训置换。
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from analysis.interpretability import dump, load_npz, save_npz,check_metadata
from analysis.interpretability_report import write_csv
from analysis.next_point_eval import bh_fdr
from analysis.normative_markers import DemographicReference, native_covariates,fit_gaussian_reference,marker_cell
from analysis.official_inference import OFFICIAL_NAME
from analysis.pathology_dynamics import icc_absolute, resolve_site_matched_membership
from analysis.aal_atlas import load_analysis_atlas, resolve_atlas_path
from analysis.interpretability_report import features as marker_features
from model import ROOT, default_data_root
from utils.site_subset import parse_site
from utils.condition_schema import file_sha256

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'
ALPHAS=(.1,1.,10.,100.)
LAYERS=('history_tokens','multiscale_state','phase_features','future_features','condition_embedding',
        'A_eff','A_func','oscillation_gate','相位reliability','L_roi_norm','sigma_roi')
CLINICAL_FEATURES=('预测FC','A_eff','真实历史FC','相位reliability','oscillation_gate','常模电路分数','常模偏离分数','LEiDA_96','HMM_96',
                   '标记_历史_lag1','标记_历史_ACW0','标记_历史_ACW50',
                   '标记_SVR','标记_Slow5占比','标记_Slow4占比','标记_动态残差绝对z','标记_NLL','标记_马氏距离','标记_协方差有效秩')


def pearson(x,y):
    if len(x)<3 or np.std(x)<=1e-12 or np.std(y)<=1e-12:
        return np.nan
    return float(np.corrcoef(x,y)[0,1])


def ridge_prediction(train_x,train_y,test_x,alpha,train_cov=None,test_cov=None):
    """所有填补/缩放/PCA/协变量参数均仅在本折train拟合。"""
    x=np.asarray(train_x,float)
    t=np.asarray(test_x,float)
    finite=np.isfinite(x)
    keep=finite.any(0)
    x,t=x[:,keep],t[:,keep]
    count=np.isfinite(x).sum(0)
    mean=np.nansum(x,0)/np.maximum(count,1)
    x=np.where(np.isfinite(x),x,mean)
    t=np.where(np.isfinite(t),t,mean)
    nuisance_prediction=np.zeros((len(t),)+np.asarray(train_y).shape[1:])
    y=np.asarray(train_y,float)
    if train_cov is not None:
        inverse=np.linalg.pinv(train_cov)
        x_beta=inverse@x
        x,t=x-train_cov@x_beta,t-test_cov@x_beta
        y_beta=inverse@y
        y=y-train_cov@y_beta
        nuisance_prediction=test_cov@y_beta
    center,scale=x.mean(0),x.std(0)
    keep=scale>1e-10
    x=(x[:,keep]-center[keep])/scale[keep]
    t=(t[:,keep]-center[keep])/scale[keep]
    alphas=alpha if isinstance(alpha,(tuple,list)) else (alpha,)
    predictions=[]
    if x.shape[1]:
        dimension=min(64,x.shape[1],len(x)-1)
        if dimension<x.shape[1]:
            pca=PCA(n_components=dimension,svd_solver='randomized',random_state=2024)
            x=pca.fit_transform(x)
            t=pca.transform(t)
    for value in alphas:
        if x.shape[1]==0:
            pred=np.broadcast_to(y.mean(0),(len(t),)+y.shape[1:]).copy()
        else:
            model=Ridge(alpha=value)
            model.fit(x,y)
            pred=model.predict(t)
        predictions.append(pred)
    return (np.stack(predictions) if isinstance(alpha,(tuple,list)) else predictions[0]),nuisance_prediction


def covariate_fold(demo,valid,sites,train,test):
    reference=DemographicReference.fit(demo[train],valid[train],sites[train])
    ct,_=reference.transform(demo[train],valid[train],sites[train])
    # 站点分组CV的外层会出现新站点：只外推全局Age/Sex项，未知站点不伪装成已知站点。
    # 不为新站点估计截距；列全为0并计入外层的站点外推限制。
    cv=np.column_stack([np.ones(len(test)),(demo[test,0]-reference.age_mean)/reference.age_scale,
                        *[(demo[test,1]==v).astype(float) for v in reference.sexes[1:]],
                        *[(sites[test]==v).astype(float) for v in reference.sites[1:]]])
    return ct,cv


def folds(y,sites,kind,count):
    if kind=='site':
        labels=np.argmax(y,axis=1)
        minimum=min(np.unique(labels,return_counts=True)[1])
        n=min(count,int(minimum))
        if n<2: raise ValueError('站点探针每类训练样本不足2人，无法分层CV')
        return list(StratifiedKFold(n_splits=n,shuffle=True,random_state=2024).split(np.zeros(len(y)),labels))
    n=min(count,len(np.unique(sites)))
    if n<2: raise ValueError('站点感知CV至少需要两个站点')
    return list(GroupKFold(n_splits=n).split(np.zeros(len(y)),y,sites))


def fold_normative(train_x,train_y,test_x,train_demo,test_demo,train_sites,test_sites,circuits):
    """诊断任务的HC参照在每个训练折内重拟合，避免全train参照泄漏内层标签。"""
    hc=np.flatnonzero(train_y==0)
    if len(hc)<10: raise ValueError('诊断训练折HC参照不足')
    all_demo=np.r_[train_demo,test_demo];all_sites=np.r_[train_sites,test_sites]
    design_hc,design_all=covariate_fold(all_demo,np.ones(len(all_demo),bool),all_sites,hc,np.arange(len(all_demo)))
    coefficient,scale,_=fit_gaussian_reference(design_hc,train_x[hc])
    combined=np.r_[train_x,test_x]
    z=(combined-design_all@coefficient)/scale
    if circuits is not None:
        z=np.stack([z[:,columns].mean(1) for columns in circuits],-1)
    return z[:len(train_x)],z[len(train_x):]


def select_alpha(x,y,sites,kind,demo,adjust,normative=None):
    errors=[]
    for train,val in folds(y,sites,kind,3):
        if adjust:
            ct,cv=covariate_fold(demo,np.ones(len(y),bool),sites,train,val)
        else:
            ct=cv=None
        xx,xt=x[train],x[val]
        if normative is not None:
            xx,xt=fold_normative(xx,y[train],xt,demo[train],demo[val],sites[train],sites[val],normative[1])
        predictions,nuisance=ridge_prediction(xx,y[train],xt,ALPHAS,ct,cv)
        row=[np.mean(np.square(pred-(y[val]-nuisance))) for pred in predictions]
        errors.append(row)
    return ALPHAS[int(np.argmin(np.mean(errors,axis=0)))]


def nested_ridge(train_x,train_y,test_x,sites,kind,demo_train,demo_test,sites_test,adjust,normative=None):
    oof=np.full_like(np.asarray(train_y,float),np.nan)
    oof_target=np.asarray(train_y,float).copy()
    for train,val in folds(train_y,sites,kind,5):
        alpha=select_alpha(train_x[train],train_y[train],sites[train],kind,demo_train[train],adjust,normative)
        if adjust:
            ct,cv=covariate_fold(demo_train,np.ones(len(train_y),bool),sites,train,val)
        else: ct=cv=None
        xx,xt=train_x[train],train_x[val]
        if normative is not None:
            xx,xt=fold_normative(xx,train_y[train],xt,demo_train[train],demo_train[val],sites[train],sites[val],normative[1])
        pred,nuisance=ridge_prediction(xx,train_y[train],xt,alpha,ct,cv)
        oof[val],oof_target[val]=pred,train_y[val]-nuisance
    alpha=select_alpha(train_x,train_y,sites,kind,demo_train,adjust,normative)
    if adjust:
        all_demo=np.r_[demo_train,demo_test]
        all_sites=np.r_[sites,sites_test]
        ct,cv=covariate_fold(all_demo,np.ones(len(all_demo),bool),all_sites,
                             np.arange(len(train_y)),len(train_y)+np.arange(len(test_x)))
    else: ct=cv=None
    xx,xt=train_x,test_x
    if normative is not None:
        xx,xt=fold_normative(xx,train_y,xt,demo_train,demo_test,sites,sites_test,normative[1])
    prediction,nuisance=ridge_prediction(xx,train_y,xt,alpha,ct,cv)
    return prediction,nuisance,oof,oof_target,alpha


def metric(y,pred,kind):
    if kind in ('diagnosis','sex'):
        return float(roc_auc_score(y,pred)) if len(np.unique(y))==2 else np.nan
    if kind=='site':
        valid=(y.sum(0)>0)&(y.sum(0)<len(y))
        return float(roc_auc_score(y[:,valid],pred[:,valid],average='macro')) if valid.any() else np.nan
    return pearson(y,pred)


def permutation_indices(sites,rng,kind):
    # 预测站点本身时不能在站点内置换其恒定标签；该阳性探针用全test被试置换。
    if kind=='site': return rng.permutation(len(sites))
    indices=np.arange(len(sites))
    for site in np.unique(sites):
        block=np.flatnonzero(sites==site)
        indices[block]=rng.permutation(block)
    return indices


def heldout_permutation(target,prediction,sites,kind,permutations=10000):
    observed=metric(target,prediction,kind)
    if not np.isfinite(observed): return np.nan
    rng=np.random.default_rng(2024)
    exceed=0
    for _ in range(permutations):
        index=permutation_indices(sites,rng,kind)
        null=metric(target[index],prediction,kind)
        # AUC是预登记的单侧高于chance；连续临床关联采用双侧。
        exceed+=bool(null>=observed if kind in ('diagnosis','sex','site') else abs(null)>=abs(observed))
    return (exceed+1)/(permutations+1)


def bootstrap_metric(target,pred,sites,kind,repeats=1000):
    rng=np.random.default_rng(2024)
    blocks=[np.flatnonzero(sites==s) for s in np.unique(sites)]
    values=[]
    for _ in range(repeats):
        index=np.concatenate([rng.choice(block,len(block),replace=True) for block in blocks])
        values.append(metric(target[index],pred[index],kind))
    return np.nanpercentile(values,[2.5,97.5])


def bootstrap_difference(target,left,right,sites,kind):
    rng=np.random.default_rng(2024)
    blocks=[np.flatnonzero(sites==s) for s in np.unique(sites)]
    difference=[]
    for _ in range(1000):
        index=np.concatenate([rng.choice(b,len(b),replace=True) for b in blocks])
        difference.append(metric(target[index],left[index],kind)-metric(target[index],right[index],kind))
    return np.nanpercentile(difference,[2.5,97.5])


@lru_cache(maxsize=12)
def load_cell(root,model,source,cohort,view,split,data_root=None):
    folder=root/'中间产物/特征'/f'{model}_{source}权重_{cohort}_{view}_{split}'
    if not (folder/'完成.json').exists(): raise ValueError(f'全量特征未就绪：{folder.name}')
    data=load_npz(folder/'被试特征.npz')
    norm=root/'中间产物/常模'/f'{model}_{source}权重'/f'{cohort}_{split}_个体偏离.npz'
    if norm.exists():
        n=load_npz(norm)
        order=[n['subjects'].tolist().index(s) for s in data['subjects']]
        data['常模电路分数'],data['常模偏离分数']=n['circuit'][order],n['z'][order]
        atlas=load_analysis_atlas(resolve_atlas_path(root,data_root))
        raw,labels=marker_features({key.removeprefix('标记_'):value for key,value in data.items() if key.startswith('标记_')},atlas)
        if not np.array_equal(np.asarray(labels,str),n['labels']): raise ValueError('折内常模原始标记列不一致')
        data['常模原始标记']=raw
    state=root/'中间产物/状态'/f'{model}_{source}权重_{cohort}_{view}_{split}.npz'
    if state.exists():
        s=load_npz(state)
        order=[s['subjects'].tolist().index(subject) for subject in data['subjects']]
        for key in ('LEiDA_96','HMM_96'):
            if key in s: data[key]=s[key][order]
    return data,load_npz(folder/'临床协变量.npz')


def stacked_data(root,model,source,cohorts,view,splits,data_root=None):
    blocks,clinical=[],[]
    labels=[]
    for cohort in cohorts:
        for split in splits:
            x,c=load_cell(root,model,source,cohort,view,split,data_root=data_root)
            blocks.append(x)
            clinical.append(c)
            labels.extend([cohort=='MDD']*len(x['subjects']))
    common=set.intersection(*(set(b) for b in blocks))
    data={key:np.concatenate([b[key] for b in blocks]) for key in common}
    demo=[];valid=[];sites=[]
    for c in clinical:
        d,v,s=native_covariates(c)
        demo.append(d);valid.append(v);sites.append(s)
    return data,np.asarray(labels,float),np.concatenate(demo),np.concatenate(valid),np.concatenate(sites),clinical


def clinical_target(clinical,field):
    values,valid=[],[]
    for c in clinical:
        fields=c['fields'].tolist()
        if field not in fields:
            values.append(np.full(len(c['subjects']),np.nan));valid.append(np.zeros(len(c['subjects']),bool))
        else:
            j=fields.index(field)
            values.append(c['values'][:,j].astype(float));valid.append(c['valid'][:,j].astype(bool))
    return np.concatenate(values),np.concatenate(valid)


@lru_cache(maxsize=24)
def test_marker_cube(root,model,source,cohort,view,data_root=None):
    atlas=load_analysis_atlas(resolve_atlas_path(root,data_root))
    folder=root/'中间产物/特征'/f'{model}_{source}权重_{cohort}_{view}_test'
    value=marker_cell(folder,atlas)
    return value['cube'],value['labels'],atlas


def quality_columns(root,model,source,cohorts,view,feature,data_root=None):
    if feature.startswith('标记_') or feature in ('相位reliability','oscillation_gate'):
        name=feature.removeprefix('标记_')
        cubes=[]
        for cohort in cohorts:
            cube,labels,atlas=test_marker_cube(root,model,source,cohort,view,data_root=data_root)
            first_roi=str(atlas['micro命名'].iloc[0])
            if name=='有效时距' or ((name,'全脑') in labels and (name,first_roi) not in labels):
                columns=[labels.index((name,'全脑'))]
            else:
                columns=[labels.index((name,roi)) for roi in atlas['micro命名']]
            cubes.append(cube[:,:,columns])
        return icc_absolute(np.concatenate(cubes))>=.5
    if feature in ('LEiDA_96','HMM_96'):
        cubes=[]
        for cohort in cohorts:
            path=root/'中间产物/状态'/f'{model}_{source}权重_{cohort}_{view}_test.npz'
            with np.load(path) as data: cubes.append(data[feature+'_锚点'])
        return icc_absolute(np.concatenate(cubes))>=.5
    return None


def fit_task(root,model,source,feature,target,kind,cohorts,view,adjust,matched=False,data_root=None):
    cache=root/'中间产物/线性探针与预测'
    cache.mkdir(parents=True,exist_ok=True)
    stem=f'{model}_{source}_{feature}_{target}_{view}_{"调整" if adjust else "原始"}'
    signature={'代码SHA256':file_sha256(Path(__file__)),'cohorts':list(cohorts),'view':view,
               'target':target,'feature':feature,'adjust':adjust,'matched':matched,'输入':{}}
    for cohort in cohorts:
        for split in ('train','val','test'):
            key=f'{model}_{source}权重_{cohort}_{view}_{split}'
            identity=root/'中间产物/特征'/key/'身份.json'
            signature['输入'][key]=file_sha256(identity)
            derived=None;array_key=None
            if feature.startswith('常模'):
                derived=root/'中间产物/常模'/f'{model}_{source}权重'/f'{cohort}_{split}_个体偏离.npz'
                array_key='circuit' if feature=='常模电路分数' else 'z'
            elif feature in ('LEiDA_96','HMM_96'):
                derived=root/'中间产物/状态'/(key+'.npz');array_key=feature
            if derived is not None and derived.exists():
                with np.load(derived) as value:
                    if array_key in value:
                        digest=hashlib.sha256(value['subjects'].tobytes()+value[array_key].tobytes()).hexdigest()
                        signature['输入'][key+'_派生特征']=digest
    metric_file=cache/(stem+'_指标.json')
    if metric_file.exists():
        check_metadata(cache/(stem+'_身份.json'),signature)
        return json.loads(metric_file.read_text())
    train,cohort_train,dt,vt,st,ct=stacked_data(root,model,source,cohorts,view,('train','val'),data_root=data_root)
    test,cohort_test,de,ve,se,ce=stacked_data(root,model,source,cohorts,view,('test',),data_root=data_root)
    if feature not in train or feature not in test:
        return {'模型':model,'来源权重队列':source,'特征':feature,'目标':target,'协变量调整':adjust,'状态':'依赖特征未就绪'}
    if target=='cohort': yt,ye=cohort_train,cohort_test
    elif target=='site':
        classes,counts=np.unique(st[vt],return_counts=True)
        classes=classes[counts>=6]
        vt=vt&np.isin(st,classes)
        yt=(st[:,None]==classes).astype(float)
        ye=(se[:,None]==classes).astype(float)
        ve=ve&np.isin(se,classes)
    elif target in ('Age','Sex'):
        j=0 if target=='Age' else 1
        yt,ye=dt[:,j],de[:,j]
        if target=='Sex':
            classes=np.unique(yt[vt])
            if len(classes)!=2: raise ValueError('Sex探针当前要求两个已登记有效类别')
            yt,ye=(yt==classes[1]).astype(float),(ye==classes[1]).astype(float)
    else:
        yt,mt=clinical_target(ct,target);ye,me=clinical_target(ce,target)
        vt,ve=vt&mt,ve&me
    if matched:
        membership=resolve_site_matched_membership(
            np.r_[train['subjects'],test['subjects']],
            np.r_[cohort_train,cohort_test],
            np.r_[dt,de],
            np.r_[vt,ve],
            np.r_[st,se],
            split_file=ROOT/'data/splits/site_matched_subset.json',
            min_per_group=10,
        )
        vt=vt&np.isin(train['subjects'],list(membership))
        ve=ve&np.isin(test['subjects'],list(membership))
    normative=None
    feature_key=feature
    if feature.startswith('常模'):
        if kind=='diagnosis':
            feature_key='常模原始标记'
            circuits=None
            if feature=='常模电路分数':
                n=load_npz(root/'中间产物/常模'/f'{model}_{source}权重/HC_train_个体偏离.npz')
                labels=[tuple(v) for v in n['labels']]
                atlas=load_analysis_atlas(resolve_atlas_path(root,data_root))
                rois=atlas['micro命名'].to_numpy(str);net=atlas['对应网络'].to_numpy(str)
                masks={'DMN':net=='DMN','扣带':np.char.startswith(rois,'Cingulum'),
                       'FPN_图谱FN':net=='FN','SN':net=='SN'}
                circuits=[[labels.index((marker,roi)) for roi in rois[masks[network]]]
                          for marker,network in n['circuit_labels']]
            normative=(True,circuits)
        vt=vt&np.isfinite(train[feature_key]).any(1)
        ve=ve&np.isfinite(test[feature_key]).any(1)
    vt=vt&np.isfinite(yt).all(1) if yt.ndim==2 else vt&np.isfinite(yt)
    ve=ve&np.isfinite(ye).all(1) if ye.ndim==2 else ve&np.isfinite(ye)
    x,t=train[feature_key][vt],test[feature_key][ve]
    y,z=yt[vt],ye[ve]
    quality=quality_columns(root,model,source,cohorts,view,feature,data_root=data_root)
    if feature.startswith('常模') and kind!='diagnosis':
        folder=root/'中间产物/常模'/f'{model}_{source}权重'
        hc=load_npz(folder/'HC_test_个体偏离.npz');mdd=load_npz(folder/'MDD_test_个体偏离.npz')
        if feature=='常模电路分数':
            gate=load_npz(folder/'电路训练尺度与门槛.npz')
            quality=gate['negative_control_pass']&(hc['circuit_icc']>=.5)&(mdd['circuit_icc']>=.5)
        else:
            quality=mdd['negative_control_pass']&(hc['icc']>=.5)&(mdd['icc']>=.5)&(hc['raw_icc']>=.5)&(mdd['raw_icc']>=.5)
    before_quality=x.shape[1]
    if quality is not None:
        if not quality.any():
            return {'模型':model,'来源权重队列':source,'特征':feature,'目标':target,'协变量调整':adjust,
                    '状态':'信度或负控门槛未通过_未做验证性预测','trainval_n':len(y),'独立test_n':len(z),'通过质量门槛维度':0}
        x,t=x[:,quality],t[:,quality]
    if len(y)<20 or len(z)<10: return {'模型':model,'来源权重队列':source,'特征':feature,'目标':target,'状态':'完整病例不足'}
    pred,nuisance,oof,oof_target,alpha=nested_ridge(x,y,t,st[vt],kind,dt[vt],de[ve],se[ve],adjust,normative)
    z=z-nuisance
    observed=metric(z,pred,kind)
    rng=np.random.default_rng(2024)
    order=permutation_indices(st[vt],rng,kind)
    cy=y[order]
    control,control_nuisance,_,_,control_alpha=nested_ridge(x,cy,t,st[vt],kind,dt[vt],de[ve],se[ve],adjust,normative)
    control_target=ye[ve][permutation_indices(se[ve],rng,kind)]-control_nuisance
    control_score=metric(control_target,control,kind)
    interval=bootstrap_metric(z,pred,se[ve],kind)
    p=heldout_permutation(z,pred,se[ve],kind)
    # 原始历史FC基线使用完全相同的train/test病例和协变量折，避免样本差异冒充改善。
    baseline_key=hashlib.sha256(str((model,source,target,adjust,view,matched,signature['代码SHA256'])).encode()+
                                train['subjects'][vt].tobytes()+test['subjects'][ve].tobytes()+y.tobytes()).hexdigest()
    baseline_file=cache/f'静态FC基线_{baseline_key}.npz'
    if feature=='真实历史FC':
        base_pred=pred
        if not baseline_file.exists(): save_npz(baseline_file,prediction=pred,nuisance=nuisance)
    elif baseline_file.exists():
        baseline_saved=load_npz(baseline_file)
        base_pred=baseline_saved['prediction']
        if not np.allclose(baseline_saved['nuisance'],nuisance): raise ValueError('静态FC基线的协变量病例不一致')
    else:
        base_pred,base_nuisance,_,_,_=nested_ridge(train['真实历史FC'][vt],y,test['真实历史FC'][ve],
                                                 st[vt],kind,dt[vt],de[ve],se[ve],adjust)
        if not np.allclose(base_nuisance,nuisance): raise ValueError('静态FC基线的协变量参数不一致')
        save_npz(baseline_file,prediction=base_pred,nuisance=base_nuisance)
    baseline_score=metric(z,base_pred,kind)
    difference_interval=bootstrap_difference(z,pred,base_pred,se[ve],kind)
    # 预测、真实评分、被试ID不写公开表。
    save_npz(cache/(stem+'.npz'),subjects=test['subjects'][ve],target=z,prediction=pred,
             control=control,oof=oof,oof_target=oof_target,sites=se[ve])
    row={'模型':model,'来源权重队列':source,'特征':feature,'目标':target,'条件口径':view,
            '协变量调整':adjust,'状态':'完成','trainval_n':len(y),'独立test_n':len(z),
            '原始特征维度':x.shape[1],'PCA上限':64,'alpha':alpha,'control_alpha':control_alpha,
            '质量门槛前维度':before_quality,'通过质量门槛维度':x.shape[1],
            'trainval_排除人数':int(len(yt)-len(y)),'独立test_排除人数':int(len(ye)-len(z)),
            '指标':'AUC' if kind in ('diagnosis','sex','site') else 'Pearson_r',
            '嵌套CV指标':metric(oof_target,oof,kind),'独立test指标':observed,
            'CI下限':interval[0],'CI上限':interval[1],'p':p,'q':np.nan,
            '随机标签控制指标':control_score,'选择性差值':observed-control_score,
            '同病例静态FC基线指标':baseline_score,'相对静态FC差值':observed-baseline_score,
            '基线差值CI下限':difference_interval[0],'基线差值CI上限':difference_interval[1],
            'MAE':mean_absolute_error(z,pred) if kind not in ('diagnosis','sex','site') else np.nan,
            '置换口径':'固定独立训练预测器；test标签全局置换' if kind=='site' else '固定独立训练预测器；test标签站内置换'}
    clean={key:None if isinstance(value,(float,np.floating)) and not np.isfinite(value) else value for key,value in row.items()}
    check_metadata(cache/(stem+'_身份.json'),signature)
    dump(metric_file,clean)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--data_root',type=Path,default=None)
    parser.add_argument('--part',choices=['probe','clinical'],required=True)
    parser.add_argument('--features',nargs='+',help='仅执行指定的既有特征；用于依赖补齐后的补做')
    ns=parser.parse_args()
    part_name='线性探针' if ns.part=='probe' else '独立临床预测'
    table=ns.out_dir/'表格'/f'{part_name}.csv'
    rows=pd.read_csv(table).to_dict('records') if ns.features and table.exists() else []
    if ns.features:
        rows=[row for row in rows if row.get('特征') not in ns.features]
    for model in (OFFICIAL_NAME,):
        for source in ('HC','MDD'):
            selected=LAYERS if ns.part=='probe' else CLINICAL_FEATURES
            if ns.features:
                if any(feature not in selected for feature in ns.features): raise ValueError('请求的特征不在当前分析登记列表')
                selected=tuple(ns.features)
            tasks=[('cohort','diagnosis',('HC','MDD'),'仅共享人口学',False,True)]
            if ns.part=='probe':
                tasks += [('site','site',('HC','MDD'),'仅共享人口学',False,False),
                          ('Age','age',('HC','MDD'),'仅共享人口学',False,False),
                          ('Sex','sex',('HC','MDD'),'仅共享人口学',False,False)]
            tasks += [('HAMD','HAMD',('MDD',),'屏蔽评分',False,False),
                      ('HAMD','HAMD',('MDD',),'屏蔽评分',True,False)]
            for feature in selected:
                for target,kind,cohorts,view,adjust,matched in tasks:
                    if feature.startswith('常模'):
                        view='仅共享人口学'
                    row=fit_task(ns.out_dir.resolve(),model,source,feature,target,kind,cohorts,view,adjust,matched,data_root=ns.data_root)
                    if row: rows.append(row)
                    print(f'[{ns.part}/{model}/{source}/{feature}/{target}/{adjust}] 完成',flush=True)
            # 每个单元及时落表；不把中途完成的少量探针当完整分析结论。
            write_csv(table,rows)
            load_cell.cache_clear()
            test_marker_cube.cache_clear()
    frame=pd.DataFrame(rows)
    if 'p' in frame:
        for _,index in frame.groupby(['目标','协变量调整']).groups.items():
            p=frame.loc[index,'p'].dropna()
            if len(p): frame.loc[p.index,'q']=bh_fdr(p.to_numpy())
    write_csv(table,frame.to_dict('records'))
    dump(ns.out_dir/'说明'/f'{part_name}预测协议.json',{'拟合':'train+val内外层站点CV；所有填补/缩放/PCA在每个训练折内拟合',
        '置换':'独立test固定预测器的标签置换10000次，连续目标双侧，AUC单侧；不是全流程重训置换',
        '控制':'训练与test各自置乱标签，重复同一嵌套CV/PCA/岭复杂度',
        '局限':'跨站点CV的未知站点不估计截距，仅外推全局人口学项；单seed，横断面关联'})


if __name__=='__main__':
    main()
