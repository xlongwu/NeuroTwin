"""脑状态：train/val冻结的LEiDA与可选GLHMM MAR状态解，独立test评价。

GLHMM必须事先获得用户安装授权；缺失时明确报告未运行，不以Gaussian EM替代。
"""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy import signal,stats
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score,calinski_harabasz_score

from analysis.interpretability import check_metadata,dump,load_npz,save_npz
from analysis.interpretability_report import inference_rows,write_csv
from analysis.official_inference import OFFICIAL_NAME
from analysis.pathology_dynamics import anchor_cube,icc_absolute
from analysis.normative_markers import native_covariates
from model import ROOT

DEFAULT_OUT = ROOT / 'results/正式可解释与病理分析'

PROTOCOL={'版本':1,'状态数':[8,9,10,11,12],'重复运行':10,'随机源':2024,
          '预处理':'各K64+H32窗口独立0.01–0.08Hz三阶Butterworth零相位滤波；TR=2秒',
          'LEiDA':'cos相位锁定矩阵的解析秩2主特征向量；多数元素取负；MiniBatchKMeans',
          'LEiDA选模':'仅val的CH均值选K；该K下val重复ARI最高的代表运行',
          'HMM':'GLHMM，MAR(1)，train PCA20，state mean/beta/full covariance；最小训练自由能选解',
          'HMM接口':'GLHMM 1.1.2；Viterbi使用parallel CPU分支并将one-hot路径转为状态编号',
          '拟合边界':'仅joint HC/MDD train拟合；val稳定性；test冻结解码',
          '敏感性':'同一冻结模型分别评价96TR窗口与末64TR窗口',
          '局限':'短窗Hilbert边界；相邻锚点重叠；单主seed派生初始化；横断面关联'}


def filtered_windows(series):
    x=np.asarray(series,float)
    if x.ndim!=3 or x.shape[-1]<64:
        raise ValueError('脑状态分析要求[窗口,ROI,TR]且至少64TR')
    sos=signal.butter(3,[.01,.08],btype='bandpass',fs=.5,output='sos')
    return signal.sosfiltfilt(sos,x,axis=-1)


def leida_vectors(phase):
    """cos(φi−φj)=ccᵀ+ssᵀ；仅对2×2 Gram矩阵求特征向量。"""
    c,s=np.cos(phase),np.sin(phase)
    gram=np.stack([np.stack([(c*c).sum(1),(c*s).sum(1)],-1),
                   np.stack([(c*s).sum(1),(s*s).sum(1)],-1)],-2)
    _,vectors=np.linalg.eigh(gram)
    principal=vectors[...,-1]
    v=c*principal[...,0][:,None,:]+s*principal[...,1][:,None,:]
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-12)
    positive=(v>0).sum(1)
    flip=positive>phase.shape[1]/2
    ties=positive==phase.shape[1]/2
    largest=np.take_along_axis(v,np.abs(v).argmax(1)[:,None,:],1)[:,0]
    flip=flip|(ties&(largest>0))
    return np.where(flip[:,None,:],-v,v).transpose(0,2,1).astype(np.float32)


def window_state_features(labels,phase,k):
    rows=[]
    for state,angles in zip(labels,phase):
        fo=np.bincount(state,minlength=k)/len(state)
        starts=np.r_[0,np.flatnonzero(np.diff(state))+1]
        ends=np.r_[starts[1:],len(state)]
        dwell=np.full(k,np.nan)
        for j in range(k):
            lengths=(ends-starts)[state[starts]==j]
            if len(lengths): dwell[j]=lengths.mean()
        transition=np.zeros((k,k))
        np.add.at(transition,(state[:-1],state[1:]),1)
        den=transition.sum(1,keepdims=True)
        transition=np.divide(transition,den,out=np.full_like(transition,np.nan),where=den>0)
        order=np.abs(np.exp(1j*angles).mean(0))
        rows.append(np.r_[fo,fo.max(),dwell,np.mean(state[1:]!=state[:-1]),transition.ravel(),order.mean(),order.std()])
    return np.asarray(rows)


def feature_names(k):
    return [*[f'FO_{j}' for j in range(k)],'maxFO',*[f'停留TR_{j}' for j in range(k)],'切换率',
            *[f'转移_{i}_{j}' for i in range(k) for j in range(k)],'同步性','亚稳态']


def canonical_folders(out,split):
    return [out/'中间产物/特征'/f'{OFFICIAL_NAME}_HC权重_{cohort}_仅共享人口学_{split}' for cohort in ('HC','MDD')]


def prepare_reference(out,split):
    folder=out/'中间产物/状态参照'
    folder.mkdir(parents=True,exist_ok=True)
    sources=canonical_folders(out,split)
    identities=[];count=0
    for source in sources:
        complete=source/'完成.json'
        if not complete.exists(): raise ValueError(f'真实{split}特征窗口尚未全量完成：{source.name}')
        identities.append(json.loads((source/'身份.json').read_text()))
        count+=json.loads(complete.read_text())['锚点数']
    check_metadata(folder/f'{split}_身份.json',{'状态协议':PROTOCOL,'来源':identities})
    raw_path,phase_path=folder/f'{split}_标准化窗口.npy',folder/f'{split}_LEiDA向量.npy'
    done=folder/f'{split}_准备完成.json'
    if not done.exists():
        raw=np.lib.format.open_memmap(raw_path,mode='w+',dtype=np.float32,shape=(count,96,116))
        leading=np.lib.format.open_memmap(phase_path,mode='w+',dtype=np.float32,shape=(count*96,116))
        cursor=0
        for source in sources:
            for path in sorted(source.glob('批次_*.npz')):
                value=load_npz(path)['窗口_真实']
                x=filtered_windows(value)
                phases=np.angle(signal.hilbert(x,axis=-1))
                n=len(x)
                leading[cursor*96:(cursor+n)*96]=leida_vectors(phases).reshape(-1,116)
                z=(x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-6)
                raw[cursor:cursor+n]=z.transpose(0,2,1)
                cursor+=n
        if cursor!=count: raise ValueError('状态参照窗口数不匹配')
        raw.flush();leading.flush()
        dump(done,{'完整窗口数':count,'窗口TR':96})
    return np.load(raw_path,mmap_mode='r'),np.load(phase_path,mmap_mode='r')


def dump_pickle(path,value):
    tmp=path.with_suffix('.tmp.pkl')
    with tmp.open('wb') as stream: pickle.dump(value,stream)
    tmp.replace(path)


def train_leida(out):
    folder=out/'中间产物/状态参照'
    _,train=prepare_reference(out,'train')
    _,val=prepare_reference(out,'val')
    rows=[];models={};validation={}
    rng=np.random.default_rng(2024)
    for k in range(8,13):
        for run in range(10):
            seed=int(rng.integers(0,2**31-1))
            path=folder/f'LEiDA_{k}态_重复{run+1}.pkl'
            if path.exists():
                with path.open('rb') as stream: model=pickle.load(stream)
            else:
                model=MiniBatchKMeans(n_clusters=k,random_state=seed,n_init=1,batch_size=4096,
                                      max_iter=100,max_no_improvement=20)
                model.fit(train)
                dump_pickle(path,model)
            labels=model.predict(val)
            validation[(k,run)]=labels
            models[(k,run)]=model
            rows.append({'方法':'LEiDA','K':k,'重复':run+1,'初始化seed':seed,
                         '训练惯性':model.inertia_,'val_CH':calinski_harabasz_score(val,labels)})
            print(f'[LEiDA] K{k} 重复{run+1}/10',flush=True)
    for row in rows:
        k,run=row['K'],row['重复']-1
        ari=[adjusted_rand_score(validation[(k,run)],validation[(k,other)]) for other in range(10) if other!=run]
        row['val_重复ARI']=float(np.mean(ari))
    scores={k:np.mean([r['val_CH'] for r in rows if r['K']==k]) for k in range(8,13)}
    chosen=max(scores,key=scores.get)
    selected=max((r for r in rows if r['K']==chosen),key=lambda r:r['val_重复ARI'])
    dump_pickle(folder/'LEiDA冻结模型.pkl',models[(chosen,selected['重复']-1)])
    write_csv(out/'表格/LEiDA状态数与重复稳定性.csv',rows)
    dump(folder/'LEiDA完成.json',selected)


def training_pca(raw,components=20):
    dimension=raw.shape[-1]
    total=np.zeros(dimension);second=np.zeros((dimension,dimension));count=0
    for start in range(0,len(raw),128):
        x=np.asarray(raw[start:start+128],float).reshape(-1,dimension)
        total+=x.sum(0);second+=x.T@x;count+=len(x)
    mean=total/count
    covariance=(second-count*np.outer(mean,mean))/(count-1)
    _,vectors=np.linalg.eigh(covariance)
    return mean,vectors[:,-components:][:,::-1]


def autoregressive_data(raw,mean,projection):
    z=(np.asarray(raw)-mean)@projection
    x=z[:,:-1].reshape(-1,projection.shape[1])
    y=z[:,1:].reshape(-1,projection.shape[1])
    length=raw.shape[1]-1
    indices=np.column_stack([np.arange(len(raw))*length,(np.arange(len(raw))+1)*length])
    return x,y,indices


def viterbi_labels(model,x,y,indices):
    """GLHMM 1.1.2实际返回one-hot路径；其serial=True解码分支存在维度错误。"""
    path=np.asarray(model.decode(X=x,Y=y,indices=indices,viterbi=True,serial=False))
    k=model.hyperparameters['K']
    if path.shape!=(len(y),k) or not np.isin(path,[0,1]).all() or not np.all(path.sum(1)==1):
        raise ValueError(f'GLHMM Viterbi路径不是预期的逐TR one-hot状态：{path.shape}')
    return path.argmax(1)


def train_hmm(out):
    if importlib.util.find_spec('glhmm') is None:
        raise ImportError('GLHMM尚未安装；须先取得用户安装授权。HMM未执行，不以其他HMM替代。')
    from glhmm.glhmm import glhmm
    folder=out/'中间产物/状态参照'
    raw,_=prepare_reference(out,'train')
    val,_=prepare_reference(out,'val')
    mean,projection=training_pca(raw)
    save_npz(folder/'HMM训练PCA.npz',mean=mean,projection=projection)
    x,y,indices=autoregressive_data(raw,mean,projection)
    vx,vy,vi=autoregressive_data(val,mean,projection)
    rng=np.random.default_rng(2024)
    rows=[];validation={};models={}
    for k in range(8,13):
        for run in range(10):
            seed=int(rng.integers(0,2**31-1))
            path=folder/f'MAR_HMM_{k}态_重复{run+1}.pkl'
            energy=path.with_suffix('.npz')
            if path.exists() and energy.exists():
                with path.open('rb') as stream: model=pickle.load(stream)
                fe=load_npz(energy)['free_energy']
            else:
                np.random.seed(seed)
                model=glhmm(K=k,covtype='full',model_mean='state',model_beta='state')
                _,_,fe=model.train(X=x,Y=y,indices=indices,options={'cyc':100,'initrep':1,'initcyc':10,
                     'tol':1e-4,'verbose':False,'deactivate_states':False,'serial':True})
                dump_pickle(path,model)
                save_npz(energy,free_energy=np.asarray(fe))
            validation[(k,run)]=viterbi_labels(model,vx,vy,vi)
            models[(k,run)]=model
            rows.append({'方法':'MAR_HMM','K':k,'重复':run+1,'初始化seed':seed,'最终自由能':float(fe[-1]),'迭代次数':len(fe)})
            print(f'[MAR-HMM] K{k} 重复{run+1}/10，自由能{fe[-1]}',flush=True)
    for row in rows:
        k,run=row['K'],row['重复']-1
        row['val_重复ARI']=np.mean([adjusted_rand_score(validation[(k,run)],validation[(k,j)]) for j in range(10) if j!=run])
    selected=min(rows,key=lambda r:r['最终自由能'])
    dump_pickle(folder/'HMM冻结模型.pkl',models[(selected['K'],selected['重复']-1)])
    write_csv(out/'表格/HMM自由能与重复稳定性.csv',rows)
    dump(folder/'HMM完成.json',selected)


def evaluate_states(out,method):
    reference=out/'中间产物/状态参照'
    path=reference/f'{method}冻结模型.pkl'
    if not path.exists(): raise ValueError(f'{method}状态模型未完成拟合')
    with path.open('rb') as stream: model=pickle.load(stream)
    if method=='HMM':
        saved=load_npz(reference/'HMM训练PCA.npz')
        k=model.hyperparameters['K']
    else: k=model.n_clusters
    result_folder=out/'中间产物/状态'
    result_folder.mkdir(parents=True,exist_ok=True)
    fidelity=[];reliability=[];window_rows=[]
    for folder in sorted((out/'中间产物/特征').iterdir()):
        if not (folder/'完成.json').exists(): raise ValueError(f'全量状态输入缺失：{folder.name}')
        meta=json.loads((folder/'身份.json').read_text())
        name,source=meta['来源权重']['模型'],meta['来源权重']['队列']
        cohort,view,split=meta['目标队列'],meta['条件口径'],meta['split']
        chunks=defaultdict(list)
        for batchpath in sorted(folder.glob('批次_*.npz')):
            batch=load_npz(batchpath)
            chunks['anchor_subjects'].append(batch['anchor_subjects'])
            for length in (96,64):
                for kind,key in [('真实','窗口_真实'),('孪生','窗口_孪生')]:
                    x=filtered_windows(batch[key][...,-length:])
                    phase=np.angle(signal.hilbert(x,axis=-1))
                    if method=='LEiDA':
                        leading=leida_vectors(phase)
                        labels=model.predict(leading.reshape(-1,116)).reshape(len(x),length)
                    else:
                        z=(x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-6)
                        hx,hy,indices=autoregressive_data(z.transpose(0,2,1),saved['mean'],saved['projection'])
                        labels=viterbi_labels(model,hx,hy,indices).reshape(len(x),length-1)
                        phase=phase[...,1:]
                    chunks[f'{method}_{length}_{kind}'].append(window_state_features(labels,phase,k))
        data={key:np.concatenate(value) for key,value in chunks.items()}
        subjects,cube=anchor_cube(data['anchor_subjects'],data[f'{method}_96_孪生'])
        destination=result_folder/(folder.name+'.npz')
        result=load_npz(destination) if destination.exists() else {'subjects':subjects}
        if not np.array_equal(result['subjects'],subjects): raise ValueError('两种状态管线被试顺序不一致')
        for key,values in data.items():
            if key=='anchor_subjects': continue
            _,c=anchor_cube(data['anchor_subjects'],values)
            result[key]=c.mean(1)
            if key.endswith('孪生'): result[key.removesuffix('_孪生')]=c.mean(1)
            if split=='test' and key==f'{method}_96_孪生': result[f'{method}_96_锚点']=c
            if split=='test':
                icc=icc_absolute(c)
                for j,label in enumerate(feature_names(k)):
                    reliability.append({'模型':name,'来源权重队列':source,'目标队列':cohort,'条件口径':view,
                                        '方法口径':key,'指标':label,'ICC':icc[j],'通过门槛':bool(icc[j]>=.5)})
        result[method+'_指标名']=np.asarray(feature_names(k),str)
        save_npz(destination,**result)
        if split=='test':
            real=result[f'{method}_96_真实'];twin=result[f'{method}_96_孪生']
            for j,label in enumerate(feature_names(k)):
                valid=np.isfinite(real[:,j])&np.isfinite(twin[:,j])
                r=stats.pearsonr(real[valid,j],twin[valid,j]).statistic if valid.sum()>3 and real[valid,j].std()>1e-12 and twin[valid,j].std()>1e-12 else np.nan
                fidelity.append({'模型':name,'来源权重队列':source,'目标队列':cohort,'条件口径':view,'方法':method,
                                 '指标':label,'n':int(valid.sum()),'真实孪生相关r':r,
                                 '绝对差均值':np.mean(np.abs(real[valid,j]-twin[valid,j])) if valid.any() else np.nan})
            for kind in ('真实','孪生'):
                a,b=result[f'{method}_96_{kind}'],result[f'{method}_64_{kind}']
                for j,label in enumerate(feature_names(k)):
                    ok=np.isfinite(a[:,j])&np.isfinite(b[:,j])
                    r=np.corrcoef(a[ok,j],b[ok,j])[0,1] if ok.sum()>3 and a[ok,j].std()>1e-12 and b[ok,j].std()>1e-12 else np.nan
                    window_rows.append({'模型':name,'来源权重队列':source,'目标队列':cohort,'条件口径':view,
                                        '方法':method,'信号':kind,'指标':label,'96对64窗长相关r':r,
                                        '64减96均值':np.mean(b[ok,j]-a[ok,j]) if ok.any() else np.nan})
        print(f'[{method}] {folder.name}解码完成',flush=True)
    write_csv(out/'表格'/f'{method}_真实与孪生状态保真.csv',fidelity)
    write_csv(out/'表格'/f'{method}_状态标记信度.csv',reliability)
    write_csv(out/'表格'/f'{method}_窗长敏感性.csv',window_rows)
    dump(reference/f'{method}_全量解码完成.json',{'方法':method,'状态数':k,'全部特征单元':True})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--method',choices=['LEiDA','HMM'],required=True)
    ns=parser.parse_args()
    out=ns.out_dir.resolve()
    dump(out/'说明/脑状态分析协议.json',PROTOCOL)
    if ns.method=='LEiDA': train_leida(out)
    else: train_hmm(out)
    evaluate_states(out,ns.method)
    pathology_statistics(out,ns.method)
    state_count_sensitivity(out,ns.method)


def pathology_statistics(out,method):
    """真实组差只检验一次；每个固定权重的孪生组差与HAMD另成检验族。"""
    folder=out/'中间产物/状态'
    rel=pd.read_csv(out/'表格'/f'{method}_状态标记信度.csv')
    group_rows=[];clinical_rows=[]
    for model in (OFFICIAL_NAME,):
        for source in ('HC','MDD'):
            cells={}
            for cohort in ('HC','MDD'):
                stem=f'{model}_{source}权重_{cohort}_仅共享人口学_test'
                values=load_npz(folder/(stem+'.npz'))
                clinical=load_npz(out/'中间产物/特征'/stem/'临床协变量.npz')
                order=[clinical['subjects'].tolist().index(s) for s in values['subjects']]
                clinical={k:v[order] if k in ('subjects','values','valid') else v for k,v in clinical.items()}
                demo,valid,sites=native_covariates(clinical)
                cells[cohort]=(values,clinical,demo,valid,sites)
            hc,mdd=cells['HC'],cells['MDD']
            names=hc[0][method+'_指标名'].tolist()
            def reliability(cohort,kind):
                rows=rel[(rel['模型']==model)&(rel['来源权重队列']==source)&(rel['目标队列']==cohort)&
                         (rel['条件口径']=='仅共享人口学')&(rel['方法口径']==f'{method}_96_{kind}')].set_index('指标')
                return rows.reindex(names)['ICC'].to_numpy()
            for kind in ('真实','孪生'):
                if kind=='真实' and (model,source)!=(OFFICIAL_NAME,'HC'): continue
                key=f'{method}_96_{kind}'
                outcome=np.r_[hc[0][key],mdd[0][key]]
                diagnosis=np.r_[np.zeros(len(hc[0]['subjects'])),np.ones(len(mdd[0]['subjects']))]
                gates=(reliability('HC',kind)>=.5)&(reliability('MDD',kind)>=.5)
                labels=[(name,kind) for name in names]
                rows=inference_rows(diagnosis,outcome,np.r_[hc[3],mdd[3]],np.r_[hc[4],mdd[4]],
                                     np.r_[hc[2],mdd[2]],labels,gates,f'脑状态_{method}_{model}_{source}_{kind}_组差')
                group_rows.extend([{**row,'方法':method,'模型':model,'来源权重队列':source,'信号':kind} for row in rows])
                fields=mdd[1]['fields'].tolist();index=fields.index('HAMD')
                score=mdd[1]['values'][:,index]
                valid=mdd[3]&mdd[1]['valid'][:,index].astype(bool)
                rows=inference_rows(score,mdd[0][key],valid,mdd[4],mdd[2],labels,
                                     reliability('MDD',kind)>=.5,f'脑状态_{method}_{model}_{source}_{kind}_HAMD')
                clinical_rows.extend([{**row,'方法':method,'模型':model,'来源权重队列':source,'信号':kind} for row in rows])
    write_csv(out/'表格'/f'{method}_状态动力学组间检验.csv',group_rows)
    write_csv(out/'表格'/f'{method}_状态动力学临床关联.csv',clinical_rows)


def state_count_sensitivity(out,method):
    """8–12态分别冻结代表解；比较不依赖状态编号的maxFO/切换/平均停留。"""
    reference=out/'中间产物/状态参照'
    table=pd.read_csv(out/'表格'/('LEiDA状态数与重复稳定性.csv' if method=='LEiDA' else 'HMM自由能与重复稳定性.csv'))
    models={}
    for k in range(8,13):
        group=table[table.K==k]
        row=group.loc[group['val_重复ARI'].idxmax()] if method=='LEiDA' else group.loc[group['最终自由能'].idxmin()]
        prefix='LEiDA' if method=='LEiDA' else 'MAR_HMM'
        with (reference/f'{prefix}_{k}态_重复{int(row["重复"])}.pkl').open('rb') as stream:
            models[k]=pickle.load(stream)
    if method=='HMM': pca=load_npz(reference/'HMM训练PCA.npz')
    output=[]
    for folder in sorted((out/'中间产物/特征').iterdir()):
        meta=json.loads((folder/'身份.json').read_text())
        if meta['split']!='test' or meta['条件口径']!='仅共享人口学': continue
        chunks=defaultdict(list);subject_chunks=[]
        for path in sorted(folder.glob('批次_*.npz')):
            batch=load_npz(path)
            subject_chunks.append(batch['anchor_subjects'])
            for kind,key in [('真实','窗口_真实'),('孪生','窗口_孪生')]:
                x=filtered_windows(batch[key])
                phase=np.angle(signal.hilbert(x,axis=-1))
                if method=='LEiDA': leading=leida_vectors(phase).reshape(-1,116)
                else:
                    z=(x-x.mean(-1,keepdims=True))/np.maximum(x.std(-1,keepdims=True),1e-6)
                    hx,hy,indices=autoregressive_data(z.transpose(0,2,1),pca['mean'],pca['projection'])
                for k,model in models.items():
                    if method=='LEiDA': labels=model.predict(leading).reshape(len(x),96)
                    else: labels=viterbi_labels(model,hx,hy,indices).reshape(len(x),95)
                    values=[]
                    for labels_row in labels:
                        n_changes=np.sum(labels_row[1:]!=labels_row[:-1])
                        values.append([np.bincount(labels_row,minlength=k).max()/len(labels_row),
                                       n_changes/(len(labels_row)-1),len(labels_row)/(n_changes+1)])
                    chunks[(kind,k)].append(np.asarray(values))
        subjects=np.concatenate(subject_chunks)
        for (kind,k),parts in chunks.items():
            _,cube=anchor_cube(subjects,np.concatenate(parts))
            values=cube.mean(1);icc=icc_absolute(cube)
            for j,label in enumerate(('maxFO','切换率','平均停留TR')):
                output.append({'方法':method,'模型':meta['来源权重']['模型'],'来源权重队列':meta['来源权重']['队列'],
                               '目标队列':meta['目标队列'],'信号':kind,'K':k,'指标':label,
                               '被试等权均值':values[:,j].mean(),'被试标准差':values[:,j].std(),
                               'ICC':icc[j]})
        print(f'[{method}] {folder.name}状态数敏感性完成',flush=True)
    write_csv(out/'表格'/f'{method}_状态数敏感性.csv',output)


if __name__=='__main__':
    main()
