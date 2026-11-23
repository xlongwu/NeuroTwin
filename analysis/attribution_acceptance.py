"""I1全量后的faithfulness/sanity/排名验收；负结果归档，不改变预登记参数。"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from analysis.interpretability import DEFAULT_OUT,dump
from analysis.interpretability_report import write_csv
from analysis.next_point_eval import bh_fdr
from analysis.pathology_dynamics import anchor_cube,split_half_rank
from utils.site_subset import parse_site


def normalized_ranks(values):
    ranks=rankdata(values,axis=-1)
    ranks=ranks-ranks.mean(-1,keepdims=True)
    return ranks/np.maximum(np.linalg.norm(ranks,axis=-1,keepdims=True),1e-12)


def alignment_test(a,b,repeats=10000):
    left,right=normalized_ranks(a),normalized_ranks(b)
    observed=float((left*right).sum(1).mean())
    rng=np.random.default_rng(2024);exceed=0
    for start in range(0,repeats,128):
        count=min(128,repeats-start)
        order=np.stack([rng.permutation(a.shape[1]) for _ in range(count)])
        values=np.einsum('nf,nbf->b',left,right[:,order],optimize=True)/len(left)
        exceed+=int((values>=observed-1e-12).sum())
    return observed,(exceed+1)/(repeats+1)


def site_signflip(values,subjects,repeats=10000):
    sites=np.asarray([parse_site(s) for s in subjects])
    sums=np.array([values[sites==s].sum() for s in np.unique(sites)])
    observed=float(values.mean())
    rng=np.random.default_rng(2024)
    null=(rng.choice([-1.,1.],(repeats,len(sums)))@sums)/len(values)
    return observed,float((1+np.sum(null>=observed-1e-12))/(repeats+1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir',type=Path,default=DEFAULT_OUT)
    ns=parser.parse_args();out=ns.out_dir.resolve()
    rows=[];acceptance=[]
    for model in ('P0','概率分段保真'):
        for cohort in ('HC','MDD'):
            folder=out/'中间产物/阶段一'/f'{model}_{cohort}'
            if not (folder/'归因完成.json').exists(): raise ValueError(f'I1全量未完成：{model}/{cohort}')
            chunks=defaultdict(list)
            for path in sorted(folder.glob('归因批次_*.npz')):
                with np.load(path) as data:
                    for key in data.files:
                        if key in ('subjects','IG','短程_ΔMAE','注意力') or key.startswith('随机化_') or key=='输入随机化':
                            value=data[key]
                            if key=='IG': value=value.mean(-1)
                            elif key=='短程_ΔMAE': value=np.abs(value).mean(-1)
                            elif key=='注意力': value=value.mean(1)
                            chunks[key].append(value)
            data={key:np.concatenate(value) for key,value in chunks.items()}
            subjects,ig=anchor_cube(data['subjects'],data['IG'])
            _,occ=anchor_cube(data['subjects'],data['短程_ΔMAE'])
            _,attn=anchor_cube(data['subjects'],data['注意力'])
            a,b=ig.mean(1),occ.mean(1)
            ig_rank,occ_rank=normalized_ranks(a),normalized_ranks(b)
            base={'模型':model,'队列':cohort};local=[]
            for name,values in [('IG',a),('注意力',attn.mean(1))]:
                effect,p=alignment_test(values,b)
                local.append({**base,'检验':name+'与遮挡排名对齐','效应':effect,'p':p,'q':np.nan,
                              '置换':'所有被试共享ROI标签置换，10000次，单侧正相关'})
            original_corr=(ig_rank*occ_rank).sum(1)
            for key in data:
                if key.startswith('随机化_') or key=='输入随机化':
                    _,randomized=anchor_cube(data['subjects'],data[key])
                    correlation=(normalized_ranks(randomized.mean(1))*occ_rank).sum(1)
                    effect,p=site_signflip(original_corr-correlation,subjects)
                    local.append({**base,'检验':key+'_遮挡一致性下降','效应':effect,'p':p,'q':np.nan,
                                  '置换':'以站点为簇的配对符号翻转，10000次，单侧下降'})
            q=bh_fdr(np.array([row['p'] for row in local]))
            for row,value in zip(local,q): row['q']=value
            stable=float(np.nanmedian(split_half_rank(ig)))
            faith=local[0]['效应']>0 and local[0]['q']<.05
            sanity=len(local)>2 and all(row['效应']>0 and row['q']<.05 for row in local[2:])
            attention=local[1]['效应']>0 and local[1]['q']<.05
            accepted=faith and sanity and stable>=.6
            acceptance.append({**base,'排名Spearman中位数':stable,'排名达到0.6':stable>=.6,
                               'IG_faithfulness通过':faith,'随机化检验通过':sanity,
                               '注意力遮挡对齐通过':attention,'I1整体验收':bool(accepted),
                               '未通过处理':'归因保留描述性；不进入验证性病理检验' if not accepted else '个体标记仍需各自ICC≥0.5',
                               '注意力解释':'还需结合置换输出改变量；不凭注意力热图认定机制'})
            rows.extend(local)
    write_csv(out/'表格/归因faithfulness与sanity置换检验.csv',rows)
    write_csv(out/'表格/第一阶段归因验收.csv',acceptance)
    dump(out/'说明/归因验收统计口径.json',{'判据':'预定排名ρ≥0.6；IG与遮挡正对齐、原始IG相对所有随机化控制的一致性下降，BH q<0.05',
         '置换':'10000；seed2024；ROI对齐共享置换，sanity按站点簇符号翻转；逐模型/队列内BH',
         '局限':'sanity具有结构与基线依赖，阴性不能简单等同模型失效；注意力对齐不能证明机制',
         '执行':'只在四份归因全量完成后运行；不通过标记不进入后续验证性检验'})


if __name__=='__main__': main()
