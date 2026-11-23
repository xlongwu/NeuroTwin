from types import SimpleNamespace

import numpy as np
import torch

from analysis.brain_states import autoregressive_data,leida_vectors,window_state_features
from analysis.clinical_probes import ridge_prediction,fold_normative
from analysis.mechanistic_features import mapped_condition
from analysis.normative_markers import DemographicReference,fit_gaussian_reference,normative_z
from analysis.pathology_dynamics import icc_absolute
from analysis.perturbation_report import moran_surrogates
from analysis.virtual_perturbation import ICCAccumulator,perturb_history
from utils.condition_schema import fit_condition_stats,schema_for
from analysis.aal_atlas import load_analysis_atlas
from analysis.attribution_acceptance import alignment_test,site_signflip


def test_cross_weight_mapping_keeps_absent_hc_clinical_fields_missing():
    specs=schema_for('mdd8')
    train=np.array([[1,25,10,0,3,0,10,8],[2,35,15,1,12,1,24,20]],float)
    source=fit_condition_stats(specs,train,np.ones_like(train,np.uint8),np.arange(2))
    native=SimpleNamespace(specs=schema_for('hc3'),align=lambda subjects:(train[:,:3],np.ones((2,3),np.uint8)))
    condition=mapped_condition(['a','b'],native,source,'仅共享人口学','cpu')
    assert condition['cond_mask'][:,:3].eq(1).all()
    for key in ('cond_mask','cond_z','cond_code'):
        assert condition[key][:,3:].eq(0).all()
    # 临床字段真正为有效0时，屏蔽评分口径仍须保留code_0的有效性。
    native=SimpleNamespace(specs=specs,align=lambda subjects:(train,np.ones_like(train,np.uint8)))
    condition=mapped_condition(['a','b'],native,source,'屏蔽评分','cpu')
    assert condition['cond_mask'][0,5]==1 and condition['cond_code'][0,5]>0
    assert condition['cond_mask'][:,6:].eq(0).all()


def test_normative_reference_recovers_linear_mean_without_test_fitting():
    rng=np.random.default_rng(2024)
    age=rng.normal(35,8,200)
    sex=np.tile([1,2],100)
    site=np.repeat(['a','b'],100)
    values=np.column_stack([age,sex])
    reference=DemographicReference.fit(values,np.ones(200,bool),site)
    design,_=reference.transform(values,np.ones(200,bool),site)
    residual=rng.normal(size=(200,2))
    residual-=design@np.linalg.lstsq(design,residual,rcond=None)[0]
    beta=rng.normal(size=(design.shape[1],2))
    y=design@beta+residual
    coefficient,scale,count=fit_gaussian_reference(design,y)
    np.testing.assert_allclose(coefficient,beta,atol=1e-12)
    np.testing.assert_allclose(normative_z(y,design,coefficient,scale).mean(0),0,atol=1e-12)
    assert (count==200).all()
    unknown,valid=reference.transform(values[:1],np.ones(1,bool),np.array(['new']))
    assert not valid.any() and np.isnan(unknown).all()


def test_ridge_imputation_scaling_and_pca_do_not_use_other_test_samples():
    rng=np.random.default_rng(2024)
    train=rng.normal(size=(80,100))
    train[0,0]=np.nan
    target=np.nan_to_num(train[:,0])+train[:,1]
    test=rng.normal(size=(2,100))
    original=train.copy()
    both,_=ridge_prediction(train,target,test,1.)
    alone,_=ridge_prediction(train,target,test[:1],1.)
    np.testing.assert_allclose(both[:1],alone,rtol=1e-8,atol=1e-8)
    np.testing.assert_array_equal(train,original)


def test_leida_rank_two_solution_matches_explicit_phase_locking_eigenvector():
    rng=np.random.default_rng(2024)
    phase=rng.uniform(-np.pi,np.pi,(2,7,9))
    fast=leida_vectors(phase)
    for b in range(2):
        for t in range(9):
            matrix=np.cos(phase[b,:,t,None]-phase[b,None,:,t])
            _,vectors=np.linalg.eigh(matrix)
            assert abs(np.dot(fast[b,t],vectors[:,-1]))>1-1e-6


def test_mar_regressors_never_cross_window_boundaries():
    raw=np.array([[[1.],[2.],[3.]],[[100.],[200.],[300.]]])
    x,y,index=autoregressive_data(raw,np.zeros(1),np.ones((1,1)))
    np.testing.assert_array_equal(x[:,0],[1,2,100,200])
    np.testing.assert_array_equal(y[:,0],[2,3,200,300])
    np.testing.assert_array_equal(index,[[0,2],[2,4]])


def test_state_occupancy_dwell_and_switching_have_known_values():
    labels=np.array([[0,0,1,1,1,0]])
    values=window_state_features(labels,np.zeros((1,3,6)),2)[0]
    np.testing.assert_allclose(values[:6],[.5,.5,.5,1.5,3.,.4])
    np.testing.assert_allclose(values[-2:],[1.,0.])


def test_streaming_response_icc_matches_full_two_way_anova():
    rng=np.random.default_rng(2024)
    cube=rng.normal(size=(29,8,13))+rng.normal(size=(29,1,13))*2
    accumulator=ICCAccumulator(13)
    accumulator.update(cube[:11]);accumulator.update(cube[11:])
    mean,icc=accumulator.result()
    np.testing.assert_allclose(icc,icc_absolute(cube),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(mean,cube.mean((0,1)))


def test_virtual_phase_perturbation_preserves_power_and_unselected_rois():
    generator=torch.Generator().manual_seed(2024)
    x=torch.randn((3,5,1,64),generator=generator)
    mean=x.mean((2,3),keepdim=True)
    scale=x.std((2,3),keepdim=True,unbiased=False).clamp_min(.01)
    select=np.array([False,True,False,True,False])
    phase=torch.rand((3,2,1,33),generator=generator)*np.pi
    phase[...,0]=0;phase[...,-1]=0
    changed=perturb_history(x,(mean,scale),select,'相位置乱',.5,phase)
    torch.testing.assert_close(torch.fft.rfft(changed,dim=-1).abs(),torch.fft.rfft(x,dim=-1).abs(),atol=2e-5,rtol=2e-5)
    assert torch.equal(changed[:,~select],x[:,~select])
    shifted=perturb_history(x,(mean,scale),select,'平移',1.)
    torch.testing.assert_close(shifted[:,select]-x[:,select],scale[:,select].expand_as(x[:,select]))


def test_spatial_null_preserves_variance_and_moran_quadratic_form():
    rng=np.random.default_rng(2024)
    coordinates=rng.normal(size=(24,3))*30
    values=rng.normal(size=24)
    surrogates,weight=moran_surrogates(values,coordinates,repeats=64)
    x=values-values.mean()
    z=surrogates-surrogates.mean(1,keepdims=True)
    np.testing.assert_allclose(surrogates.mean(1),values.mean(),atol=1e-10)
    np.testing.assert_allclose((z*z).sum(1),x@x,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(np.einsum('bi,ij,bj->b',z,weight,z),x@weight@x,rtol=1e-10,atol=1e-10)


def test_known_atlas_transcription_correction_preserves_input_and_roi_order(tmp_path):
    import pandas as pd
    names=[f'ROI_{i}' for i in range(1,117)]
    abbr=['x']*116
    for index in (8,24): names[index]='Frontal_Mid_Orb_L'
    for index in (9,25): names[index]='Frontal_Mid_Orb_R'
    abbr[24],abbr[25]='ORBsupmed.L','ORBsupmed.R'
    frame=pd.DataFrame({'micro编号':np.arange(1,117),'micro命名':names,'abbr':abbr,'对应网络':['DMN']*116})
    path=tmp_path/'图谱.xlsx';frame.to_excel(path,index=False)
    original=path.read_bytes()
    corrected=load_analysis_atlas(path)
    assert path.read_bytes()==original
    assert corrected.iloc[8]['micro命名']=='Frontal_Mid_Orb_L'
    assert corrected.iloc[24]['micro命名']=='Frontal_Med_Orb_L'
    assert corrected.iloc[25]['micro命名']=='Frontal_Med_Orb_R'
    np.testing.assert_array_equal(corrected['micro编号'],np.arange(1,117))


def test_diagnosis_fold_reference_uses_hc_train_without_mdd_or_test_fitting():
    rng=np.random.default_rng(2024)
    values=rng.normal(size=(40,3))
    labels=np.r_[np.zeros(20),np.ones(20)]
    demo=np.column_stack([rng.uniform(20,60,40),np.tile([1,2],20)])
    sites=np.repeat(['a','b'],20)
    test=rng.normal(size=(4,3))
    a,b=fold_normative(values,labels,test,demo,demo[:4],sites,sites[:4],None)
    polluted=values.copy();polluted[20:]+=1e6
    c,d=fold_normative(polluted,labels,test,demo,demo[:4],sites,sites[:4],None)
    np.testing.assert_allclose(a[:20],c[:20])
    np.testing.assert_allclose(b,d)


def test_attribution_alignment_and_sanity_use_correct_permutation_unit():
    rng=np.random.default_rng(2024)
    x=rng.normal(size=(30,12))
    effect,p=alignment_test(x,x,repeats=256)
    np.testing.assert_allclose(effect,1.)
    assert p<.05
    effect,p=alignment_test(np.ones_like(x),x,repeats=64)
    assert effect==0 and p==1
    # 一个站点的40个重复被试不能假装成40个独立站点以制造显著性。
    _,p=site_signflip(np.ones(40),np.array([f'one-{j}' for j in range(40)]),repeats=1024)
    assert p>.4
