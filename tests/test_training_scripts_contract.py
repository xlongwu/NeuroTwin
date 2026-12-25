"""训练脚本只传递阶段和运行路径，算法参数由唯一配置解析。"""
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from main import parse_args
from model import load_model_config, resolve_checkpoint_data_paths

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which('bash') is None, reason='当前环境未安装 bash，跳过 .sh 脚本契约测试')
def test_pretrain_and_finetune_scripts_share_the_formal_config(tmp_path):
    capture=tmp_path/'argv.txt'
    fake=tmp_path/'python.sh'
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "${CAPTURE:?}"\n')
    fake.chmod(0o755)
    for mode in ('pretrain','finetune'):
        env=os.environ.copy();env.update(PYTHON=str(fake),CAPTURE=str(capture),
            DEVICE='cpu',DATA_ROOT=str(tmp_path/'data'),CHECKPOINT_DIR=str(tmp_path/'weights'))
        result=subprocess.run(['bash',str(ROOT/'scripts'/f'{mode}.sh')],cwd=ROOT,env=env,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        tokens=capture.read_text().splitlines();index=tokens.index('main.py')
        args=parse_args(tokens[index+1:])
        cfg=load_model_config()
        assert args.mode==mode and args.batch_size==cfg['training']['batch_size']
        assert args.cpm_horizon==32 and args.lambda_delta==.3
        assert args.save_training_state and args.data_root==str(tmp_path/'data')
        assert args.condition_arm==('demo' if mode=='pretrain' else 'cat')


@pytest.mark.skipif(shutil.which('bash') is None, reason='当前环境未安装 bash，跳过 .sh 脚本契约测试')
def test_training_scripts_support_calibrated_config_env(tmp_path):
    capture=tmp_path/'argv_calibrated.txt'
    fake=tmp_path/'python.sh'
    fake.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "${CAPTURE:?}"\n')
    fake.chmod(0o755)
    cal_cfg='configs/experiments/local_osc_calibrated.json'
    for mode in ('pretrain','finetune'):
        env=os.environ.copy();env.update(PYTHON=str(fake),CAPTURE=str(capture),
            CONFIG=cal_cfg,DEVICE='cpu',DATA_ROOT=str(tmp_path/'data'))
        result=subprocess.run(['bash',str(ROOT/'scripts'/f'{mode}.sh')],cwd=ROOT,env=env,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        tokens=capture.read_text().splitlines();index=tokens.index('main.py')
        args=parse_args(tokens[index+1:])
        assert args.config==cal_cfg and args.mode==mode
        assert args.use_local_osc is True and args.use_lcr is False
        assert args.lambda_pls==0.5 and args.local_freq_init_hz==0.045
        assert args.checkpoint_dir=='checkpoints/NeuroTwin_V9'
    # Also verify legacy config path alias remains loadable for backward compatibility
    legacy_cfg = load_model_config('configs/experiments/neurotwin_v9.json')
    current_cfg = load_model_config(cal_cfg)
    assert legacy_cfg == current_cfg


def test_finetune_defaults_to_pretrain_hc_weight():
    args=parse_args(['--mode','finetune'])
    assert Path(args.pretrained_weight)==Path(args.checkpoint_dir)/'HC'/'pretrain_best.pt'
    assert Path(args.data_root)==Path(load_model_config()['data_and_split']['data_root'])


def test_resolve_checkpoint_data_paths_migrates_missing_abs_and_respects_override(tmp_path, monkeypatch):
    import model as model_mod
    fake_default=tmp_path/'default_data'
    fake_default.mkdir()
    monkeypatch.setattr(model_mod, 'default_data_root', lambda config_path=None: fake_default)

    abs_args=SimpleNamespace(
        mode='pretrain',
        data_root='/nonexistent_linux_host/Neurotwin_data',
        split_file='/nonexistent_linux_host/Neurotwin_data/subject_split_pretrain.json',
    )
    resolve_checkpoint_data_paths(abs_args)
    assert Path(abs_args.data_root)==fake_default
    assert Path(abs_args.split_file)==fake_default/'subject_split_pretrain.json'

    custom=tmp_path/'custom_data'
    custom.mkdir()
    override_args=SimpleNamespace(
        mode='finetune',
        data_root='/nonexistent_linux_host/Neurotwin_data',
        split_file='/nonexistent_linux_host/Neurotwin_data/subject_split_finetune.json',
    )
    resolve_checkpoint_data_paths(override_args,data_root=custom)
    assert Path(override_args.data_root)==custom
    assert Path(override_args.split_file)==custom/'subject_split_finetune.json'

    missing_rel=SimpleNamespace(
        mode='pretrain',
        data_root='nonexistent_relative_dir_for_test',
        split_file='nonexistent_relative_dir_for_test/subject_split_pretrain.json',
    )
    resolve_checkpoint_data_paths(missing_rel)
    assert Path(missing_rel.data_root)==ROOT/'nonexistent_relative_dir_for_test'
