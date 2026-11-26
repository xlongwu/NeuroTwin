from types import SimpleNamespace

from train import joint_pooled


SPLITS = {mode: {'train': [f'{mode}-train'], 'val': [f'{mode}-val'], 'test': [f'{mode}-test']}
          for mode in ('pretrain', 'finetune')}


class FakeOwner:
    def __init__(self, mode):
        for part in ('train', 'val', 'test'):
            setattr(self, f'{part}_subjects', SPLITS[mode][part])

    def get_train_subjects(self):
        return self.train_subjects

    def get_val_subjects(self):
        return self.val_subjects

    def get_test_subjects(self):
        return self.test_subjects

    def get_condition_meta(self):
        return {}


def fake_base_args(argv):
    mode = argv[argv.index('--mode') + 1]
    return SimpleNamespace(
        mode=mode, condition_group='hc3', condition_arm='demo', cond_d_demo=16,
        cond_d_new=16, cond_dim=32, cond_h_delta=64, cond_delta_style='mlp',
        cond_dropout_p=0.0, cond_dropout_seed=20261008, tfm_layers=4, seed=2024,
        augmentation={'noise_std': 0.005})


def install_fakes(monkeypatch, seen):
    monkeypatch.setattr(joint_pooled, 'base_args', fake_base_args)
    monkeypatch.setattr(joint_pooled, 'pooled_condition_stats',
                        lambda *_: SimpleNamespace(to_dict=lambda: {}))
    monkeypatch.setattr(joint_pooled, 'build_data_loader',
                        lambda saved, *_args, **_kwargs: seen.append(dict(saved.augmentation))
                        or FakeOwner(saved.mode))
    monkeypatch.setattr(joint_pooled, 'build_model_from_args',
                        lambda *_: SimpleNamespace(dim=4, features=4))
    monkeypatch.setattr(joint_pooled, 'NeuroTwinJoint',
                        lambda *_args, **_kwargs: SimpleNamespace(to=lambda device: 'model'))


def test_no_augmentation_disables_every_train_loader(tmp_path, monkeypatch):
    seen = []
    install_fakes(monkeypatch, seen)
    args = SimpleNamespace(data_root=tmp_path, epochs=1, batch_size=4, cache_batch=4,
                           seed=2024, sketch_width=2, rank=2, device='cpu',
                           no_augmentation=True)
    model, _saved, _bundle, _owners = joint_pooled.build_components(args, SPLITS)
    assert model == 'model'
    assert seen == [joint_pooled.AUGMENTATION_OFF, joint_pooled.AUGMENTATION_OFF]

    seen.clear()
    args.no_augmentation = False
    joint_pooled.build_components(args, SPLITS)
    assert seen == [{'noise_std': 0.005}, {'noise_std': 0.005}]
