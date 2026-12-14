"""只读AAL116分析映射；修正已核实的两个英文转写，不改输入Excel或ROI顺序。"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def load_analysis_atlas(path: Path) -> pd.DataFrame:
    atlas=pd.read_excel(path)
    if len(atlas)!=116 or not np.array_equal(atlas['micro编号'].to_numpy(),np.arange(1,117)):
        raise ValueError('分析图谱必须按micro编号1–116排列，与固定BOLD列序对应')
    atlas=atlas.copy()
    atlas['原始micro命名']=atlas['micro命名']
    # 第25/26分区的中文“眶内额上回”、缩写ORBsupmed及标准SPM12顺序均对应Med。
    # 原表把Med写成Mid，和第9/10分区重名；仅匹配已核实的编号+缩写+原名三元组。
    for number,side in ((25,'L'),(26,'R')):
        index=number-1
        if atlas.at[index,'micro命名']==f'Frontal_Mid_Orb_{side}' and atlas.at[index,'abbr']==f'ORBsupmed.{side}':
            atlas.at[index,'micro命名']=f'Frontal_Med_Orb_{side}'
    if atlas['micro命名'].duplicated().any() or atlas['对应网络'].isna().any():
        raise ValueError('分析ROI标签仍有歧义或网络缺失，不能按名称索引')
    return atlas


SUBCORTICAL_ROI_NUMBERS = frozenset({37, 38, 41, 42, 71, 72, 73, 74, 75, 76, 77, 78})


def atlas_anatomical_masks(atlas: pd.DataFrame) -> dict[str, np.ndarray]:
    """按 AAL116 编号返回纯皮层(78)、皮层下(12)、小脑(26)与大脑(90)布尔掩膜。"""
    numbers = atlas['micro编号'].to_numpy(dtype=int)
    cerebrum = (numbers >= 1) & (numbers <= 90)
    subcortical = np.isin(numbers, sorted(SUBCORTICAL_ROI_NUMBERS))
    cortical = cerebrum & (~subcortical)
    cerebellar = (numbers >= 91) & (numbers <= 116)
    return {
        'AAL90_cerebrum': cerebrum,
        'AAL12_subcortical': subcortical,
        'AAL78_cortical': cortical,
        'AAL26_cerebellar': cerebellar,
    }


def rtms_proxy_indices(atlas: pd.DataFrame) -> dict[str, list[int]]:
    """返回临床 rTMS 靶点（Frontal_Mid_L）与 vmPFC/vACC 代理复合体的 0-based 索引。"""
    names = atlas['micro命名'].astype(str).tolist()
    expected = {
        'Frontal_Mid_L': ['Frontal_Mid_L'],
        'vmPFC_vACC': [
            'Frontal_Med_Orb_L', 'Frontal_Med_Orb_R',
            'Rectus_L', 'Rectus_R',
            'Cingulum_Ant_L', 'Cingulum_Ant_R',
        ],
    }
    result: dict[str, list[int]] = {}
    for group, targets in expected.items():
        idxs = []
        for target in targets:
            if target not in names:
                raise ValueError(f'AAL116 图谱缺少预期 ROI：{target}')
            idxs.append(names.index(target))
        result[group] = idxs
    return result


def roi_display_names(atlas: pd.DataFrame) -> np.ndarray:
    """优先返回中文名称；小脑等缺失中文名时自动回退 micro命名。"""
    if '中文名称' in atlas.columns:
        return atlas['中文名称'].fillna(atlas['micro命名']).astype(str).to_numpy()
    return atlas['micro命名'].astype(str).to_numpy()


def resolve_atlas_path(out_dir: Path, data_root: Optional[Path] = None) -> Path:
    """按显式 data_root → 特征元数据 → 标记元数据 → 默认数据根目录解析 AAL116.xlsx。"""
    from model import default_data_root

    candidates: list[Path] = []
    if data_root is not None:
        candidates.append(Path(data_root) / 'AAL116.xlsx')

    out = Path(out_dir)
    for meta_path in sorted((out / '中间产物/特征').glob('*_身份.json')) + sorted((out / '中间产物/特征').glob('*/身份.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if '图谱路径' in meta:
            candidates.append(Path(meta['图谱路径']))
            break

    legacy_id = out / '中间产物/正式概率方案_HC/身份_标记.json'
    if legacy_id.exists():
        meta = json.loads(legacy_id.read_text(encoding='utf-8'))
        if '真实数据目录' in meta:
            candidates.append(Path(meta['真实数据目录']).parents[2] / 'AAL116.xlsx')

    candidates.append(Path(default_data_root()) / 'AAL116.xlsx')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'无法定位 AAL116.xlsx，已检查：{[str(p) for p in candidates]}')
