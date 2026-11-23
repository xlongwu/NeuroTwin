"""只读AAL116分析映射；修正已核实的两个英文转写，不改输入Excel或ROI顺序。"""
from pathlib import Path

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
