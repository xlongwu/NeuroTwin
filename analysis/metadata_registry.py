# coding=utf-8
"""统一只读元信息与预处理总表加载模块。

从 ``data_root / '元数据与预处理整理/汇总表/被试级全量元信息与预处理总表.csv'`` 加载并清洗
人口学、临床、头动、扫描仪与 V1/V2 预处理信息，仅提供只读对齐与脱敏汇总接口，不修改原始数据或模型条件。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from model import default_data_root

DEFAULT_METADATA_REL = Path('元数据与预处理整理/汇总表/被试级全量元信息与预处理总表.csv')
SITE_METADATA_REL = Path('元数据与预处理整理/汇总表/站点级设备与采集参数总表.csv')

NONNEG_CLINICAL_COLS: tuple[str, ...] = (
    'Sex',
    'Age',
    'Education_Years',
    'FirstEpisode',
    'OnMedication',
    'EverMedication',
    'IllnessDuration_Months',
    'AgeOfOnset',
    'EpisodeCount',
    'CurrentEpisodeDuration_Months',
    'HAMD17_Total',
    'HAMA_Total',
    'CGIS',
    'RRS',
    'TreatmentResponsive',
    'FamilyHistory',
)

PHYSICAL_NUMERIC_COLS: tuple[str, ...] = (
    'Local_TR_sec',
    'Paper_TR_ms',
    'Paper_TE_ms',
    'Field_Strength_T',
    'Local_TimePoints',
    'RawFunImg_QC_Score',
    'RawT1Img_QC_Score',
    'Max_Trans_mm',
    'Max_Rot_deg',
    'Mean_FD_Power',
    'Pct_FD_Power_gt05',
    'Pct_FD_Power_gt02',
    'Mean_FD_Jenkinson',
    'Mean_FD_VanDijk',
)


def resolve_metadata_csv(data_root: Optional[Path] = None, rel_path: Path = DEFAULT_METADATA_REL) -> Path:
    """基于 data_root 解析元信息表路径，不硬编码绝对路径。"""
    root = Path(data_root) if data_root is not None else default_data_root()
    return root / rel_path


def clean_numeric_series(series: pd.Series, reject_negative: bool = False) -> pd.Series:
    """将 '-', '[]', '？' 等非数值字符转为 NaN；可选将负值哨兵（如 -9999/-1）转为 NaN。"""
    cleaned = pd.to_numeric(series, errors='coerce').astype(np.float64)
    if reject_negative:
        cleaned = cleaned.mask(cleaned < 0.0, np.nan)
    return cleaned


def _derive_pipeline_short(version: pd.Series) -> pd.Series:
    v = version.fillna('').astype(str).str.strip()
    return np.where(
        v == 'V1',
        'V1_DPARSF_4mm',
        np.where(v == 'V2', 'V2_DPABISurf_AROMA_6mm', 'Other'),
    )


def _derive_field_label(field_t: pd.Series) -> pd.Series:
    return np.where(
        np.isclose(field_t, 3.0, atol=0.1),
        '3.0T',
        np.where(np.isclose(field_t, 1.5, atol=0.1), '1.5T', 'Other'),
    )


def _derive_eyes_clean(eyes: pd.Series) -> pd.Series:
    s = eyes.fillna('').astype(str).str.strip().str.lower()
    return np.where(
        s == 'closed',
        'closed',
        np.where(s == 'open', 'open', 'Unspecified'),
    )


def load_subject_metadata(
    data_root: Optional[Path] = None,
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """只读加载并清洗被试级全量元信息与预处理总表，统一重算头动与 TR 派生列。"""
    path = Path(csv_path) if csv_path is not None else resolve_metadata_csv(data_root)
    if not path.exists():
        raise FileNotFoundError(f'未找到被试元信息总表: {path}')

    df = pd.read_csv(path, low_memory=False)
    if 'Subject_ID' not in df.columns:
        raise ValueError(f'元信息表缺少 Subject_ID 列: {path}')
    df['Subject_ID'] = df['Subject_ID'].astype(str).str.strip()
    dup_mask = df['Subject_ID'].duplicated(keep=False)
    if dup_mask.any():
        dups = df.loc[dup_mask, 'Subject_ID'].unique().tolist()[:5]
        raise ValueError(f'元信息表存在重复 Subject_ID（共 {int(dup_mask.sum())} 行）: {dups}')

    for col in NONNEG_CLINICAL_COLS:
        if col in df.columns:
            df[col] = clean_numeric_series(df[col], reject_negative=True)
    for col in PHYSICAL_NUMERIC_COLS:
        if col in df.columns:
            df[col] = clean_numeric_series(df[col], reject_negative=True)

    local_tr = df['Local_TR_sec'] if 'Local_TR_sec' in df.columns else pd.Series(np.nan, index=df.index)
    paper_tr_ms = df['Paper_TR_ms'] if 'Paper_TR_ms' in df.columns else pd.Series(np.nan, index=df.index)
    eff_tr = local_tr.fillna(paper_tr_ms / 1000.0)
    df['Effective_TR_sec'] = eff_tr.astype(np.float64)
    df['Is_TR_2s'] = (np.isfinite(df['Effective_TR_sec']) & np.isclose(df['Effective_TR_sec'], 2.0, atol=0.05)).astype(bool)

    max_trans = df['Max_Trans_mm'] if 'Max_Trans_mm' in df.columns else pd.Series(np.nan, index=df.index)
    max_rot = df['Max_Rot_deg'] if 'Max_Rot_deg' in df.columns else pd.Series(np.nan, index=df.index)
    fd_jenk = df['Mean_FD_Jenkinson'] if 'Mean_FD_Jenkinson' in df.columns else pd.Series(np.nan, index=df.index)
    fd_pow = df['Mean_FD_Power'] if 'Mean_FD_Power' in df.columns else pd.Series(np.nan, index=df.index)

    hm_valid = (
        np.isfinite(max_trans)
        & np.isfinite(max_rot)
        & np.isfinite(fd_jenk)
        & np.isfinite(fd_pow)
    )
    df['HeadMotion_Valid'] = hm_valid.astype(bool)
    # 注意：原始 Exclude_MaxHeadMotion_3mm3deg 在 V2 实际为 0.5mm/0.5°，必须基于连续列统一重算
    df['Uniform_Exclude_3mm3deg'] = (hm_valid & ((max_trans > 3.0) | (max_rot > 3.0))).astype(bool)
    df['Uniform_Exclude_FD_Jenk02'] = (hm_valid & (fd_jenk > 0.2)).astype(bool)
    df['Uniform_LowMotion_Pass'] = (
        hm_valid & (~df['Uniform_Exclude_3mm3deg']) & (~df['Uniform_Exclude_FD_Jenk02'])
    ).astype(bool)

    ver_col = df['Version'] if 'Version' in df.columns else pd.Series('', index=df.index)
    df['Pipeline_Short'] = pd.Series(_derive_pipeline_short(ver_col), index=df.index, dtype=object)

    vendor_col = df['Scanner_Vendor'] if 'Scanner_Vendor' in df.columns else pd.Series('', index=df.index)
    vendor_str = vendor_col.fillna('Unknown').astype(str).str.strip().replace('', 'Unknown')
    df['Scanner_Vendor_Clean'] = vendor_str

    field_col = df['Field_Strength_T'] if 'Field_Strength_T' in df.columns else pd.Series(np.nan, index=df.index)
    df['Field_Strength_Label'] = pd.Series(_derive_field_label(field_col), index=df.index, dtype=object)

    eyes_col = df['Eyes_Condition'] if 'Eyes_Condition' in df.columns else pd.Series('', index=df.index)
    df['Eyes_Clean'] = pd.Series(_derive_eyes_clean(eyes_col), index=df.index, dtype=object)
    return df


def align_subject_metadata(
    subjects: Sequence[str],
    df: pd.DataFrame,
    strict: bool = True,
) -> pd.DataFrame:
    """按输入 Subject_ID 列表的精确顺序对齐元信息，strict=True 时缺失任何被试均报错。"""
    subj_list = [str(s).strip() for s in subjects]
    indexed = df.set_index('Subject_ID', drop=False)
    missing = [s for s in subj_list if s not in indexed.index]
    if missing and strict:
        uniq_missing = list(dict.fromkeys(missing))
        raise KeyError(
            f'元信息表缺少 {len(uniq_missing)} 个被试（共 {len(missing)} 条记录），样例: {uniq_missing[:5]}'
        )
    aligned = indexed.reindex(subj_list).reset_index(drop=True)
    aligned['Subject_ID'] = subj_list
    return aligned


def _median_iqr(series: pd.Series) -> tuple[float, float, int]:
    vals = pd.to_numeric(series, errors='coerce').to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float('nan'), float('nan'), 0
    q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25), int(len(vals))


def summarize_aal116_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """生成 AAL116 全队列按 (队列, 划分) 的脱敏汇总表（不含任何逐被试 ID）。"""
    if 'In_Neurotwin_AAL116' in df.columns:
        aal = df[clean_numeric_series(df['In_Neurotwin_AAL116']) == 1.0].copy()
    else:
        aal = df.copy()

    # 计算 test 集 HC vs MDD Mann-Whitney U p 值（仅填于 test 行）
    hc_test = aal[(aal['Group'] == 'HC') & (aal.get('Split_Pretrain', pd.Series('', index=aal.index)) == 'test')]
    mdd_test = aal[(aal['Group'] == 'MDD') & (aal.get('Split_Finetune', pd.Series('', index=aal.index)) == 'test')]
    mwu_cols = ('Age', 'Education_Years', 'Mean_FD_Power', 'Mean_FD_Jenkinson', 'Max_Trans_mm', 'Max_Rot_deg')
    mwu_p: Dict[str, float] = {}
    for col in mwu_cols:
        if col in aal.columns:
            a = pd.to_numeric(hc_test[col], errors='coerce').dropna().to_numpy(dtype=np.float64)
            b = pd.to_numeric(mdd_test[col], errors='coerce').dropna().to_numpy(dtype=np.float64)
            if len(a) >= 2 and len(b) >= 2:
                mwu_p[col] = float(stats.mannwhitneyu(a, b, alternative='two-sided').pvalue)
            else:
                mwu_p[col] = float('nan')
        else:
            mwu_p[col] = float('nan')

    rows: List[dict] = []
    for cohort, split_col in (('HC', 'Split_Pretrain'), ('MDD', 'Split_Finetune')):
        c_df = aal[aal['Group'] == cohort]
        for split in ('train', 'val', 'test', '合计'):
            sub = c_df if split == '合计' else c_df[c_df[split_col] == split]
            n = len(sub)
            if n == 0:
                continue
            v1_n = int((sub['Version'] == 'V1').sum()) if 'Version' in sub.columns else 0
            v2_n = int((sub['Version'] == 'V2').sum()) if 'Version' in sub.columns else 0

            sex_s = pd.to_numeric(sub['Sex'], errors='coerce') if 'Sex' in sub.columns else pd.Series(dtype=float)
            sex_valid = int(sex_s.notna().sum())
            female_n = int((sex_s == 2.0).sum()) if sex_valid else 0

            age_med, age_iqr, age_n = _median_iqr(sub['Age']) if 'Age' in sub.columns else (np.nan, np.nan, 0)
            edu_med, edu_iqr, edu_n = (
                _median_iqr(sub['Education_Years']) if 'Education_Years' in sub.columns else (np.nan, np.nan, 0)
            )
            fdp_med, fdp_iqr, fdp_n = _median_iqr(sub['Mean_FD_Power'])
            fdj_med, fdj_iqr, _ = _median_iqr(sub['Mean_FD_Jenkinson'])
            hamd_med, hamd_iqr, hamd_n = (
                _median_iqr(sub['HAMD17_Total']) if 'HAMD17_Total' in sub.columns else (np.nan, np.nan, 0)
            )

            ex3_n = int(sub['Uniform_Exclude_3mm3deg'].sum())
            ex_fd_n = int(sub['Uniform_Exclude_FD_Jenk02'].sum())
            low_pass_n = int(sub['Uniform_LowMotion_Pass'].sum())

            tr2_n = int(sub['Is_TR_2s'].sum())
            tr25_n = int((np.isfinite(sub['Effective_TR_sec']) & np.isclose(sub['Effective_TR_sec'], 2.5, atol=0.05)).sum())
            vendor = sub['Scanner_Vendor_Clean']
            siemens_n = int((vendor == 'Siemens').sum())
            ge_n = int((vendor == 'GE').sum())
            philips_n = int((vendor == 'Philips').sum())
            f3_n = int((sub['Field_Strength_Label'] == '3.0T').sum())
            f15_n = int((sub['Field_Strength_Label'] == '1.5T').sum())

            row = {
                '队列': cohort,
                '划分': split,
                '被试数': int(n),
                'V1例数': v1_n,
                'V2例数': v2_n,
                'V2占比': float(v2_n / n),
                '性别有效例数': sex_valid,
                '女性例数_Sex2': female_n,
                '女性占比': float(female_n / sex_valid) if sex_valid else float('nan'),
                '年龄有效例数': age_n,
                '年龄中位数': age_med,
                '年龄IQR': age_iqr,
                '教育有效例数': edu_n,
                '教育中位数': edu_med,
                '教育IQR': edu_iqr,
                '头动有效例数': fdp_n,
                'Mean_FD_Power中位数': fdp_med,
                'Mean_FD_Power_IQR': fdp_iqr,
                'Mean_FD_Jenkinson中位数': fdj_med,
                'Mean_FD_Jenkinson_IQR': fdj_iqr,
                '超3mm或3deg例数': ex3_n,
                'FD_Jenkinson超0.2例数': ex_fd_n,
                '严格低头动通过例数': low_pass_n,
                '严格低头动通过率': float(low_pass_n / n),
                'TR_2s例数': tr2_n,
                'TR_2_5s例数': tr25_n,
                'Siemens例数': siemens_n,
                'GE例数': ge_n,
                'Philips例数': philips_n,
                '场强3T例数': f3_n,
                '场强1_5T例数': f15_n,
                'HAMD17有效例数': hamd_n,
                'HAMD17中位数': hamd_med,
                'HAMD17_IQR': hamd_iqr,
            }
            for col in mwu_cols:
                row[f'Test组间MWU_p_{col}'] = mwu_p[col] if split == 'test' else float('nan')
            rows.append(row)

    return pd.DataFrame(rows)
