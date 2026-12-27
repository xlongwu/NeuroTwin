# coding=utf-8
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.metadata_registry import (
    align_subject_metadata,
    clean_numeric_series,
    load_subject_metadata,
    summarize_aal116_metadata,
)


def _sample_csv(tmp_path: Path) -> Path:
    rows = [
        {
            'Subject_ID': 'S1-1-0001', 'Version': 'V1', 'Site_ID': 'S1', 'Group': 'MDD',
            'Sex': '2', 'Age': '30', 'Education_Years': '16', 'FirstEpisode': '-9999',
            'OnMedication': '-1', 'IllnessDuration_Months': '[]', 'AgeOfOnset': '28',
            'CurrentEpisodeDuration_Months': '-', 'HAMD17_Total': '24', 'HAMA_Total': '18',
            'Local_TR_sec': '', 'Paper_TR_ms': '2000', 'Field_Strength_T': '3.0',
            'Max_Trans_mm': '0.5', 'Max_Rot_deg': '0.4', 'Mean_FD_Power': '0.12',
            'Mean_FD_Jenkinson': '0.07', 'Mean_FD_VanDijk': '0.03',
            'Exclude_MaxHeadMotion_3mm3deg': '0',
            'In_Neurotwin_AAL116': '1', 'Split_Pretrain': '', 'Split_Finetune': 'test',
            'Scanner_Vendor': 'Siemens', 'Eyes_Condition': '',
        },
        {
            'Subject_ID': 'IS001-2-0001', 'Version': 'V2', 'Site_ID': 'IS001', 'Group': 'HC',
            'Sex': '1', 'Age': '26', 'Education_Years': '-', 'FirstEpisode': '',
            'OnMedication': '', 'IllnessDuration_Months': '？', 'AgeOfOnset': '？',
            'CurrentEpisodeDuration_Months': '？', 'HAMD17_Total': '', 'HAMA_Total': '',
            'Local_TR_sec': '2.5', 'Paper_TR_ms': '2000', 'Field_Strength_T': '1.5',
            # 原表 V2 标记为 1（0.5mm 阈值），但连续头动 <3mm/3deg 且 FD_Jenk <= 0.2
            'Max_Trans_mm': '0.7', 'Max_Rot_deg': '0.7', 'Mean_FD_Power': '0.11',
            'Mean_FD_Jenkinson': '0.08', 'Mean_FD_VanDijk': '0.03',
            'Exclude_MaxHeadMotion_3mm3deg': '1',
            'In_Neurotwin_AAL116': '1', 'Split_Pretrain': 'test', 'Split_Finetune': '',
            'Scanner_Vendor': 'GE', 'Eyes_Condition': 'closed',
        },
        {
            'Subject_ID': 'IS002-1-0002', 'Version': 'V2', 'Site_ID': 'IS002', 'Group': 'MDD',
            'Sex': '2', 'Age': '35', 'Education_Years': '12', 'FirstEpisode': '1',
            'OnMedication': '0', 'IllnessDuration_Months': '6', 'AgeOfOnset': '34',
            'CurrentEpisodeDuration_Months': '3', 'HAMD17_Total': '22', 'HAMA_Total': '15',
            'Local_TR_sec': '2.0', 'Paper_TR_ms': '2000', 'Field_Strength_T': '3.0',
            'Max_Trans_mm': '3.4', 'Max_Rot_deg': '0.6', 'Mean_FD_Power': '0.35',
            'Mean_FD_Jenkinson': '0.25', 'Mean_FD_VanDijk': '0.12',
            'Exclude_MaxHeadMotion_3mm3deg': '1',
            'In_Neurotwin_AAL116': '1', 'Split_Pretrain': '', 'Split_Finetune': 'train',
            'Scanner_Vendor': '', 'Eyes_Condition': 'open',
        },
        {
            'Subject_ID': 'IS003-2-0003', 'Version': 'V2', 'Site_ID': 'IS003', 'Group': 'HC',
            'Sex': '2', 'Age': '29', 'Education_Years': '16', 'FirstEpisode': '',
            'OnMedication': '', 'IllnessDuration_Months': '', 'AgeOfOnset': '',
            'CurrentEpisodeDuration_Months': '', 'HAMD17_Total': '', 'HAMA_Total': '',
            'Local_TR_sec': '2.0', 'Paper_TR_ms': '2000', 'Field_Strength_T': '3.0',
            'Max_Trans_mm': '0.3', 'Max_Rot_deg': '0.2', 'Mean_FD_Power': '0.09',
            'Mean_FD_Jenkinson': '0.05', 'Mean_FD_VanDijk': '0.02',
            'Exclude_MaxHeadMotion_3mm3deg': '0',
            'In_Neurotwin_AAL116': '1', 'Split_Pretrain': 'train', 'Split_Finetune': '',
            'Scanner_Vendor': 'Philips', 'Eyes_Condition': 'closed',
        },
    ]
    path = tmp_path / 'meta.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_clean_numeric_series_and_load_metadata(tmp_path):
    s = clean_numeric_series(pd.Series(['12', '-9999', '-1', '-', '[]', '？', '0.5']), reject_negative=True)
    assert s.iloc[0] == 12.0
    assert s.iloc[1:6].isna().all()
    assert s.iloc[6] == 0.5

    df = load_subject_metadata(csv_path=_sample_csv(tmp_path))
    assert np.isnan(df.loc[0, 'FirstEpisode'])
    assert np.isnan(df.loc[0, 'OnMedication'])
    assert np.isnan(df.loc[0, 'IllnessDuration_Months'])
    assert np.isnan(df.loc[1, 'Education_Years'])

    # Effective_TR_sec: 缺失 Local_TR_sec 时回退 Paper_TR_ms / 1000，否则优先 Local_TR_sec
    assert df.loc[0, 'Effective_TR_sec'] == pytest.approx(2.0)
    assert bool(df.loc[0, 'Is_TR_2s']) is True
    assert df.loc[1, 'Effective_TR_sec'] == pytest.approx(2.5)
    assert bool(df.loc[1, 'Is_TR_2s']) is False

    # 统一头动排除不得受 V2 原表 Exclude_MaxHeadMotion_3mm3deg=1 (0.5mm) 误导
    assert bool(df.loc[1, 'Uniform_Exclude_3mm3deg']) is False
    assert bool(df.loc[1, 'Uniform_LowMotion_Pass']) is True
    assert bool(df.loc[2, 'Uniform_Exclude_3mm3deg']) is True
    assert bool(df.loc[2, 'Uniform_Exclude_FD_Jenk02']) is True
    assert bool(df.loc[2, 'Uniform_LowMotion_Pass']) is False

    assert df.loc[0, 'Pipeline_Short'] == 'V1_DPARSF_4mm'
    assert df.loc[1, 'Pipeline_Short'] == 'V2_DPABISurf_AROMA_6mm'
    assert df.loc[2, 'Scanner_Vendor_Clean'] == 'Unknown'
    assert df.loc[0, 'Eyes_Clean'] == 'Unspecified'
    assert df.loc[1, 'Eyes_Clean'] == 'closed'


def test_duplicate_id_and_alignment(tmp_path):
    csv_path = _sample_csv(tmp_path)
    df = load_subject_metadata(csv_path=csv_path)
    order = ['IS003-2-0003', 'S1-1-0001', 'IS001-2-0001']
    aligned = align_subject_metadata(order, df, strict=True)
    assert aligned['Subject_ID'].tolist() == order
    assert aligned['Site_ID'].tolist() == ['IS003', 'S1', 'IS001']

    with pytest.raises(KeyError):
        align_subject_metadata(['S1-1-0001', 'MISSING-ID'], df, strict=True)

    raw = pd.read_csv(csv_path)
    pd.concat([raw, raw.iloc[[0]]], ignore_index=True).to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        load_subject_metadata(csv_path=csv_path)


def test_summarize_aal116_metadata_desensitized(tmp_path):
    df = load_subject_metadata(csv_path=_sample_csv(tmp_path))
    summary = summarize_aal116_metadata(df)
    assert not summary.empty
    assert 'Subject_ID' not in summary.columns
    assert set(summary['队列']) == {'HC', 'MDD'}
    assert set(summary['划分']) >= {'train', 'test', '合计'}
    mdd_total = summary[(summary['队列'] == 'MDD') & (summary['划分'] == '合计')].iloc[0]
    assert int(mdd_total['被试数']) == 2
    assert int(mdd_total['超3mm或3deg例数']) == 1
    assert int(mdd_total['严格低头动通过例数']) == 1
