import math
import os
import sys
import traceback
from functools import wraps
from typing import *

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, recall_score, precision_score

from .fscore_utils import *

__all__ = ['analyze_anomaly_nll', 'analyze_anomaly_scores']

def mad_threshold(data, k=3):
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    constant = 1.4826
    lower = median - k * constant * mad
    upper = median + k * constant * mad
    return lower, upper, median, mad


def analyze_anomaly_scores(
    score_list: np.ndarray,     # 改成通用异常分数
    label_list: np.ndarray,     # 0=normal, 1=结构异常, 2=时延异常
    up_sample_normal: int = 1,
    threshold: float = None,    # 如果 None，则用 μ+3σ
    method: str = None,
    dataset: str = None,
    save_dict: bool = False,
    save_filename: str = 'baseline.csv'
) -> dict:
    """
    分析异常检测结果（基于loss），支持 μ+3σ 自动阈值。
    """
    def log_error(method, default_value=None):
        @wraps(method)
        def wrapper(*args, **kwargs):
            try:
                return method(*args, **kwargs)
            except Exception:
                print(''.join(traceback.format_exception(*sys.exc_info())), file=sys.stderr)
                return default_value
        return wrapper

    # ====== 过采样正常类（可选） ======
    if up_sample_normal and up_sample_normal > 1:
        normal_scores = score_list[label_list == 0]
        normal_labels = label_list[label_list == 0]
        score_list = np.concatenate(
            [normal_scores] * (up_sample_normal - 1) + [score_list],
            axis=0
        )
        label_list = np.concatenate(
            [normal_labels] * (up_sample_normal - 1) + [label_list],
            axis=0
        )

    result_dict = {}
    is_anomaly_list = label_list != 0

    # ====== 各类均值 ======
    result_dict['score_normal'] = float(np.mean(score_list[label_list == 0]))
    # result_dict['score_structure'] = float(np.mean(score_list[label_list == 1]))
    # result_dict['score_latency'] = float(np.mean(score_list[label_list == 2]))

    # ====== AUC ======
    result_dict['auc'] = float(auc_score(score_list, is_anomaly_list))

    # ====== 最优F1（遍历阈值找最优） ======
    F_best = log_error(best_fscore, default_value=(math.nan, math.nan))

    def best_fscore_for_label(label):
        not_label = 2 if label == 1 else 1
        mask = label_list != not_label
        return F_best(score_list[mask], label_list[mask] != 0)

    best_fscore_total, best_threshold, best_pr_total, best_rc_total = F_best(score_list, is_anomaly_list)
    best_fscore_structure, _, best_pr_structure, best_rc_structure = best_fscore_for_label(1)
    best_fscore_latency, _, best_pr_latency, best_rc_latency = best_fscore_for_label(2)
    result_dict.update({
        'best_threshold': float(best_threshold),
        'best_fscore': float(best_fscore_total),
        # 'best_fscore_structure': float(best_fscore_structure),
        # 'best_fscore_latency': float(best_fscore_latency),
        'best_pr': float(best_pr_total),
        'best_rc': float(best_rc_total),
        # 'best_pr_structure': float(best_pr_structure),
        # 'best_rc_structure': float(best_rc_structure),
        # 'best_pr_latency': float(best_pr_latency),
        # 'best_rc_latency': float(best_rc_latency)
    })

    # ====== 使用MAD方法计算阈值（作为无监督参考阈值） ======
    _, mad_thr, median, mad = mad_threshold(score_list)
    result_dict['mad_threshold'] = float(mad_thr)
    result_dict['threshold'] = float(mad_thr)  # backward-compatible alias
    result_dict['median'] = float(median)
    result_dict['mad'] = float(mad)

    # 如果外部显式传 threshold（例如冻结验证集阈值），优先保留在 user_* 口径
    user_thr = None
    if threshold is not None:
        try:
            user_thr = float(threshold)
        except Exception:
            user_thr = None

    # ====== F1 at 各种阈值 ======
    F = log_error(f1_score, default_value=math.nan)
    P = log_error(precision_score, default_value=math.nan)
    R = log_error(recall_score, default_value=math.nan)

    def fscore_for_label(label, thr):
        not_label = 2 if label == 1 else 1
        mask = label_list != not_label
        return F(label_list[mask] != 0, score_list[mask] > thr)

    def pack_at(thr_val: float, prefix: str) -> dict:
        return {
            f'{prefix}_threshold': float(thr_val),
            f'{prefix}_fscore': float(F(is_anomaly_list, score_list > thr_val)),
            f'{prefix}_precision': float(P(is_anomaly_list, score_list > thr_val)),
            f'{prefix}_recall': float(R(is_anomaly_list, score_list > thr_val)),
        }

    # 1) best 阈值口径
    try:
        best_thr = float(best_threshold)
    except Exception:
        best_thr = 0.0
    result_dict.update(pack_at(best_thr, 'best'))
    result_dict.update({
        'fscore': float(result_dict.get('best_fscore', 0.0)),
        'precision': float(result_dict.get('best_pr', result_dict.get('best_precision', 0.0))),
        'recall': float(result_dict.get('best_rc', result_dict.get('best_recall', 0.0))),
    })

    # 2) MAD 阈值口径（无监督参考）
    result_dict.update(pack_at(float(mad_thr), 'mad'))

    # 3) 用户显式冻结阈值口径（如有）
    if user_thr is not None:
        result_dict.update(pack_at(float(user_thr), 'user'))
        result_dict['threshold'] = float(user_thr)
        result_dict['fscore'] = float(result_dict['user_fscore'])
        result_dict['precision'] = float(result_dict['user_precision'])
        result_dict['recall'] = float(result_dict['user_recall'])

    # ====== 保存结果（可选） ======
    if save_dict and method and dataset:
        dataset = dataset.rstrip('/')
        result_to_save = result_dict.copy()
        result_to_save['dataset'] = dataset
        result_to_save['method'] = method
        os.makedirs('paper-data', exist_ok=True)
        file_path = f'paper-data/{save_filename}'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            if not df[(df['dataset'] == dataset) & (df['method'] == method)].empty:
                df.iloc[df[(df['dataset'] == dataset) & (df['method'] == method)].index[0]] = result_to_save
            else:
                df = pd.concat([df, pd.DataFrame([result_to_save])], ignore_index=True)
        else:
            df = pd.DataFrame([result_to_save])
        df.to_csv(file_path, index=False)

    return result_dict


def analyze_anomaly_nll(nll_list: np.ndarray,
                        label_list: np.ndarray,
                        sample_label_list: List[str] = None,
                        up_sample_normal: int = 1,
                        threshold: Optional[float] = None,
                        method: Optional[str] = None,
                        dataset: Optional[str] = None,
                        save_dict: bool = False,
                        save_filename: str = 'baseline.csv'
                        ) -> Dict[str, float]:
    def log_error(method, default_value=None):
        @wraps(method)
        def wrapper(*args, **kwargs):
            try:
                return method(*args, **kwargs)
            except Exception:
                print(''.join(traceback.format_exception(*sys.exc_info())), file=sys.stderr)
                return default_value
        return wrapper

    def call_plot(fn_, *args, output_file, **kwargs):
        if output_file == ':show:':
            fig = fn_(*args, **kwargs)
            plt.show()
            plt.close()
        else:
            fn_(*args, output_file=output_file, **kwargs)

    # up sample normal nll & label if required
    if up_sample_normal and up_sample_normal > 1:
        normal_nll = nll_list[label_list == 0]
        normal_label = label_list[label_list == 0]
        nll_list = np.concatenate(
            [normal_nll] * (up_sample_normal - 1) + [nll_list],
            axis=0
        )
        label_list = np.concatenate(
            [normal_label] * (up_sample_normal - 1) + [label_list],
            axis=0
        )

    # prepare for analyze
    result_dict = {}
    is_anomaly_list = label_list != 0

    # separated nlls for different labels
    result_dict['nll_normal'] = float(np.mean(nll_list[label_list == 0]))
    result_dict['nll_drop'] = float(np.mean(nll_list[label_list == 1]))
    result_dict['nll_latency'] = float(np.mean(nll_list[label_list == 2]))

    # auc score
    result_dict['auc'] = float(auc_score(nll_list, is_anomaly_list))

    # best f-score
    F = log_error(best_fscore, default_value=(math.nan, math.nan))

    def best_fscore_for_label(label):
        not_label = 2 if label == 1 else 1
        mask = label_list != not_label
        return F(nll_list[mask], label_list[mask] != 0)

    best_fscore_total, best_threshold, best_pr_total, best_rc_total = F(nll_list, is_anomaly_list)
    best_fscore_drop, _, best_pr_drop, best_rc_drop = best_fscore_for_label(1)
    best_fscore_latency, _, best_pr_latency, best_rc_latency = best_fscore_for_label(2)
    result_dict.update({
        'best_fscore': float(best_fscore_total),
        'best_fscore_drop': float(best_fscore_drop),
        'best_fscore_latency': float(best_fscore_latency),
        'best_pr': float(best_pr_total),
        'best_rc': float(best_rc_total),
        'best_pr_drop': float(best_pr_drop),
        'best_rc_drop': float(best_rc_drop),
        'best_pr_latency': float(best_pr_latency),
        'best_rc_latency': float(best_rc_latency)
    })

    # f-score
    F = log_error(f1_score, default_value=math.nan)

    def fscore_for_label(label):
        not_label = 2 if label == 1 else 1
        mask = label_list != not_label
        return F(label_list[mask] != 0, nll_list[mask] > threshold)

    if threshold is not None:
        result_dict.update({
            'fscore': float(F(is_anomaly_list, nll_list > threshold)),
            'fscore_drop': float(fscore_for_label(1)),
            'fscore_latency': float(fscore_for_label(2)),
        })

    # save result
    if save_dict and method and dataset:
        dataset = dataset.rstrip('/')

        result_to_save = result_dict.copy()
        result_to_save['dataset'] = dataset
        result_to_save['method'] = method

        if os.path.exists(f'paper-data/{save_filename}'):
            df = pd.read_csv(f'paper-data/{save_filename}')
            
            if not df[(df['dataset']==dataset)&(df['method']==method)].empty:
                df.iloc[df[(df['dataset']==dataset)&(df['method']==method)].index[0]] = result_to_save
            else:
                df = df.append(result_to_save, ignore_index=True)
        else:
            df = pd.DataFrame()
            df = df.append(result_to_save, ignore_index=True)

        os.makedirs('paper-data', exist_ok=True)
        df.to_csv(f'paper-data/{save_filename}', index=False)


    if sample_label_list is not None:
        # f1-score for each sample label
        label_dict = []
        label_idx = []

        for l in sample_label_list:
            if l not in label_dict:
                label_dict.append(l)
            label_idx.append(label_dict.index(l))
        
        label_idx = np.array(label_idx)

    return result_dict
