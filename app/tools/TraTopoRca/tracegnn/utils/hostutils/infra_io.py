from typing import Dict, Any, Optional
import os
import pickle
import numpy as np
import pandas as pd

# Infra CSV loading (merged_all_infra.csv)
INFRA_FILE_NAME = 'merged_all_infra.csv'
INFRA_METRICS = [
    # AIOps 旧列名 (保留)
    'node_cpu_usage_rate',
    'node_memory_usage_rate',
    'node_filesystem_usage_rate',
    'node_disk_read_time_seconds_total',
    'node_disk_write_time_seconds_total',
    
    # === 新增：天池真实列名 ===
    "aggregate_node_cpu_usage",
    "aggregate_node_memory_usage",
    "aggregate_node_disk_io_usage",
    "aggregate_node_net_receive_packages_errors_per_minute",
    "aggregate_node_tcp_alloc_total_num",
    "aggregate_node_tcp_inuse_total_num"
]


def _find_infra_path(processed_dir: str) -> Optional[str]:
    """Locate merged_all_infra.csv near the processed dir.
    Priority:
      1) <processed_dir>/merged_all_infra.csv
      2) <processed_dir>/infra/merged_all_infra.csv
      3) <dataset_root>/infra/merged_all_infra.csv (one-level up if processed)
    """
# 1. 优先检查当前传入目录及其 infra 子目录
    candidates = [
        os.path.join(processed_dir, INFRA_FILE_NAME),
        os.path.join(processed_dir, 'infra', INFRA_FILE_NAME),
    ]
    
    # 2. 向上递归查找父目录
    curr = processed_dir
    for _ in range(5):
        curr = os.path.dirname(curr)
        if not curr or curr == os.path.sep:
            break
        candidates.append(os.path.join(curr, INFRA_FILE_NAME))
        candidates.append(os.path.join(curr, 'infra', INFRA_FILE_NAME))

    # 3. 额外保险
    candidates.append(os.path.join(os.getcwd(), 'dataset', INFRA_FILE_NAME))
    candidates.append(os.path.join(os.getcwd(), INFRA_FILE_NAME))

    for path in candidates:
        if os.path.isfile(path):
            return path
            
    return None


def load_host_infra_index(processed_dir: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """Load prebuilt host_infra_index.pkl or infra CSV and build an index:
    host_name -> { 'timeMs': ndarray[int64], 'metrics': {metric: ndarray[float64]} }.
    Returns None if file not found or failed to parse.
    """
    # 0) Prefer prebuilt PKL index if present (much faster than CSV)
    try:
        pkl_name = 'host_infra_index.pkl'
        pkl_candidates = [
            os.path.join(processed_dir, pkl_name),
            os.path.join(processed_dir, 'infra', pkl_name),
        ]
        curr = processed_dir
        for _ in range(5):
            curr = os.path.dirname(curr)
            if not curr or curr == os.path.sep:
                break
            pkl_candidates.append(os.path.join(curr, pkl_name))
            pkl_candidates.append(os.path.join(curr, 'infra', pkl_name))
        pkl_candidates.append(os.path.join(os.getcwd(), 'dataset', pkl_name))
        pkl_candidates.append(os.path.join(os.getcwd(), pkl_name))

        for pkl_path in pkl_candidates:
            if not os.path.isfile(pkl_path):
                continue
            with open(pkl_path, 'rb') as f:
                obj = pickle.load(f)
            if isinstance(obj, dict) and obj:
                any_val = next(iter(obj.values()))
                if isinstance(any_val, dict) and ('timeMs' in any_val) and ('metrics' in any_val):
                    return obj
    except Exception:
        pass

    path = _find_infra_path(processed_dir)
    if not path or not os.path.isfile(path):
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None

    # Column compatibility (AIOps25 / 天池 / 自定义数据)
    if 'timeMs' not in df.columns:
        if 'timestamp' in df.columns:
            try:
                ts = df['timestamp'].astype(np.int64)
                med = int(np.nanmedian(ts.to_numpy()))
                if med > 10**14:
                    df['timeMs'] = ts // 1_000_000
                elif med > 10**11:
                    df['timeMs'] = ts
                else:
                    df['timeMs'] = ts * 1000
            except Exception:
                return None
        elif 'time' in df.columns:
            try:
                df['timeMs'] = pd.to_datetime(df['time']).astype('int64') // 10**6
            except Exception:
                return None
        else:
            return None

    if 'kubernetes_node' not in df.columns:
        if 'instance_id' in df.columns:
            df['kubernetes_node'] = df['instance_id']
        elif 'node' in df.columns:
            df['kubernetes_node'] = df['node']
        else:
            return None

    # Add missing metrics with NaN if absent
    for m in INFRA_METRICS:
        if m not in df.columns:
            df[m] = np.nan
    df = df[['timeMs', 'kubernetes_node'] + INFRA_METRICS].copy()
    df = df.dropna(subset=['timeMs', 'kubernetes_node'])
    try:
        df['timeMs'] = df['timeMs'].astype(np.int64)
    except Exception:
        return None

    host_idx: Dict[str, Dict[str, Any]] = {}
    for host, g in df.groupby('kubernetes_node'):
        lg = g.sort_values('timeMs')
        host_idx[str(host)] = {
            'timeMs': lg['timeMs'].to_numpy(dtype=np.int64),
            'metrics': {m: lg[m].to_numpy(dtype=np.float64) for m in INFRA_METRICS}
        }
    return host_idx


__all__ = [
    'INFRA_FILE_NAME',
    'INFRA_METRICS',
    '_find_infra_path',
    'load_host_infra_index',
]

