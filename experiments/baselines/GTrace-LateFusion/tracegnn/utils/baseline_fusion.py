import csv
import math
import os
import pickle
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


INFRA_FILE_NAME = 'merged_all_infra.csv'


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _normalize(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float64)
    lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return np.nan_to_num((arr - lo) / (hi - lo), nan=0.0, posinf=0.0, neginf=0.0)


def _robust_abs_z(window: np.ndarray) -> float:
    arr = np.asarray(window, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    cur = float(arr[-1])
    med = float(np.nanmedian(arr))
    q1, q3 = np.nanpercentile(arr, [25, 75])
    denom = float(q3 - q1)
    if denom < 1e-9:
        denom = float(np.nanstd(arr))
    if denom < 1e-9:
        return 0.0
    return abs((cur - med) / denom)


def find_infra_path(processed_dir: str) -> Optional[str]:
    candidates = [
        os.path.join(processed_dir, 'host_infra_index.pkl'),
        os.path.join(processed_dir, INFRA_FILE_NAME),
        os.path.join(os.path.dirname(processed_dir), INFRA_FILE_NAME),
        os.path.join(os.path.dirname(os.path.dirname(processed_dir)), INFRA_FILE_NAME),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def load_host_infra_index(processed_dir: str) -> Optional[Dict[str, Dict[str, Any]]]:
    path = find_infra_path(processed_dir)
    if not path:
        return None
    if path.endswith('.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f)

    host_cols = ('instance_id', 'kubernetes_node', 'NodeName', 'node', 'host', 'hostname')
    time_cols = ('timeMs', 'timestamp', 'time', 'startTime')
    buckets: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: {'timeMs': [], 'metrics': defaultdict(list)})
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None
        fields = list(reader.fieldnames)
        host_col = next((c for c in host_cols if c in fields), None)
        time_col = next((c for c in time_cols if c in fields), None)
        if host_col is None or time_col is None:
            return None
        metric_cols = [c for c in fields if c not in {host_col, time_col}]
        for row in reader:
            host = str(row.get(host_col, '')).strip()
            if not host or host.lower() in ('nan', 'none', 'null'):
                continue
            t = _safe_float(row.get(time_col, 0.0))
            if t <= 0:
                continue
            t_ms = int(t if t > 1e12 else t * 1000.0)
            buckets[host]['timeMs'].append(t_ms)
            for col in metric_cols:
                buckets[host]['metrics'][col].append(_safe_float(row.get(col, 0.0)))

    index: Dict[str, Dict[str, Any]] = {}
    for host, rec in buckets.items():
        order = np.argsort(np.asarray(rec['timeMs'], dtype=np.int64))
        times = np.asarray(rec['timeMs'], dtype=np.int64)[order]
        metrics = {}
        for col, vals in rec['metrics'].items():
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size == times.size:
                metrics[col] = arr[order]
        index[host] = {'timeMs': times, 'metrics': metrics}
    return index


def minute_key_from_graph(graph) -> int:
    try:
        st = graph.ndata['start_time']
        v = float(st.min().item())
        t_ms = int(v if v > 1e12 else v * 1000.0)
        return (t_ms // 60000) * 60000
    except Exception:
        return 0


def _host_name(id_manager, host_id: int) -> Optional[str]:
    if host_id <= 0 or not hasattr(id_manager, 'host_id'):
        return None
    try:
        name = id_manager.host_id.rev(int(host_id))
        return str(name) if name is not None else None
    except Exception:
        return None


def _metric_values(rec: Dict[str, Any], metric: str) -> Optional[np.ndarray]:
    metrics = rec.get('metrics', {})
    if metric in metrics:
        return np.asarray(metrics[metric], dtype=np.float64)
    aliases = {
        'cpu': 'node_cpu_usage_rate',
        'mem': 'node_memory_usage_rate',
        'memory': 'node_memory_usage_rate',
        'disk': 'node_disk_usage_rate',
        'fs': 'node_filesystem_usage_rate',
        'net': 'node_network_receive_bytes_total',
    }
    alias = aliases.get(metric, metric)
    if alias in metrics:
        return np.asarray(metrics[alias], dtype=np.float64)
    return None


def infra_score_for_host(
    host_name: str,
    infra_index: Optional[Dict[str, Dict[str, Any]]],
    minute_key_ms: int,
    metrics: Sequence[str],
    window_minutes: int,
) -> float:
    if not host_name or not infra_index:
        return 0.0
    rec = infra_index.get(host_name)
    if rec is None:
        short = '.'.join(str(host_name).split('.')[-4:])
        rec = infra_index.get(short)
    if rec is None:
        return 0.0
    times = np.asarray(rec.get('timeMs', []), dtype=np.int64)
    if times.size == 0:
        return 0.0
    pos = int(np.searchsorted(times, int(minute_key_ms), side='right')) - 1
    if pos < 0:
        return 0.0
    start = max(0, pos - max(1, int(window_minutes)) + 1)
    scores = []
    for metric in metrics:
        vals = _metric_values(rec, metric)
        if vals is None or vals.size != times.size:
            continue
        scores.append(_robust_abs_z(vals[start:pos + 1]))
    if not scores:
        return 0.0
    return float(np.mean(sorted(scores, reverse=True)[:3]))


def build_host_topology(processed_dir: str, id_manager) -> Dict[int, List[int]]:
    edges_path = os.path.join(processed_dir, 'host_topology.csv')
    if not os.path.exists(edges_path) or not hasattr(id_manager, 'host_id'):
        return {}
    adj: Dict[int, set] = defaultdict(set)
    with open(edges_path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        src_col = 'src' if 'src' in fields else ('source' if 'source' in fields else None)
        dst_col = 'dst' if 'dst' in fields else ('target' if 'target' in fields else None)
        if src_col is None or dst_col is None:
            return {}
        for row in reader:
            try:
                s = id_manager.host_id.get(str(row.get(src_col, '')).strip())
                d = id_manager.host_id.get(str(row.get(dst_col, '')).strip())
                if s is None or d is None:
                    continue
                adj[int(s)].add(int(d))
                adj[int(d)].add(int(s))
            except Exception:
                continue
    return {k: sorted(v) for k, v in adj.items()}


def _trace_host_weights(graph, rho_mode: str = 'count') -> Dict[int, float]:
    if 'host_id' not in graph.ndata:
        return {}
    host_ids = graph.ndata['host_id'].detach().cpu().numpy().astype(int).tolist()
    if not host_ids:
        return {}
    weights: Dict[int, float] = defaultdict(float)
    if rho_mode == 'duration' and 'latency' in graph.ndata:
        lat = graph.ndata['latency'].detach().cpu().numpy().astype(float).tolist()
        for hid, val in zip(host_ids, lat):
            if hid > 0:
                weights[int(hid)] += max(0.0, float(val))
    else:
        for hid in host_ids:
            if hid > 0:
                weights[int(hid)] += 1.0
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {h: float(v / total) for h, v in weights.items()}


def score_hosts_for_trace(
    graph,
    id_manager,
    infra_index: Optional[Dict[str, Dict[str, Any]]],
    host_adj: Optional[Dict[int, List[int]]],
    metrics: Sequence[str],
    window_minutes: int,
    topo_alpha: float,
    rho_mode: str,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    minute_key = minute_key_from_graph(graph)
    weights = _trace_host_weights(graph, rho_mode=rho_mode)
    raw_scores = {}
    for hid in weights:
        name = _host_name(id_manager, hid)
        raw_scores[hid] = infra_score_for_host(name, infra_index, minute_key, metrics, window_minutes) if name else 0.0
    fused_scores = dict(raw_scores)
    if host_adj:
        for hid, score in list(raw_scores.items()):
            neigh = [raw_scores[n] for n in host_adj.get(hid, []) if n in raw_scores]
            if neigh:
                fused_scores[hid] = float(score + topo_alpha * np.mean(neigh))
    return weights, fused_scores


def service_topk(graph, topk: int = 5) -> List[Tuple[int, float]]:
    if 'service_id' not in graph.ndata or 'nll_latency' not in graph.ndata:
        return []
    service_ids = graph.ndata['service_id'].detach().cpu().numpy().astype(int)
    scores = graph.ndata['nll_latency'].detach().cpu().numpy().astype(float)
    grouped: Dict[int, List[float]] = defaultdict(list)
    for sid, score in zip(service_ids, scores):
        grouped[int(sid)].append(float(score))
    ranked = []
    for sid, vals in grouped.items():
        vals_sorted = sorted(vals, reverse=True)
        ranked.append((sid, float(np.mean(vals_sorted[:3]))))
    return sorted(ranked, key=lambda x: x[1], reverse=True)[:topk]


def host_topk(weights: Dict[int, float], host_scores: Dict[int, float], topk: int = 5) -> List[Tuple[int, float]]:
    ranked = [(hid, float(weights.get(hid, 0.0) * score)) for hid, score in host_scores.items()]
    return sorted(ranked, key=lambda x: x[1], reverse=True)[:topk]


def mixed_topk(
    svc: List[Tuple[int, float]],
    host: List[Tuple[int, float]],
    topk: int = 5,
    host_weight: float = 0.6,
) -> List[Tuple[str, int, float]]:
    svc_norm = _normalize([x[1] for x in svc])
    host_norm = _normalize([x[1] for x in host])
    candidates: List[Tuple[str, int, float]] = []
    for (sid, _), score in zip(svc, svc_norm):
        candidates.append(('service', int(sid), float(score)))
    for (hid, _), score in zip(host, host_norm):
        candidates.append(('host', int(hid), float(host_weight * score)))
    return sorted(candidates, key=lambda x: x[2], reverse=True)[:topk]


def late_fusion_trace_score(trace_score: float, weights: Dict[int, float], host_scores: Dict[int, float], trace_weight: float, host_weight: float) -> float:
    host_part = sum(float(weights.get(hid, 0.0)) * float(score) for hid, score in host_scores.items())
    return float(trace_weight * trace_score + host_weight * host_part)

