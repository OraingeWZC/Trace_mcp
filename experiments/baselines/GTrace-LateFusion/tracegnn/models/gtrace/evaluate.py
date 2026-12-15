from typing import *

from tracegnn.models.gtrace.models.level_model import LevelModel
from .config import ExpConfig

import mltk
import dgl
from loguru import logger
import dgl.dataloading
import torch
import torch.backends.cudnn
import torch.nn.functional as F
from tqdm import tqdm
import pickle
import numpy as np
import multiprocessing as mp
import os
import csv
from datetime import datetime

from tracegnn.data import *
from tracegnn.utils.analyze_nll import analyze_anomaly_nll
from tracegnn.utils.baseline_fusion import (
    build_host_topology,
    host_topk,
    late_fusion_trace_score,
    load_host_infra_index,
    mixed_topk,
    score_hosts_for_trace,
    service_topk,
)
from .utils import dgl_graph_key
from .models.level_model import calculate_nll



def evaluate(config: ExpConfig,
          dataloader: dgl.dataloading.GraphDataLoader, 
          model: LevelModel):
    device = config.device
    n_z = config.Model.n_z

    # Train model
    logger.info('Start Evaluation with nll...')
    model.eval()

    nll_list = []
    label_list = []

    latency_nll_list = []
    structure_nll_list = []
    graph_label_list = []

    # sample_label for debugging
    node_sample_label_list = []
    graph_sample_label_list = []

    nll_with_nodes = {}

    late_cfg = getattr(config, 'LateFusion', None)
    late_enabled = bool(getattr(late_cfg, 'enable', False)) if late_cfg is not None else False
    late_score_list = []
    late_label_list = []
    late_rca_records = []
    id_manager = getattr(getattr(dataloader, 'dataset', None), 'id_manager', None)
    infra_index = None
    host_adj = {}
    if late_enabled:
        processed_dir = os.path.join(config.dataset_root_dir, config.dataset, 'processed')
        if id_manager is None:
            id_manager = TraceGraphIDManager(processed_dir)
        infra_index = load_host_infra_index(processed_dir)
        host_adj = build_host_topology(processed_dir, id_manager)
        logger.info(
            'LateFusion baseline enabled: infra_hosts={} topology_hosts={}',
            len(infra_index) if infra_index else 0,
            len(host_adj) if host_adj else 0,
        )

    with torch.no_grad():
        t = tqdm(dataloader) if config.enable_tqdm else dataloader
        test_graphs: dgl.DGLGraph
        label_graphs: dgl.DGLGraph
        graph_labels: torch.Tensor


        for label_graphs, test_graphs, graph_labels in t:
            # Empty cache first
            if 'cuda' in config.device:
                torch.cuda.empty_cache()

            test_graphs = test_graphs.to(device)
            label_graphs = label_graphs.to(device)
            graph_labels = graph_labels.to(device)

            pred = model(test_graphs, n_z=n_z)
            
            # Calculate nll
            nll_structure, nll_latency = calculate_nll(config, pred, test_graphs)
            test_graphs.ndata['nll_latency'] = nll_latency

            # Unbatch graph batches for evaluation
            test_graph_list: List[dgl.DGLGraph] = dgl.unbatch(test_graphs)

            # Iterate to get latency anomaly degree
            for i in range(test_graphs.batch_size):
                graph_key = dgl_graph_key(test_graph_list[i])

                # Set node level evaluation data  
                nll_list.extend(test_graph_list[i].ndata['nll_latency'].tolist())
                label_list.extend(test_graph_list[i].ndata['anomaly'].tolist())
                node_sample_label_list.extend([graph_key] * test_graph_list[i].num_nodes())
                graph_sample_label_list.append(graph_key)

                # Set graph level evaluation data
                if graph_labels[i, 0]:
                    graph_label_list.append(1)
                elif graph_labels[i, 1]:
                    graph_label_list.append(2)
                else:
                    graph_label_list.append(0)
                    nll_with_nodes.setdefault(test_graph_list[i].num_nodes(), [])
                    nll_with_nodes[test_graph_list[i].num_nodes()].append(nll_structure[i].item())

                # The latency nll of the whole graph is the mean of the node degrees
                # graph_latency_nll = test_graph_list[i].ndata['nll_latency'].mean().item()
                graph_latency_nll = test_graph_list[i].ndata['nll_latency'].max().item()

                latency_nll_list.append(graph_latency_nll)
                structure_nll_list.append(nll_structure[i].item())

                if late_enabled:
                    graph_trace_score = float(graph_latency_nll + nll_structure[i].item())
                    metrics = list(getattr(late_cfg, 'metrics', []))
                    weights, host_scores = score_hosts_for_trace(
                        graph=test_graph_list[i],
                        id_manager=id_manager,
                        infra_index=infra_index,
                        host_adj=host_adj,
                        metrics=metrics,
                        window_minutes=int(getattr(late_cfg, 'window_minutes', 3)),
                        topo_alpha=float(getattr(late_cfg, 'topo_alpha', 0.3)),
                        rho_mode=str(getattr(late_cfg, 'rho_mode', 'count')),
                    )
                    fused_score = late_fusion_trace_score(
                        trace_score=graph_trace_score,
                        weights=weights,
                        host_scores=host_scores,
                        trace_weight=float(getattr(late_cfg, 'trace_weight', 0.7)),
                        host_weight=float(getattr(late_cfg, 'host_weight', 0.3)),
                    )
                    graph_label_binary = int(bool(graph_labels[i, 0].item() or graph_labels[i, 1].item()))
                    late_score_list.append(float(fused_score))
                    late_label_list.append(graph_label_binary)

                    svc_rank = service_topk(
                        test_graph_list[i],
                        topk=int(getattr(late_cfg, 'service_topk', 5)),
                    )
                    host_rank = host_topk(
                        weights,
                        host_scores,
                        topk=int(getattr(late_cfg, 'host_topk', 5)),
                    )
                    mixed_rank = mixed_topk(
                        svc_rank,
                        host_rank,
                        topk=int(getattr(late_cfg, 'mixed_topk', 5)),
                        host_weight=float(getattr(late_cfg, 'mixed_host_weight', 0.6)),
                    )
                    root_cause_val = getattr(test_graph_list[i], 'root_cause', 0)
                    fault_category_val = getattr(test_graph_list[i], 'fault_category', 0)
                    try:
                        if (not root_cause_val) and ('root_cause' in test_graph_list[i].ndata):
                            root_cause_val = int(test_graph_list[i].ndata['root_cause'][0].item())
                        if (not fault_category_val) and ('fault_category' in test_graph_list[i].ndata):
                            fault_category_val = int(test_graph_list[i].ndata['fault_category'][0].item())
                    except Exception:
                        pass

                    late_rca_records.append({
                        'trace_id': graph_key,
                        'label': graph_label_binary,
                        'score': float(fused_score),
                        'service_topk': svc_rank,
                        'host_topk': host_rank,
                        'mixed_topk': mixed_rank,
                        'root_cause': root_cause_val,
                        'fault_category': fault_category_val,
                    })

        # Set evaluation output
        logger.info('--------------------Node Level-----------------------')
        # Get node level result
        node_result = analyze_anomaly_nll(
            nll_list=np.array(nll_list, dtype=np.float32),
            label_list=np.array(label_list, dtype=np.int64),
            threshold=np.percentile(nll_list, 98),
            sample_label_list=node_sample_label_list
        )
        logger.info(node_result)

        logger.info('-------------------Graph Level Latency-----------------------')
        # Get graph level result
        latency_mask = (np.array(graph_label_list, dtype=np.int64) != 1)
        latency_result = analyze_anomaly_nll(
            nll_list=np.array(latency_nll_list, dtype=np.float32)[latency_mask],
            label_list=np.array(graph_label_list, dtype=np.int64)[latency_mask],
            threshold=np.percentile(latency_nll_list, 98)
        )
        logger.info(latency_result)

        logger.info('-------------------Graph Level Structure-----------------------')
        # Get graph level result
        structure_mask = (np.array(graph_label_list, dtype=np.int64) != 2)
        structure_result = analyze_anomaly_nll(
            nll_list=np.array(structure_nll_list, dtype=np.float32)[structure_mask],
            label_list=np.array(graph_label_list, dtype=np.int64)[structure_mask],
            threshold=np.percentile(structure_nll_list, 98)
        )
        logger.info(structure_result)

        if late_enabled and late_score_list:
            logger.info('-------------------Graph Level LateFusion-----------------------')
            late_scores = np.array(late_score_list, dtype=np.float32)
            late_labels = np.array(late_label_list, dtype=np.int64)
            late_threshold = np.percentile(
                late_scores,
                float(getattr(late_cfg, 'threshold_percentile', 98.0)),
            )
            late_result = analyze_anomaly_nll(
                nll_list=late_scores,
                label_list=late_labels,
                threshold=late_threshold,
            )
            logger.info(late_result)

            abnormal_records = [r for r in late_rca_records if int(r.get('label', 0)) > 0]
            rca_acc = {}
            if abnormal_records:
                gt_records = [r for r in abnormal_records if int(r.get('root_cause') or 0) > 0]
                if gt_records:
                    def _fault_name(fc_id):
                        try:
                            if id_manager is not None and hasattr(id_manager, 'fault_category'):
                                return str(id_manager.fault_category.rev(int(fc_id))).lower()
                        except Exception:
                            pass
                        return ''

                    def _is_host_fault(rec):
                        name = _fault_name(rec.get('fault_category', 0))
                        if name:
                            return name.startswith('node') or ('host' in name)
                        try:
                            gt = int(rec.get('root_cause') or 0)
                            host_ids = [int(hid) for hid, _score in rec.get('host_topk', [])]
                            return gt in set(host_ids)
                        except Exception:
                            return False

                    def _ids_from_candidates(rec, key, limit, expected_kind=None):
                        cands = rec.get(key, []) or []
                        ids = []
                        for cand in cands:
                            try:
                                if key == 'mixed_topk':
                                    kind, ident, _score = cand
                                    is_host = str(kind).lower() == 'host'
                                    is_svc = str(kind).lower() in ('svc', 'service')
                                    if expected_kind == 'host' and not is_host:
                                        continue
                                    if expected_kind == 'service' and not is_svc:
                                        continue
                                    ids.append(int(ident))
                                else:
                                    ident, _score = cand
                                    ids.append(int(ident))
                            except Exception:
                                continue
                            if len(ids) >= limit:
                                break
                        return ids

                    def _top_acc(records, key, limit, expected_kind=None):
                        hit = 0
                        for r in records:
                            gt = int(r.get('root_cause') or 0)
                            ids = _ids_from_candidates(r, key, limit, expected_kind=expected_kind)
                            hit += int(gt in ids)
                        return hit / max(len(records), 1)

                    def _avg_at_k(records, key, limit, expected_kind=None):
                        scores = []
                        for r in records:
                            gt = int(r.get('root_cause') or 0)
                            ids = _ids_from_candidates(r, key, limit, expected_kind=expected_kind)
                            rank = None
                            for idx, ident in enumerate(ids):
                                if ident == gt:
                                    rank = idx + 1
                                    break
                            scores.append(0.0 if rank is None else 1.0 / float(rank))
                        return float(np.mean(scores)) if scores else 0.0

                    svc_records = [r for r in gt_records if not _is_host_fault(r)]
                    host_records = [r for r in gt_records if _is_host_fault(r)]

                    rca_acc = {
                        'valid_total': float(len(gt_records)),
                        'service_fault_count': float(len(svc_records)),
                        'host_fault_count': float(len(host_records)),
                        'svc_top1': _top_acc(svc_records, 'service_topk', 1),
                        'svc_top5': _top_acc(svc_records, 'service_topk', 5),
                        'svc_avg5': _avg_at_k(svc_records, 'service_topk', 5),
                        'host_top1': _top_acc(host_records, 'host_topk', 1),
                        'host_top5': _top_acc(host_records, 'host_topk', 5),
                        'host_avg5': _avg_at_k(host_records, 'host_topk', 5),
                        'mixed_top1': (
                            _top_acc(svc_records, 'mixed_topk', 1, expected_kind='service') * len(svc_records)
                            + _top_acc(host_records, 'mixed_topk', 1, expected_kind='host') * len(host_records)
                        ) / max(len(gt_records), 1),
                        'mixed_top5': (
                            _top_acc(svc_records, 'mixed_topk', 5, expected_kind='service') * len(svc_records)
                            + _top_acc(host_records, 'mixed_topk', 5, expected_kind='host') * len(host_records)
                        ) / max(len(gt_records), 1),
                        'mixed_avg5': (
                            _avg_at_k(svc_records, 'mixed_topk', 5, expected_kind='service') * len(svc_records)
                            + _avg_at_k(host_records, 'mixed_topk', 5, expected_kind='host') * len(host_records)
                        ) / max(len(gt_records), 1),
                        'mixed_svc_top1': _top_acc(svc_records, 'mixed_topk', 1, expected_kind='service'),
                        'mixed_svc_top5': _top_acc(svc_records, 'mixed_topk', 5, expected_kind='service'),
                        'mixed_host_top1': _top_acc(host_records, 'mixed_topk', 1, expected_kind='host'),
                        'mixed_host_top5': _top_acc(host_records, 'mixed_topk', 5, expected_kind='host'),
                    }
                    logger.info(
                        'LateFusion RCA Acc(type-aware): svc_top1={:.4f} svc_top5={:.4f} svc_avg5={:.4f} '
                        'host_top1={:.4f} host_top5={:.4f} host_avg5={:.4f} '
                        'mixed_top1={:.4f} mixed_top5={:.4f} mixed_avg5={:.4f} '
                        '(svc_n={} host_n={})',
                        rca_acc['svc_top1'],
                        rca_acc['svc_top5'],
                        rca_acc['svc_avg5'],
                        rca_acc['host_top1'],
                        rca_acc['host_top5'],
                        rca_acc['host_avg5'],
                        rca_acc['mixed_top1'],
                        rca_acc['mixed_top5'],
                        rca_acc['mixed_avg5'],
                        int(rca_acc['service_fault_count']),
                        int(rca_acc['host_fault_count']),
                    )

                logger.info('-------------------LateFusion RCA Samples-----------------------')
                for rec in abnormal_records[:10]:
                    logger.info(
                        'trace={} score={:.4f} service_topk={} host_topk={} mixed_topk={} gt={} fault_category={}',
                        rec['trace_id'],
                        rec['score'],
                        rec['service_topk'],
                        rec['host_topk'],
                        rec['mixed_topk'],
                        rec.get('root_cause', 0),
                        rec.get('fault_category', 0),
                    )

                if bool(getattr(late_cfg, 'export_csv', False)):
                    def _fmt_pairs(items):
                        return ';'.join([f'{int(k)}:{float(v):.6f}' for k, v in items])

                    def _fmt_mixed(items):
                        return ';'.join([f'{kind}:{int(idx)}:{float(score):.6f}' for kind, idx, score in items])

                    report_dir = getattr(late_cfg, 'report_dir', None) or 'reports_latefusion'
                    if not os.path.isabs(report_dir):
                        report_dir = os.path.join(processed_dir, report_dir)
                    os.makedirs(report_dir, exist_ok=True)
                    csv_path = os.path.join(
                        report_dir,
                        'latefusion_rca_{}.csv'.format(datetime.now().strftime('%Y%m%d_%H%M%S')),
                    )
                    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
                        writer = csv.DictWriter(f, fieldnames=[
                            'trace_id', 'label', 'score', 'root_cause', 'fault_category',
                            'fault_name', 'expected_root_type',
                            'service_top1', 'service_topk',
                            'host_top1', 'host_topk',
                            'mixed_top1_kind', 'mixed_top1_id', 'mixed_topk',
                        ])
                        writer.writeheader()
                        for rec in abnormal_records:
                            svc = rec.get('service_topk', [])
                            host = rec.get('host_topk', [])
                            mixed = rec.get('mixed_topk', [])
                            try:
                                fault_name = _fault_name(rec.get('fault_category', 0))
                                expected_root_type = 'host' if _is_host_fault(rec) else 'service'
                            except Exception:
                                fault_name = ''
                                expected_root_type = ''
                            row = {
                                'trace_id': rec.get('trace_id'),
                                'label': rec.get('label'),
                                'score': rec.get('score'),
                                'root_cause': rec.get('root_cause', 0),
                                'fault_category': rec.get('fault_category', 0),
                                'fault_name': fault_name,
                                'expected_root_type': expected_root_type,
                                'service_top1': int(svc[0][0]) if svc else '',
                                'service_topk': _fmt_pairs(svc),
                                'host_top1': int(host[0][0]) if host else '',
                                'host_topk': _fmt_pairs(host),
                                'mixed_top1_kind': mixed[0][0] if mixed else '',
                                'mixed_top1_id': int(mixed[0][1]) if mixed else '',
                                'mixed_topk': _fmt_mixed(mixed),
                            }
                            writer.writerow(row)
                    logger.info('LateFusion RCA results exported: {}', csv_path)

                    md_path = os.path.join(
                        report_dir,
                        'latefusion_report_{}.md'.format(datetime.now().strftime('%Y%m%d_%H%M%S')),
                    )

                    def _md_topk(items, kind='pair'):
                        if not items:
                            return '(none)'
                        if kind == 'mixed':
                            return ', '.join([f'{k}:{int(i)}@{float(s):.4f}' for k, i, s in items])
                        return ', '.join([f'{int(i)}@{float(s):.4f}' for i, s in items])

                    with open(md_path, 'w', encoding='utf-8') as f:
                        f.write('# GTrace-LateFusion Evaluation Report\n\n')
                        f.write('## Detection\n\n')
                        f.write('| Metric | Value |\n')
                        f.write('|---|---:|\n')
                        for key, value in late_result.items():
                            try:
                                f.write(f'| {key} | {float(value):.6f} |\n')
                            except Exception:
                                f.write(f'| {key} | {value} |\n')
                        f.write('\n## RCA\n\n')
                        f.write('| Metric | Value |\n')
                        f.write('|---|---:|\n')
                        for key in [
                            'valid_total', 'service_fault_count', 'host_fault_count',
                            'svc_top1', 'svc_top5', 'svc_avg5',
                            'host_top1', 'host_top5', 'host_avg5',
                            'mixed_top1', 'mixed_top5', 'mixed_avg5',
                            'mixed_svc_top1', 'mixed_svc_top5',
                            'mixed_host_top1', 'mixed_host_top5',
                        ]:
                            if key in rca_acc:
                                f.write(f'| {key} | {float(rca_acc[key]):.6f} |\n')
                        if not rca_acc:
                            f.write('| labeled_abnormal_records | 0 |\n')

                        def _write_samples(title, records):
                            f.write(f'\n## {title}\n\n')
                            f.write('| Trace | Score | GT | FaultCategory | Expected | Service TopK | Host TopK | Mixed TopK |\n')
                            f.write('|---|---:|---:|---|---|---|---|---|\n')
                            for rec in records[:20]:
                                try:
                                    fault_name = _fault_name(rec.get('fault_category', 0))
                                    expected_root_type = 'host' if _is_host_fault(rec) else 'service'
                                except Exception:
                                    fault_name = str(rec.get('fault_category', 0))
                                    expected_root_type = ''
                                f.write(
                                    '| {} | {:.6f} | {} | {}({}) | {} | {} | {} | {} |\n'.format(
                                        rec.get('trace_id'),
                                        float(rec.get('score', 0.0)),
                                        rec.get('root_cause', 0),
                                        rec.get('fault_category', 0),
                                        fault_name,
                                        expected_root_type,
                                        _md_topk(rec.get('service_topk', [])),
                                        _md_topk(rec.get('host_topk', [])),
                                        _md_topk(rec.get('mixed_topk', []), kind='mixed'),
                                    )
                                )

                        try:
                            service_samples = [r for r in abnormal_records if not _is_host_fault(r)]
                            host_samples = [r for r in abnormal_records if _is_host_fault(r)]
                        except Exception:
                            service_samples = abnormal_records
                            host_samples = []
                        _write_samples('Service-Fault RCA Samples', service_samples)
                        _write_samples('Host-Fault RCA Samples', host_samples)
                        f.write('\n## RCA Samples\n\n')
                        f.write('| Trace | Score | GT | FaultCategory | Expected | Service TopK | Host TopK | Mixed TopK |\n')
                        f.write('|---|---:|---:|---|---|---|---|---|\n')
                        for rec in abnormal_records[:20]:
                            try:
                                fault_name = _fault_name(rec.get('fault_category', 0))
                                expected_root_type = 'host' if _is_host_fault(rec) else 'service'
                            except Exception:
                                fault_name = str(rec.get('fault_category', 0))
                                expected_root_type = ''
                            f.write(
                                '| {} | {:.6f} | {} | {}({}) | {} | {} | {} | {} |\n'.format(
                                    rec.get('trace_id'),
                                    float(rec.get('score', 0.0)),
                                    rec.get('root_cause', 0),
                                    rec.get('fault_category', 0),
                                    fault_name,
                                    expected_root_type,
                                    _md_topk(rec.get('service_topk', [])),
                                    _md_topk(rec.get('host_topk', [])),
                                    _md_topk(rec.get('mixed_topk', []), kind='mixed'),
                                )
                            )
                    logger.info('LateFusion markdown report exported: {}', md_path)

    model.train()
