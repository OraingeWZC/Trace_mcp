import os
import argparse
import warnings
import sys

import dgl
import torch
from loguru import logger

try:
    import mltk  # used for ExpConfig instantiation
except Exception as e:
    raise RuntimeError(f"mltk is required to run eval_only: {e}")

from tracegnn.models.gtrace.config import ExpConfig
from tracegnn.models.gtrace.dataset import TestDataset
from tracegnn.models.gtrace.models.mymodel import MyTraceAnomalyModel
from tracegnn.models.gtrace.mymodel_eval import evaluate
from tracegnn.data.trace_graph import TraceGraphIDManager
from tracegnn.utils.trace_host_fusion import load_host_topology, load_host_infra_index


def init_seed(config: ExpConfig):
    if getattr(config, 'seed', None) is not None:
        import random
        import numpy as np
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = False
        np.random.seed(config.seed)
        random.seed(config.seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def main():
    warnings.filterwarnings("ignore")

    ap = argparse.ArgumentParser(description='Evaluate existing checkpoint without training')
    ap.add_argument('--model', default=None, help='Path to model checkpoint (state_dict); overrides config.model_path if set')
    ap.add_argument('--report-dir', '--report_dir', dest='report_dir', default=None, help='Override report dir under processed (e.g., reports_1119) or absolute path')
    ap.add_argument('--export-debug', '--export_debug', dest='export_debug', action='store_true', help='Enable extra RCA debug outputs and conflict CSV')
    ap.add_argument('--batch-size', '--batch_size', dest='batch_size', type=int, default=None, help='Override eval batch size')
    ap.add_argument('--device', default=None, help='Override compute device, e.g. cpu or cuda')
    ap.add_argument('--dataset', default=None, help='Override dataset name (default from config)')
    ap.add_argument('--test-dataset', '--test_dataset', dest='test_dataset', default=None, help='Override test split name (default from config)')
    ap.add_argument('--dataset-root', '--dataset_root', dest='dataset_root', default=None, help='Override dataset root directory (default from config)')
    ap.add_argument('--limit', type=int, default=None, help='Limit number of traces (debug mode)')
    ap.add_argument('--mode', type=str, default='all', choices=['all', 'anomaly', 'rca'],
                    help='评估模式: all=故障预警+根因定位(默认), anomaly=仅故障预警, rca=仅根因定位')
    ap.add_argument('--threshold', type=float, default=None, help='Optional frozen validation threshold for anomaly detection')
    args = ap.parse_args()
    sys.argv = [sys.argv[0]]

    # Build config via mltk experiment (to keep nested config behavior)
    with mltk.Experiment(ExpConfig) as exp:
        config: ExpConfig = exp.config

        if args.device:
            config.device = args.device

        # Optional overrides
        if args.dataset:
            config.dataset = args.dataset
        if args.test_dataset:
            config.test_dataset = args.test_dataset
        if args.dataset_root:
            config.dataset_root_dir = args.dataset_root
        if args.batch_size is not None:
            config.test_batch_size = int(args.batch_size)
        if args.limit is not None:
            config.max_eval_traces = args.limit
        # Optional explicit model path override
        if args.model is not None:
            try:
                config.model_path = args.model
            except Exception:
                pass
        if args.report_dir:
            config.report_dir = args.report_dir
        if args.export_debug:
            try:
                config.RCA.export_debug = True
            except Exception:
                pass

        init_seed(config)
        logger.info(f"Device: {config.device}")
        logger.info(f"Dataset: {config.dataset} (test={config.test_dataset})")

        # Build test dataset/loader
        test_dataset = TestDataset(config)
        test_loader = dgl.dataloading.GraphDataLoader(
            test_dataset,
            batch_size=(config.test_batch_size or config.batch_size),
        )

        # ── 打印测试集基本信息 ──
        try:
            n_traces = len(test_dataset)
            t_start = getattr(test_dataset, 'start_time', None)
            t_end   = getattr(test_dataset, 'end_time',   None)
            if t_start and t_end:
                logger.info(f"开始读取测试集 测试集时间范围: {t_start} ~ {t_end}  测试集Trace条数: {n_traces}")
            else:
                logger.info(f"开始读取测试集  测试集Trace条数: {n_traces}")
        except Exception:
            logger.info("开始读取测试集")
        mode_label = {'all': '故障预警 + 根因定位', 'anomaly': '仅故障预警', 'rca': '仅根因定位'}
        logger.info(f"评估模式: {mode_label.get(args.mode, args.mode)}")

        # Build model and load checkpoint
        model = MyTraceAnomalyModel(config).to(config.device)
        # Resolve checkpoint path (relative paths are under dataset_root_dir/dataset)
        try:
            rel_ckpt_path = getattr(config, 'model_path', None) or 'model.pth'
        except Exception:
            rel_ckpt_path = 'model.pth'
        if os.path.isabs(rel_ckpt_path):
            ckpt_path = rel_ckpt_path
        else:
            base_dir = os.path.join(config.dataset_root_dir, config.dataset)
            ckpt_path = os.path.join(base_dir, rel_ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}; refusing to evaluate an untrained model.")
        else:
            state = torch.load(ckpt_path, map_location=config.device)
            model.load_state_dict(state)
            logger.info(f"Loaded checkpoint from {ckpt_path}")

        # 在 "Run evaluation" 之前，手动加载一次数据
        logger.info("Pre-loading auxiliary data (IDManager, Topology, InfraIndex)...")
        processed_dir = os.path.join(config.dataset_root_dir, config.dataset, 'processed')
        
        # ✅ 1. 加载 ID Manager
        id_manager_obj = TraceGraphIDManager(processed_dir)
        
        # ✅ 2. 加载 Topology
        host_adj_obj = load_host_topology(processed_dir, id_manager_obj)
        
        # ✅ 3. 加载 Infra Index (只需加载这一次！)
        infra_index_obj = load_host_infra_index(processed_dir)

        # Run evaluation
        evaluate(config,
                test_loader,
                model,
                id_manager=id_manager_obj,
                host_adj=host_adj_obj,
                infra_index=infra_index_obj,
                mode=args.mode,
                frozen_threshold=args.threshold,
        )


if __name__ == '__main__':
    main()
