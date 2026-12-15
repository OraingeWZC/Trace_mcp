import mltk
import torch
from typing import Dict, List, Optional
from typing import *


# Define ExpConfig for configuration and runtime information
class ExpConfig(mltk.Config):
    # Base Train Info
    device: str = 'cpu'
    dataset: str = 'rca'
    test_dataset: str = 'test'
    seed: int = 1234

    batch_size: int = 128
    test_batch_size: int = 64
    max_epochs: int = 1
    enable_tqdm: bool = True

    # Dataset Info
    dataset_root_dir: str = 'dataset'

    # Model info
    class Latency(mltk.Config):
        embedding_type: str = 'normal'
        latency_feature_length: int = 1
        latency_embedding: int = 10
        latency_max_value: float = 50.0

    class Model(mltk.Config):
        vae: bool = True
        anneal: bool = False
        kl_weight: float = 1e-2
        n_z: int = 5

        latency_model: str = 'tree' # tree / gat
        structure_model: str = 'tree' # tree / gcn
        latency_input: bool = False
        embedding_size: int = 4
        graph_embedding_size: int = 4
        decoder_feature_size: int = 4
        latency_feature_size: int = 4
        latency_gcn_layers: int = 5


    decoder_max_nodes: int = 100

    # Late-fusion baseline: keep the original GTrace model unchanged and fuse
    # host metrics/topology only in evaluation.
    class LateFusion(mltk.Config):
        enable: bool = True
        metrics: List[str] = [
            'node_cpu_usage_rate',
            'node_memory_usage_rate',
            'node_disk_usage_rate',
        ]
        window_minutes: int = 3
        trace_weight: float = 0.7
        host_weight: float = 0.3
        topo_alpha: float = 0.3
        rho_mode: str = 'count'
        threshold_percentile: float = 98.0
        host_topk: int = 5
        service_topk: int = 5
        mixed_topk: int = 5
        mixed_host_weight: float = 0.6
        export_csv: bool = True
        report_dir: Optional[str] = 'reports_latefusion'

    # Dataset Params
    class RuntimeInfo:
        # Operation latency range (op -> (mean, std))
        latency_range: torch.Tensor = None
        latency_p98: torch.Tensor = None

    class DatasetParams:
        # Basic Dataset Info
        operation_cnt: int = None
        service_cnt: int = None
        status_cnt: int = None
