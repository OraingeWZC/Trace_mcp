"""Opt-in Tianchi three-metric transport. Legacy datasets/checkpoints stay intact.

Input index is supplied by the caller; this module performs no file I/O.
Windows end at the minute boundary at/before the root span, with no future values.
"""
from datetime import datetime, timezone
from numbers import Real
import numpy as np
import torch
from .mymodel import MyTraceAnomalyModel

METRICS = ('node_cpu_usage_rate', 'node_memory_usage_rate', 'node_disk_usage_rate')
WINDOW = 15
MAX_AGE_MS = 120000


def timestamp_ms(value):
    if isinstance(value, datetime):
        # Native trace parser uses naive UTC datetimes, not machine local time.
        value = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return int(value.timestamp() * 1000)
    if isinstance(value, Real) and np.isfinite(value):
        value = float(value)
        if 1e9 <= value < 1e11:
            return int(value * 1000)
        if 1e12 <= value < 1e14:
            return int(value)
    raise ValueError('Expected UTC datetime or modern epoch seconds/milliseconds')


def build_sequence(record, end_ms):
    x = np.zeros((WINDOW, len(METRICS)), dtype=np.float32)
    valid = np.zeros_like(x, dtype=bool)
    if record is None:
        return torch.from_numpy(x), torch.from_numpy(valid)
    times = np.asarray(record['timeMs'], dtype=np.int64)
    if times.size == 0:
        return torch.from_numpy(x), torch.from_numpy(valid)
    if np.any(np.diff(times) <= 0):
        raise ValueError('Infra timestamps must be strictly increasing after deduplication')
    targets = (end_ms // 60000) * 60000 - np.arange(WINDOW - 1, -1, -1) * 60000
    pos = np.searchsorted(times, targets, side='right') - 1
    safe = np.maximum(pos, 0)
    fresh = (pos >= 0) & ((targets - times[safe]) <= MAX_AGE_MS)
    for col, metric in enumerate(METRICS):
        source = record['metrics'].get(metric)
        if source is None:
            continue
        source = np.asarray([np.nan if v is None else v for v in source], dtype=np.float64)
        if len(source) != len(times):
            raise ValueError('Metric and timestamp lengths differ')
        values = source[safe]
        ok = fresh & np.isfinite(values)
        valid[:, col] = ok
        if ok.any():
            observed = values[ok]
            scale = np.percentile(observed, 75) - np.percentile(observed, 25)
            if scale <= 1e-6:
                scale = max(float(np.std(observed)), 1e-6)
            x[ok, col] = np.clip((observed - np.median(observed)) / scale, -6, 6)
    return torch.from_numpy(x), torch.from_numpy(valid)


class SequenceDataset:
    """Wrap native train/val/test without replacing their graph/label construction."""
    def __init__(self, native, infra_index):
        self.native, self.infra_index = native, infra_index
        self.db = native.test_db if hasattr(native, 'test_db') else native.train_db

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        item = self.native[index]
        graph = item[0] if isinstance(item, tuple) else item
        raw = self.db.get(index)
        end = timestamp_ms(raw.root.spans[0].start_time)
        x = torch.zeros((graph.num_nodes(), WINDOW, len(METRICS)))
        mask = torch.zeros_like(x, dtype=torch.bool)
        hids = graph.ndata['host_id'].long()
        for hid in torch.unique(hids).tolist():
            if hid <= 0:
                continue
            name = str(self.native.id_manager.host_id.rev(int(hid)))
            seq, valid = build_sequence(self.infra_index.get(name), end)
            selected = hids == hid
            x[selected], mask[selected] = seq, valid
        graph.ndata['host_sequence_v2'] = x
        graph.ndata['host_sequence_mask_v2'] = mask
        return (graph, *item[1:]) if isinstance(item, tuple) else graph


def collect_instances(graph):
    x = graph.ndata['host_sequence_v2']
    mask = graph.ndata['host_sequence_mask_v2']
    if tuple(x.shape[1:]) != (WINDOW, 3) or mask.shape != x.shape:
        raise ValueError('v2 requires [nodes,15,3] sequence and channel mask')
    if mask.dtype != torch.bool or not bool(torch.isfinite(x).all()):
        raise ValueError('Invalid mask dtype or nonfinite sequence')
    xs, masks, keys = [], [], []
    offset = 0
    counts = graph.batch_num_nodes().tolist()
    for gi, size in enumerate(counts):
        ids = graph.ndata['host_id'][offset:offset + size]
        for hid in torch.unique(ids).tolist():
            if hid <= 0:
                continue
            selected = torch.nonzero(ids == hid, as_tuple=False).flatten() + offset
            first = int(selected[0])
            if not torch.equal(x[selected], x[first].expand(len(selected), -1, -1)) or not torch.equal(mask[selected], mask[first].expand(len(selected), -1, -1)):
                raise ValueError('Inconsistent sequences for one host within a Trace')
            # Existing Omni head accepts a time mask: require all three metrics.
            time_mask = mask[first].all(dim=-1)
            if bool(time_mask.any()):
                xs.append(x[first] * time_mask[:, None])
                masks.append(time_mask)
                keys.append(int(hid) if len(counts) == 1 else (gi, int(hid)))
        offset += size
    return xs, masks, keys


class SequenceTraceAnomalyModel(MyTraceAnomalyModel):
    def __init__(self, config):
        if list(config.HostChannel.seq_metrics) != ['cpu', 'mem', 'disk'] or config.HostChannel.seq_window != WINDOW:
            raise ValueError('v2 configuration must explicitly specify cpu/mem/disk and window 15')
        super().__init__(config)
        if not self.enable_host_channel or self.host_backend != 'omni' or self.host_omni.enc.input_size != 3:
            raise ValueError('v2 requires the enabled three-channel Omni head')

    def host_sequence_handler(self, graph):
        xs, masks, keys = collect_instances(graph)
        if not xs:
            return torch.zeros((), device=graph.device), {}
        loss, scores = self.host_omni(torch.stack(xs), beta_kl=self.beta_host_kl,
                                      mask=torch.stack(masks).float())
        return loss, {key: float(score.detach()) for key, score in zip(keys, scores)}
