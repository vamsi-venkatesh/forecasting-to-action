"""Optional foundation model: Amazon Chronos-Bolt-Small (Apache-2.0), CPU, weights stored inside the worker
environment. Inference runs locally with network access disabled; customer history never leaves the machine.
If the package or the weights are absent, the model is skipped and the reason recorded."""
from __future__ import annotations
import os, sys
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHTS = Path(sys.prefix) / 'share' / 'models' / 'chronos-bolt-small'
CONTEXT = 512
_pipeline = None


def available() -> str | None:
    """None when usable, otherwise why not."""
    if not (WEIGHTS / 'model.safetensors').exists():
        return 'Chronos-Bolt weights are not installed in this worker environment'
    try:
        import chronos  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return 'chronos-forecasting / PyTorch are not installed in this worker environment'
    return None


def _load():
    global _pipeline
    if _pipeline is None:
        os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import torch
        from chronos import BaseChronosPipeline
        torch.manual_seed(0); torch.set_num_threads(1)
        _pipeline = BaseChronosPipeline.from_pretrained(str(WEIGHTS), device_map='cpu', dtype=torch.float32)
    return _pipeline


def forecast(train: pd.DataFrame, h: int, ids: list[str], freq, level: int = 80) -> pd.DataFrame:
    import torch
    pipe = _load(); lo_q, hi_q = (100 - level) / 200, 1 - (100 - level) / 200
    rows = []
    groups = {sid: g.sort_values('ds') for sid, g in train[train.unique_id.isin(ids)].groupby('unique_id')}
    order = [sid for sid in ids if sid in groups]
    if not order:
        return pd.DataFrame(columns=['model', 'unique_id', 'ds', 'yhat', 'lo', 'hi'])
    context = [torch.tensor(groups[sid].y.to_numpy(dtype=np.float32)[-CONTEXT:]) for sid in order]
    with torch.no_grad():
        q, _ = pipe.predict_quantiles(context, prediction_length=h, quantile_levels=[lo_q, 0.5, hi_q])
    q = q.numpy()
    for i, sid in enumerate(order):
        last = groups[sid].ds.iloc[-1]
        dates = pd.date_range(last, periods=h + 1, freq=freq)[1:]
        rows.append(pd.DataFrame({'model': 'chronos', 'unique_id': sid, 'ds': dates, 'yhat': q[i, :, 1], 'lo': q[i, :, 0], 'hi': q[i, :, 2]}))
    return pd.concat(rows, ignore_index=True)
