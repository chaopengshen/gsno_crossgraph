"""Save selected model weights and readable run metadata without changing training."""
import json
import re
from pathlib import Path
import numpy as np
import torch


def _json_value(value):
    if isinstance(value, (np.generic,)): return value.item()
    if isinstance(value, (np.ndarray, torch.Tensor)): return value.tolist()
    if isinstance(value, Path): return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def save_run(directory, name, model, config, metrics, **metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r'[^a-zA-Z0-9_.-]+', '_', name).strip('_')
    record = {'name': name, 'model_class': type(model).__name__, 'config': config,
              'metrics': metrics, 'torch_seed': torch.initial_seed(), **metadata}
    # Use a JSON-compatible config in the checkpoint as well (NumPy scalars are common).
    record = json.loads(json.dumps(record, default=_json_value))
    torch.save({'model': model.state_dict(), **record}, directory / f'{stem}.pt')
    (directory / f'{stem}.json').write_text(json.dumps(record, indent=2) + '\n')
