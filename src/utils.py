from pathlib import Path
import joblib
import random
import numpy as np
import os

try:
    import torch
except ImportError:  # pragma: no cover - handled at runtime.
    torch = None

def set_global_seed(seed: int) -> None:
    # ставим сид
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch is None:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_directories(paths: list[Path]) -> None:
    # создаем папки если их нет
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)

# сохраняем модель
def save_model_artifact(model, output_path: Path) -> None:
    """Serialize the fitted best model to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
