from __future__ import annotations

from pathlib import Path
import pandas as pd
def load_competition_data(train_path: Path, test_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # сохраняем test и train
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df
#разделяем на x y
def split_X_and_y(train_df: pd.DataFrame, target_column: str):
    X  = train_df.drop(columns = [target_column])
    y = train_df[target_column]
    return X, y
