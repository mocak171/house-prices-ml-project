from __future__ import annotations

import copy
import random
import config

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor, StackingRegressor

import config
from src.preprocessing import HousePricesPreprocessor

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None
try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

#для торча сид
def _set_torch_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TorchMLPRegressor(RegressorMixin, BaseEstimator):
    # нейронка обёрнутая в sklearn интерфейс.

    def __init__(
        self,
        hidden_dims=(16, 8),
        dropout=0.3,
        batch_size=64,
        learning_rate=1e-3,
        weight_decay=1e-3,
        max_epochs=100,
        patience=10,
        validation_fraction=0.15,
        random_state=42,
        tolerance=1e-4,
        device=None,
        scheduler_mode="min",
        scheduler_factor=0.7,
        scheduler_patience=3,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.tolerance = tolerance
        self.device = device
        self.scheduler_mode = scheduler_mode
        self.scheduler_factor = scheduler_factor
        self.scheduler_patience = scheduler_patience

    def fit(self, X, y):
        """
               Обучение модели:
               - делим train/valid
               - нормализуем target
               - обучаем MLP с early stopping
               """
        if torch is None:
            raise ImportError("PyTorch is required to use the pytorch_mlp model.")

        _set_torch_seed(self.random_state)

        X_array = np.asarray(X, dtype=np.float32)
        y_array = np.asarray(y, dtype=np.float32)

        self.n_features_in_ = X_array.shape[1]

        train_indices = np.arange(len(y_array))
        valid_indices = np.array([], dtype=int)

        if self.validation_fraction > 0 and len(y_array) > 20:
            rng = np.random.default_rng(self.random_state)
            indices = rng.permutation(len(y_array))

            valid_size = int(len(y_array) * self.validation_fraction)
            valid_size = max(valid_size, 1)

            valid_indices = indices[:valid_size]
            train_indices = indices[valid_size:]

        X_train = X_array[train_indices]
        y_train = y_array[train_indices]

        # делауем scale на y
        self.y_mean_ = float(np.mean(y_train))
        self.y_std_ = float(np.std(y_train))
        if self.y_std_ == 0:
            self.y_std_ = 1.0

        y_train_scaled = (y_train - self.y_mean_) / self.y_std_

        train_features = torch.tensor(X_train, dtype=torch.float32)
        train_target = torch.tensor(y_train_scaled, dtype=torch.float32).view(-1, 1)
        train_dataset = TensorDataset(train_features, train_target)

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        if self.device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device)
        #_build_network дальше описана в классе
        self.model_ = self._build_network(self.n_features_in_).to(device)

        criterion = nn.MSELoss()

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=self.scheduler_mode,
            factor=self.scheduler_factor,
            patience=self.scheduler_patience,
        )

        if len(valid_indices) > 0:
            X_valid = X_array[valid_indices]
            y_valid = y_array[valid_indices]
            y_valid_scaled = (y_valid - self.y_mean_) / self.y_std_

            valid_features = torch.tensor(X_valid, dtype=torch.float32).to(device)
            valid_target = torch.tensor(
                y_valid_scaled, dtype=torch.float32
            ).view(-1, 1).to(device)
        else:
            valid_features = None
            valid_target = None
        #
        best_state = copy.deepcopy(self.model_.state_dict())
        best_loss = float("inf")
        epochs_without_improvement = 0

        for _ in range(self.max_epochs):
            self.model_.train()

            for batch_features, batch_target in train_loader:
                batch_features = batch_features.to(device)
                batch_target = batch_target.to(device)

                optimizer.zero_grad()
                predictions = self.model_(batch_features)
                loss = criterion(predictions, batch_target)
                loss.backward()
                optimizer.step()

            self.model_.eval()

            if valid_features is not None and valid_target is not None:
                with torch.no_grad():
                    valid_predictions = self.model_(valid_features)
                    monitored_loss = criterion(valid_predictions, valid_target).item()
            else:
                with torch.no_grad():
                    train_eval_features = train_features.to(device)
                    train_eval_target = train_target.to(device)
                    train_predictions = self.model_(train_eval_features)
                    monitored_loss = criterion(train_predictions, train_eval_target).item()

            scheduler.step(monitored_loss)

            if monitored_loss + self.tolerance < best_loss:
                best_loss = monitored_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict(self, X):
        if torch is None:
            raise ImportError("PyTorch is required to use the pytorch_mlp model.")

        X_array = np.asarray(X, dtype=np.float32)

        if self.device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.device)

        tensor = torch.tensor(X_array, dtype=torch.float32).to(device)

        self.model_.eval()
        with torch.no_grad():
            predictions_scaled = self.model_(tensor).cpu().numpy().reshape(-1)

        predictions = predictions_scaled * self.y_std_ + self.y_mean_
        return predictions

    def _build_network(self, input_dim: int):
        layers = []
        previous_dim = input_dim

        for hidden_dim in self.hidden_dims:
            layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, 1))
        return nn.Sequential(*layers)





class CatHousePricesRegression(RegressorMixin, BaseEstimator):
    """
        Обёртка над CatBoost с кастомным preprocessing.

        Особенности:
        - свой preprocessor (без one-hot)
        - автоматическое определение категориальных фичей
        """
    def __init__(
            self,
            iterations: int = 300,
            learning_rate: float = 0.02,
            depth: int = 4,
            l2_leaf_reg: float = 3.0,
            min_child_samples: int = 4.0,
            random_strength: float = 1.0,
            bagging_temperature: float = 0.0,
            random_state: int = 42,
            verbose: int = 0,
            thread_count: int = -1,

    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.min_child_samples = min_child_samples
        self.random_strength = random_strength
        self.bagging_temperature = bagging_temperature
        self.random_state = random_state
        self.verbose = verbose
        self.thread_count = thread_count
    def fit(self, X, y):
        if CatBoostRegressor is None:
            raise ImportError("catboost is required to use the catboost model.")
        # отдельный preprocessing (без one-hot)
        self.preprocessor_ = HousePricesPreprocessor(use_catboost=True)
        transformed = self.preprocessor_.fit_transform(X, y)
        # # определяем категориальные фичи
        cat_features = transformed.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        self.model_ = CatBoostRegressor(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            bagging_temperature=self.bagging_temperature,
            random_state=self.random_state,
            verbose=self.verbose,
            thread_count=self.thread_count,
            cat_features=cat_features,
        )
        self.model_.fit(transformed, y)
        return self

    def predict(self, X):
        transformed = self.preprocessor_.transform(X)
        return self.model_.predict(transformed)

def make_pipeline(model, use_scaler = False):
    steps = [("preprocessor", HousePricesPreprocessor())]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)
#тут уже строим модель, все параметры написаны в
# config BASE_MODEL_CONFIGS, и передаём значения в
#make pipeline, где у нас и строится пайплайн
def build_base_model(model_name: str) -> BaseEstimator:
    model_config = config.BASE_MODEL_CONFIGS[model_name]
    model_type = model_config["type"]
    params = model_config.get("params", {})
    use_scaler = model_config.get("use_scaler", False)

    if model_type == "LinearRegression":
        model  = LinearRegression(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "Lasso":
        model = Lasso(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "Ridge":
        model = Ridge(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "ElasticNet":
        model = ElasticNet(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "KNeighborsRegressor":
        model = KNeighborsRegressor(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "DecisionTreeRegressor":
        model = DecisionTreeRegressor(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "RandomForestRegressor":
        model = RandomForestRegressor(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "XGBRegressor":
        model = XGBRegressor(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "CatBoostRegressor":
        return CatHousePricesRegression(**params)

    if model_type == "LGBMRegressor":
        model = LGBMRegressor(**params)
        return make_pipeline(model, use_scaler)

    if model_type == "TorchMLPRegressor":
        model = TorchMLPRegressor(**params)
        return make_pipeline(model, use_scaler)

    raise ValueError(f"Unknown model type: {model_type}")
# тут строим ансамбли, так же берём все значения из config  BASE_ENSEMBLE_CONFIGS
def build_ensemble(ensemble_name):
    ensemble_config = config.BASE_ENSEMBLE_CONFIGS[ensemble_name]
    ensemble_type = ensemble_config["type"]
    base_models_name = ensemble_config.get("base_models_name", [])
    weights = ensemble_config.get("weights", None)

    base_models = [
        (model_name, build_base_model(model_name)) for model_name in base_models_name
    ]

    if ensemble_type == "VotingRegressor":
        ensemble = VotingRegressor(
            estimators = base_models,
            weights = weights,
            **ensemble_config.get("params", {}),
        )
        return ensemble
    if ensemble_type == "StackingRegressor":
        final_estimator = Ridge(
            **ensemble_config.get("final_estimator_params", {})
        )

        return StackingRegressor(
            estimators=base_models,
            final_estimator=final_estimator,
            **ensemble_config.get("params", {}),
        )
    raise ValueError(f"Unknown ensemble type: {ensemble_type}")
def build_model(name: str):
    if name in config.BASE_MODEL_CONFIGS:
        return build_base_model(name)
    if name in config.BASE_ENSEMBLE_CONFIGS:
        return build_ensemble(name)
    raise ValueError(f"Unknown model: {name}")


















