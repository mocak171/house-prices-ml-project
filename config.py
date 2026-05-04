from pathlib import Path

#основные параметры для запуска, выбор модели и режима
MODEL_NAME = "VotingRegressor" #выбор модели, из base_model_configs и BASE_ENSEMBLE_CONFIGS
MODE = "submit" #есть 3 режима: cv, grid, submit
#просто пути которые использую
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
MODEL_PATH = MODELS_DIR / f"{MODEL_NAME}_best_model.joblib"
SUBMISSIONS_DIR = OUTPUT_DIR / "submissions"
SUBMISSION_PATH = SUBMISSIONS_DIR / f"{MODEL_NAME}_submission.csv"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


RANDOM_SEED = 42

CV_CONFIG = {
    "n_splits": 5,
    "shuffle": True,
    "random_state": RANDOM_SEED,
}
SCORING = "neg_root_mean_squared_error"

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
RANDOM_SEED = 42

#параметры модели
BASE_MODEL_CONFIGS = {
    "linear_regression": {
        "type": "LinearRegression",
        "params": {
            "fit_intercept": True,
        },
        "use_scaler": True
    },

    "lasso": {
        "type": "Lasso",
        "params": {
            "alpha": 0.001,
            "fit_intercept": True,
            "selection": "cyclic",
            "max_iter": 10000,
        },
        "use_scaler": True
    },

    "ridge": {
        "type": "Ridge",
        "params": {
            "alpha": 0.1,
            "fit_intercept": True,
            "solver": "svd",
        },
            "use_scaler": True
    },

    "knn": {
        "type": "KNeighborsRegressor",
        "params": {
            "n_neighbors": 10,
            "weights": "distance",
        },
        "use_scaler": True
    },

    "decision_tree": {
        "type": "DecisionTreeRegressor",
        "params": {
            "criterion": "absolute_error",
            "max_depth": 9,
            "min_samples_split": 6,
            "min_samples_leaf": 6,
            "max_features": "sqrt",
        },
    },

    "random_forest": {
        "type": "RandomForestRegressor",
        "params": {
        },
    },

    "xgboost": {
        "type": "XGBRegressor",
        "params": {
            "colsample_bytree": 0.8,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 1,
            "n_estimators": 1800,
            "reg_alpha": 0.01,
            "reg_lambda": 1,
            "subsample": 0.8,
        },
    },

    "lightgbm": {
        "type": "LGBMRegressor",
        "params": {
            "colsample_bytree": 0.8,
            "learning_rate": 0.03,
            "max_depth": 5,
            "min_child_samples": 4,
            "n_estimators": 1200,
            "num_leaves": 6,
            "subsample": 0.8,
        },
    },

    "catboost": {
        "type": "CatBoostRegressor",
        "params": {
            "depth": 5,
            "iterations": 900,
            "l2_leaf_reg": 2,
            "learning_rate": 0.05,
            "min_child_samples": 4,
        },
    },
    "torch_mlp": {
        "type": "TorchMLPRegressor",
        "params": {
            "hidden_dims": (16, 8),
            "dropout": 0.3,
            "batch_size": 64,
            "learning_rate": 1e-3,
            "weight_decay": 1e-3,
            "max_epochs": 100,
            "patience": 10,
            "validation_fraction": 0.15,
            "random_state": 42,
            "tolerance": 1e-4,
            "device": None,
            "scheduler_mode": "min",
            "scheduler_factor": 0.7,
            "scheduler_patience": 3,
        },
        "use_scaler": True,
    },
}
#параметры ансамблей
BASE_ENSEMBLE_CONFIGS = {
    "VotingRegressor": { "type" : "VotingRegressor",
                        "base_models_name": ["xgboost", "catboost", "random_forest" ],
                        "weights": [0.575, 0.33, 0.084]
                        },
     "stacking_regressor": {
        "type": "StackingRegressor",
        "base_models_name": ["xgboost", "lightgbm", "catboost", "random_forest"],
        "final_estimator_params": {
            "alpha": 0.888,
        },
        "params": {
            "cv": 5,
            "n_jobs": -1,
            "passthrough": False,
        },
    },
}