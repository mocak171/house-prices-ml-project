from __future__ import annotations
import config
import numpy as np


from src.data import  load_competition_data, split_X_and_y
from src.train import run_cross_validation, run_grid_search
from src.models import build_model
from src.utils import ensure_directories, save_model_artifact, set_global_seed
import pandas as pd

import joblib



def main() -> None:
    set_global_seed(config.RANDOM_SEED)
    ensure_directories([config.OUTPUT_DIR, config.MODELS_DIR, config.SUBMISSIONS_DIR])

    train_df, test_df = load_competition_data(config.TRAIN_PATH, config.TEST_PATH)
    X, y = split_X_and_y(train_df, config.TARGET_COLUMN)

    estimator = build_model(config.MODEL_NAME)
    # запускаем cv и сохраняем нашу модель в outputs/models
    if config.MODE == "cv":
        cv_result = run_cross_validation(
                            model_name=config.MODEL_NAME,
                            estimator=estimator,
                            X = X,
                            y = y,
                            cv_config = config.CV_CONFIG,
                            scoring = config.SCORING,
        )
        print(f" Model {cv_result['model']}")
        print(f" rmse {cv_result['rmse']:.5f}")
        print(f" rmse_std {cv_result['rmse_std']:.5f}")

        estimator.fit(X, np.log1p(y))

        save_model_artifact(estimator, config.MODEL_PATH)

        print(f"Model saved to {config.MODEL_PATH}")

        return
    #  запускаем грид сёрч и сохраняем нашу лучшую  модель в outputs/models
    elif config.MODE == "grid":
        if config.MODEL_NAME not in config.PARAM_GRIDS:
            raise ValueError(f"No param grid found for model: {config.MODEL_NAME}")
        grid_result = run_grid_search(
            model_name = config.MODEL_NAME,
            estimator = estimator,
            X = X,
            y = y,
            param_grid = config.PARAM_GRIDS[config.MODEL_NAME],
            cv_config = config.CV_CONFIG,
            scoring =config.SCORING,
        )
        print(f" Model: {grid_result['model']}")
        print(f" RMSE: {grid_result['rmse']:.5f}")
        print(f" Best params: {grid_result['best_params']}")

        save_model_artifact(grid_result["best_estimator"], config.MODEL_PATH)

        print(f"Model saved to {config.MODEL_PATH}")
        return
    # делаем сабмит и сохраняем в outputs/submissions
    elif config.MODE == "submit":
        fitted_model = joblib.load(config.MODEL_PATH)
        submission_predictions_log = fitted_model.predict(test_df)
        submission_predictions = np.expm1(submission_predictions_log)

        submission = pd.DataFrame({"Id": test_df["Id"],
                                    "SalePrice": submission_predictions,})
        submission.to_csv(config.SUBMISSION_PATH, index=False)
        print(f"Sumission saved to {config.SUBMISSION_PATH}")


if __name__ == "__main__":
    main()













