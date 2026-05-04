from __future__ import annotations

from sklearn.model_selection import KFold, cross_validate, GridSearchCV
import numpy as np


from src.models import build_model

# обычная cv
def run_cross_validation(model_name, estimator, X, y, cv_config, scoring):
    y_log = np.log1p(y)
    cv = KFold(**cv_config)
    scores = cross_validate(
        estimator = estimator,
        X = X,
        y = y_log,
        cv = cv,
        scoring = scoring,
    )
    rmse = -scores["test_score"]
    cv_results = {
        "model": model_name,
        "rmse": rmse.mean(),
        "rmse_std": rmse.std(),
    }
    return cv_results
#гридсёёрч для поиска гиперпараметров
def run_grid_search(model_name, estimator, X, y, param_grid, cv_config, scoring):
    y_log = np.log1p(y)
    cv = KFold(**cv_config)
    grid_search = GridSearchCV(
        estimator = estimator,
        param_grid = param_grid,
        cv = cv,
        scoring = scoring,
        n_jobs=-1,
    )
    grid_search.fit(X, y_log)

    model_cv_results = {
        "model": model_name,
        "rmse": -grid_search.best_score_,
        "best_params": grid_search.best_params_,
        "best_estimator": grid_search.best_estimator_,
        "cv_results": grid_search.cv_results_,
    }


