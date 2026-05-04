from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.features import (
    add_total_bathroom,
    add_age_house,
    add_remod,
    add_is_new,
    add_total_house_sq,
    add_total_porch_sf,
    add_is_garage,
    add_is_bsmt,
    add_is_fireplace,
    add_is_pool,
    add_quall_area_liv,
    add_overall_score,
    add_garage_score,
)

#  Кастомный sklearn-compatible preprocessing pipeline.
class HousePricesPreprocessor(BaseEstimator, TransformerMixin):

    #  Категориальные признаки, где NaN = отсутствие объекта
    none_fill_cols = [
        "PoolQC",
        "MiscFeature",
        "Alley",
        "Fence",
        "FireplaceQu",
        "GarageType",
        "GarageFinish",
        "GarageQual",
        "GarageCond",
        "BsmtQual",
        "BsmtCond",
        "BsmtExposure",
        "BsmtFinType1",
        "BsmtFinType2",
        "MasVnrType"
    ]
    #  Числовые признаки, где NaN = отсутствие объекта
    zero_fill_cols = [
        "GarageYrBlt",
        "GarageArea",
        "GarageCars",
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "TotalBsmtSF",
        "BsmtFullBath",
        "BsmtHalfBath",
        "MasVnrArea"
    ]
    # Категориальные признаки, где NaN = обычный пропуск
    mode_fill_cols = [
        "MSZoning",
        "Electrical",
        "KitchenQual",
        "Functional",
        "Exterior1st",
        "Exterior2nd",
        "SaleType",
        "Utilities"
    ]
    # Ordinal encoding
    qual_map = {
        "None": 0,
        "Po": 1,
        "Fa": 2,
        "TA": 3,
        "Gd": 4,
        "Ex": 5
    }

    exposure_map = {
        "None": 0,
        "No": 1,
        "Mn": 2,
        "Av": 3,
        "Gd": 4
    }

    fin_type_map = {
        "None": 0,
        "Unf": 1,
        "LwQ": 2,
        "Rec": 3,
        "BLQ": 4,
        "ALQ": 5,
        "GLQ": 6
    }

    garage_finish_map = {
        "None": 0,
        "Unf": 1,
        "RFn": 2,
        "Fin": 3
    }
    paved_drive_map = {
        "N": 0,
        "P": 1,
        "Y": 2
    }

    central_air_map = {
        "N": 0,
        "Y": 1
    }

    functional_map = {
        "Sal": 1,
        "Sev": 2,
        "Maj2": 3,
        "Maj1": 4,
        "Mod": 5,
        "Min2": 6,
        "Min1": 7,
        "Typ": 8
    }
    # для каждой  ordinal фичи теперь есть словарь
    ordinal_mappings = {
        "PoolQC": qual_map,
        "FireplaceQu": qual_map,
        "GarageQual": qual_map,
        "GarageCond": qual_map,
        "BsmtQual": qual_map,
        "BsmtCond": qual_map,
        "KitchenQual": qual_map,
        "HeatingQC": qual_map,

        "BsmtExposure": exposure_map,
        "BsmtFinType1": fin_type_map,
        "BsmtFinType2": fin_type_map,
        "GarageFinish": garage_finish_map,
        "PavedDrive": paved_drive_map,
        "CentralAir": central_air_map,
        "Functional": functional_map
    }
    # скошенные признаки
    LOG_COLUMNS = (
        "LotArea",
        "GrLivArea",
        "TotalBsmtSF",
        "1stFlrSF",
        "GarageArea",
        "Total_house_sq",
        "TotalPorchSF",
    )
    # Колонки которые дропнем

    DROP_COLUMNS = ( "Id",

    )
    def __init__(self, use_catboost=False):
        self.use_catboost = use_catboost
        # True не делаем one-hot, оставляем категории как строки
        # False используем pd.get_dummies
    def fit(self, X, y=None):
        # сохраняет статистики, необходимые для transform
        df = X.copy()

        #считаем моды
        self.mode_values_ = {}
        for col in self.mode_fill_cols:
            if col in df.columns:
                mode_value = df[col].mode()[0]
                self.mode_values_[col] = mode_value
        self.lotfrontage_by_neighborhood_ = {}
        self.lotfrontage_global_median_ = None
        # LotFrontage: групповые медианы
        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            self.lotfrontage_by_neighborhood_ = (
                df.groupby("Neighborhood")["LotFrontage"].median().to_dict()
            )
            self.lotfrontage_global_median_ = df["LotFrontage"].median()
        #  # Прогоняем transform для фиксации фичей
        transformed = self._transform_frame(df)

        if not self.use_catboost:
            #  # фиксируем набор колонок
            self.feature_names_ = transformed.columns.tolist()
        else:
            # # сохраняем список категориальных фичей для CatBoost
            self.cat_feature_names_ = transformed.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

        return self
    def transform(self, X):
        # Применяет preprocessing с использованием сохранённых статистик
        transformed =self._transform_frame(X.copy())
        if not self.use_catboost:
            transformed = transformed.reindex(columns=self.feature_names_, fill_value=0)
        return transformed
    def _transform_frame(self, df):
        # mode fill
        for col, value in self.mode_values_.items():
            if col in df.columns:
                df[col] = df[col].fillna(value)
        # None для категорильаных фичей
        for col in self.none_fill_cols:
            if col in df.columns:
                df[col] = df[col].fillna("None")
        #None для числовых фичей
        for col in self.zero_fill_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        # ordinal encoding
        for col, value in self.ordinal_mappings.items():
            if col in df.columns:
                df[col] = df[col].map(value)
                df[col] = df[col].fillna(0) # если вдруг появятся новые категории

        if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
            df["LotFrontage"] = df["LotFrontage"].fillna(
                df["Neighborhood"].map(self.lotfrontage_by_neighborhood_)
            )
            df["LotFrontage"] = df["LotFrontage"].fillna(
                self.lotfrontage_global_median_
            )
        # feature engineering
        df = add_total_bathroom(df)
        df = add_age_house(df)
        df = add_remod(df)
        df = add_is_new(df)
        df = add_total_house_sq(df)
        df = add_total_porch_sf(df)
        df = add_is_garage(df)
        df = add_is_bsmt(df)
        df = add_is_fireplace(df)
        df = add_is_pool(df)
        df = add_quall_area_liv(df)
        df = add_overall_score(df)
        df = add_garage_score(df)

        # обработаем скошенные признаки
        for col in self.LOG_COLUMNS:
            if col in df.columns:
                df[col] = np.log1p(df[col])

        # дропаем ненужные колонки
        existing_drop_columns = [column for column in self.DROP_COLUMNS if column in df.columns]
        df = df.drop(columns = existing_drop_columns)

        # обработка категориальных признаков
        object_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if self.use_catboost:
            for col in object_cols:
                df[col] = df[col].astype(str)
            return df
        if object_cols:
            df = pd.get_dummies(df, columns = object_cols, drop_first=False, dtype=int)
        return df














