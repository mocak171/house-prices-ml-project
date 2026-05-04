from __future__ import annotations

import pandas as pd

def add_total_bathroom(df: pd.DataFrame) -> pd.DataFrame:  # всего ванных
    if {"FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"}.issubset(df.columns):
        df["total_bathroom"] = df["FullBath"] + 0.5 * df["HalfBath"] + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    return df

def add_age_house(df: pd.DataFrame) -> pd.DataFrame: # возраст дома, считаем от ремонта
    if {"YrSold", "YearRemodAdd"}.issubset(df.columns):
        df["Age_house"] = df["YrSold"] - df["YearRemodAdd"]
    return df

def add_remod(df: pd.DataFrame) -> pd.DataFrame: # был ли вообще ремонт у дома
    if {"YearBuilt", "YearRemodAdd"}.issubset(df.columns):
        df["Remod"] = (df["YearBuilt"] != df["YearRemodAdd"]).astype(int)
    return df

def add_is_new(df: pd.DataFrame) -> pd.DataFrame: # новый ли дом
    if {"YrSold", "YearBuilt"}.issubset(df.columns):
        df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)
    return df


def add_total_house_sq(df: pd.DataFrame) -> pd.DataFrame:  # считаем площадь всего дома
    if {"1stFlrSF", "2ndFlrSF", "TotalBsmtSF"}.issubset(df.columns):
        df["Total_house_sq"] = (
            df["1stFlrSF"]
            + df["2ndFlrSF"]
            + df["TotalBsmtSF"]
        )
    return df

def add_total_porch_sf(df: pd.DataFrame) -> pd.DataFrame:  # площадь крыльца
    if {"OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"}.issubset(df.columns):
        df["TotalPorchSF"] = (
            df["OpenPorchSF"]
            + df["EnclosedPorch"]
            + df["3SsnPorch"]
            + df["ScreenPorch"]
        )
    return df

def add_is_garage(df: pd.DataFrame) -> pd.DataFrame: # есть ли гараж
    if "GarageArea" in df.columns:
        df["IsGarage"] = (df["GarageArea"] > 0).astype(int)
    return df

def add_is_bsmt(df: pd.DataFrame) -> pd.DataFrame: # есть ли подвал
    if "TotalBsmtSF" in df.columns:
        df["IsBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    return df

def add_is_fireplace(df: pd.DataFrame) -> pd.DataFrame: # есть ли камин
    if "Fireplaces" in df.columns:
        df["IsFireplace"] = (df["Fireplaces"] > 0).astype(int)
    return df

def add_is_pool(df: pd.DataFrame) -> pd.DataFrame: # есть ли бассейн
    if "PoolArea" in df.columns:
        df["IsPool"] = (df["PoolArea"] > 0).astype(int)
    return df

def add_quall_area_liv(df: pd.DataFrame) -> pd.DataFrame: # качество * площадь
    if {"GrLivArea", "OverallQual"}.issubset(df.columns):
        df["QuallAreaLiv"] = df["GrLivArea"] * df["OverallQual"]
    return df

def add_overall_score(df: pd.DataFrame) -> pd.DataFrame: # состояние и качество
    if {"OverallQual", "OverallCond"}.issubset(df.columns):
        df["OverallScore"] = df["OverallQual"] * df["OverallCond"]
    return df

def add_garage_score(df: pd.DataFrame) -> pd.DataFrame: # для гаража
    if {"GarageArea", "GarageCars"}.issubset(df.columns):
        df["GarageScore"] = df["GarageArea"] * df["GarageCars"]
    return df



