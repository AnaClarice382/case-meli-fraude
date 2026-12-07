"""Carregamento e preparação de features para modelagem."""
import numpy as np
import pandas as pd

from src.etl.features import monto_zscore

NUMERIC = [
    "b", "c", "d", "e", "f", "h", "k", "l", "m",
    "monto_log", "z_monto", "abs_z_monto", "hora", "dia_semana", "n",
]
CATEGORICAL = ["a", "g", "o", "p", "periodo_dia"]


def load_data(path: str = "dados.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    return df.sort_values("fecha").reset_index(drop=True)


def _periodo(hora: int) -> str:
    if hora < 6:
        return "Madrugada"
    if hora < 12:
        return "Manhã"
    if hora < 18:
        return "Tarde"
    return "Noite"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["monto_log"] = np.log1p(df["monto"])
    df["hora"] = df["fecha"].dt.hour
    df["dia_semana"] = df["fecha"].dt.day_of_week
    df["periodo_dia"] = df["hora"].map(_periodo)

    # z-score do monto vs janela temporal passada (sem vazamento)
    t = df.set_index("fecha")
    df["z_monto"] = monto_zscore(t).to_numpy()
    df["abs_z_monto"] = df["z_monto"].abs()

    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[NUMERIC + CATEGORICAL].copy()
    for col in CATEGORICAL:
        X[col] = X[col].astype(object)
    y = df["fraude"].astype(int)
    return X, y
