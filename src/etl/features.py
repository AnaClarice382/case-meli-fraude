"""Feature engineering — features temporais (z-score vs janela móvel)."""
import numpy as np
import pandas as pd


def rolling_zscore(
    values: pd.Series,
    window_days: int = 7,
    min_periods: int = 20,
) -> pd.Series:
    """Z-score de `values` contra a média/desvio dos últimos `window_days` dias.

    A janela cobre apenas o passado (exclui o instante atual) para evitar
    vazamento de dados. `values` deve ter DatetimeIndex ordenado.
    """
    rolling = values.rolling(f"{window_days}D", min_periods=min_periods)
    mean = rolling.mean().shift(1)
    std = rolling.std().shift(1)
    return (values - mean) / std.replace(0, np.nan)


def monto_zscore(df: pd.DataFrame, window_days: int = 7) -> pd.Series:
    """Z-score do log1p(monto) contra a janela temporal passada."""
    return rolling_zscore(np.log1p(df["monto"]), window_days)
