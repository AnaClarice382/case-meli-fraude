"""Métricas para avaliação de modelos de fraude (problema desbalanceado)."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def pr_auc(y_true, y_score) -> float:
    """Precision-Recall AUC — métrica principal para classes desbalanceadas."""
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def ks_statistic(y_true, y_score) -> float:
    """Kolmogorov-Smirnov: separação máxima entre as curvas de score."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def operating_point(y_true, y_score, target_precision=0.9, cost_fn=10.0, cost_fp=1.0) -> dict:
    """Ponto de operação com precision >= target_precision e maior recall.

    Retorna recall, precision, threshold e custo por 1.000 transações nesse ponto.
    Custo = cost_fp * FP + cost_fn * FN (fraude custa cost_fn vezes mais que bloqueio).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    mask = precision >= target_precision
    if not mask.any():
        return {"recall": np.nan, "precision": np.nan, "threshold": np.nan, "cost_per_1000": np.nan}

    idx = np.where(mask)[0]
    best = idx[int(np.argmax(recall[idx]))]
    thr = thresholds[best] if best < len(thresholds) else thresholds[-1]

    y_pred = (np.asarray(y_score) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = cost_fp * fp + cost_fn * fn
    return {
        "recall": float(recall[best]),
        "precision": float(precision[best]),
        "threshold": float(thr),
        "cost_per_1000": float(cost) / len(y_true) * 1000,
    }


def evaluate_cost(y_true, y_score, threshold=0.5, cost_fn=10.0, cost_fp=1.0, monto=None) -> dict:
    """Matriz de confusão e custo em um threshold fixo.

    Se `monto` for informado, o custo é ponderado pelo valor de cada transação:
      - Fraude aprovada   (FN) → perde o monto inteiro (−100%)
      - Fraude recusada   (TP) → 0
      - Legítima aprovada (TN) → ganha o monto inteiro (+100%)
      - Legítima recusada (FP) → perde o monto inteiro (−100%)
    Caso contrário, usa pesos fixos (cost_fn por FN, cost_fp por FP).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = tn + fp + fn + tp

    if monto is not None:
        monto = np.asarray(monto, dtype=float)
        mask_tn = (y_true == 0) & (y_pred == 0)
        mask_fp = (y_true == 0) & (y_pred == 1)
        mask_fn = (y_true == 1) & (y_pred == 0)
        ganho = float(monto[mask_tn].sum())
        perda = float(monto[mask_fn].sum() + monto[mask_fp].sum())
        return {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "custo": perda,
            "ganho": ganho,
            "lucro": ganho - perda,
            "custo_por_1000": perda / total * 1000,
        }

    custo = float(cost_fp * fp + cost_fn * fn)
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "custo": custo,
        "custo_por_1000": custo / total * 1000,
    }


def fold_metrics(y_true, y_score, threshold=0.5) -> dict:
    """Métricas por fold: PR-AUC (principal), ROC-AUC, Precision e Recall.

    Precision/Recall dependem de um threshold de decisão — aqui usamos 0.5 (padrão
    do sklearn). A métrica principal de seleção continua sendo o PR-AUC (invariante
    ao threshold).
    """
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "PR-AUC": pr_auc(y_true, y_score),
        "ROC-AUC": roc_auc(y_true, y_score),
        "Precision": precision,
        "Recall": recall,
    }
