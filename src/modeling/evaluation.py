"""Validação temporal (walk-forward), pipelines e execução de experimentos."""
import numpy as np
import pandas as pd
import catboost as cb
import lightgbm as lgb
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.etl.prepare import CATEGORICAL, NUMERIC
from src.modeling import metrics as m


def walk_forward_splits(df, test_days=7, min_train_days=21):
    """Expanding window: treina até a data t, testa a semana seguinte.

    Retorna lista de tuplas (train_idx, test_idx) respeitando a ordem temporal.
    """
    dates = df["fecha"]
    min_date = dates.min()
    max_date = dates.max()
    step = pd.Timedelta(days=test_days)
    start = min_date + pd.Timedelta(days=min_train_days)
    splits = []
    while start <= max_date:
        end = min(start + step - pd.Timedelta(seconds=1), max_date)
        tr = np.where(dates < start)[0]
        te = np.where((dates >= start) & (dates <= end))[0]
        if len(te) > 0:
            splits.append((tr, te))
        start += step
    return splits


class _BalancedHistGB(HistGradientBoostingClassifier):
    """HistGradientBoostingClassifier que injeta sample_weight no fit.

    O HistGB não aceita `class_weight`, então o balanceamento é feito via
    `sample_weight`. O grau de balanceamento é controlado por `pos_weight`:

    - `None`  → peso balanceado automático (`compute_sample_weight("balanced")`,
      ~19:1 para a fraude).
    - `float` → peso fixo para a classe positiva (fraude); a maioria fica em 1.0.

    Os demais parâmetros são expostos explicitamente (em vez de `**kwargs`) para
    que o `clone()` do sklearn (usado pelo GridSearch/RandomizedSearchCV) preserve
    corretamente todos os hiperparâmetros.
    """

    def __init__(self, pos_weight=None, learning_rate=0.1, max_iter=200,
                 max_depth=6, min_samples_leaf=20, max_leaf_nodes=None,
                 l2_regularization=0.0, random_state=42):
        super().__init__(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            random_state=random_state,
        )
        self.pos_weight = pos_weight

    def fit(self, X, y, **kwargs):
        if self.pos_weight is None:
            sw = compute_sample_weight("balanced", y)
        else:
            sw = np.where(np.asarray(y) == 1, float(self.pos_weight), 1.0)
        return super().fit(X, y, sample_weight=sw, **kwargs)


def estimator_factories(use_class_weight: bool) -> dict:
    """Modelos de árvore (robustos a outliers/escala e à não-linearidade)."""
    def dt():
        return DecisionTreeClassifier(
            max_depth=6,
            class_weight="balanced" if use_class_weight else None,
            random_state=42,
        )

    def rf():
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced" if use_class_weight else None,
            n_jobs=-1,
            random_state=42,
        )

    def gb():
        if use_class_weight:
            return _BalancedHistGB(max_iter=200, max_depth=6, random_state=42)
        return HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=42)

    def xgbc():
        # XGBoost balanceia via scale_pos_weight (razão negativos/positivos ≈ 19)
        return xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=19.0 if use_class_weight else 1.0,
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss",
        )

    def lgbc():
        return lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            class_weight="balanced" if use_class_weight else None,
            n_jobs=-1,
            random_state=42,
            verbosity=-1,
        )

    def cbc():
        return cb.CatBoostClassifier(
            iterations=200,
            depth=6,
            learning_rate=0.1,
            auto_class_weights="Balanced" if use_class_weight else None,
            verbose=False,
            random_seed=42,
            thread_count=-1,
        )

    return {
        "Árvore de Decisão": dt,
        "Random Forest": rf,
        "Gradient Boosting": gb,
        "XGBoost": xgbc,
        "LightGBM": lgbc,
        "CatBoost": cbc,
    }


def build_pipeline(estimator, scaler, use_smote: bool,
                   numeric_cols=None, categorical_cols=None) -> ImbPipeline:
    numeric_cols = NUMERIC if numeric_cols is None else list(numeric_cols)
    categorical_cols = CATEGORICAL if categorical_cols is None else list(categorical_cols)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", scaler),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Ausente")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer(
        [("num", num_pipe, numeric_cols), ("cat", cat_pipe, categorical_cols)],
        sparse_threshold=0.0,
    )
    steps = [("pre", preprocess)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=42, sampling_strategy=0.5)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


def get_score(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def get_feature_importance(pipe, X_val, y_val, n_repeats=5, random_state=42) -> pd.DataFrame:
    """Importância por permutação das features de um pipeline já treinado.

    Mede a queda de desempenho (ROC-AUC) ao embaralhar cada feature — funciona
    para qualquer modelo. `X_val`/`y_val` devem ser dados não usados no treino.

    Retorna DataFrame com colunas `feature` e `importance`, ordenado decrescente.
    Nomes vêm do pré-processamento: `num__<col>` (numéricas) e `cat__<col>_<valor>`
    (categóricas após one-hot).
    """
    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    X_val_t = pre.transform(X_val)
    result = permutation_importance(
        model, X_val_t, y_val,
        n_repeats=n_repeats, scoring="roc_auc",
        random_state=random_state, n_jobs=-1,
    )
    imp = pd.DataFrame({"feature": names, "importance": result.importances_mean})
    return imp.sort_values("importance", ascending=False).reset_index(drop=True)


def get_shap_importance(pipe, X_val, max_display=None) -> pd.DataFrame:
    """Importância global das features via SHAP (TreeExplainer).

    Baseada no comportamento do modelo — mais confiável que o `gain`/information
    gain em cenários de desbalanceamento extremo (o gain favorece a classe
    majoritária). `X_val` deve ser uma amostra não usada no treino.

    Retorna DataFrame com colunas `feature` e `importance` (média de |SHAP|),
    ordenado decrescente. Se `max_display` for informado, retorna só o top-N.
    """
    import shap

    pre = pipe.named_steps["pre"]
    model = pipe.named_steps["model"]
    names = pre.get_feature_names_out()
    X_val_t = pre.transform(X_val)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val_t)
    if isinstance(shap_values, list):  # multiclasse retorna uma lista
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)
    imp = pd.DataFrame({"feature": names, "importance": np.abs(shap_values).mean(axis=0)})
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
    if max_display:
        return imp.head(max_display)
    return imp


def evaluate_experiment(X, y, splits, estimator_fn, scaler, use_smote=False,
                        numeric_cols=None, categorical_cols=None, **metric_kwargs):
    rows = []
    for tr, te in splits:
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        pipe = build_pipeline(estimator_fn(), scaler, use_smote,
                              numeric_cols=numeric_cols, categorical_cols=categorical_cols)
        pipe.fit(Xtr, ytr)
        score = get_score(pipe, Xte)
        rows.append(m.fold_metrics(yte, score))
    return pd.DataFrame(rows)
