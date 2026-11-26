"""
05_train_compare.py — сравнение «экспертные правила против обученной модели»
для типологии застройки (модуль «ИИ-архитектор», п. 3.3 и 4.1.2 ТЗ).

Методы (на одних и тех же кварталах и одних и тех же фолдах):
  rules    — пороговые экспертные правила (THRESHOLDS ниже, не обучаются)
  logreg   — логистическая регрессия (со стандартизацией признаков)
  gboost   — градиентный бустинг (HistGradientBoostingClassifier)

Оценка: повторённая стратифицированная кросс-валидация (REPEATS × FOLDS),
метрика F1-macro (п. 4.1.2). Для моделей и правил считаются F1 на каждом
фолде, затем среднее ± ст. откл.

Вход: blocks_features.gpkg после разметки (поле typology).
Выход (папка results/):
  comparison.csv            — F1-macro по методам (среднее, ст. откл., по фолдам)
  per_class_f1.csv          — F1 по классам
  confusion_<метод>.csv     — матрицы ошибок (out-of-fold)
  feature_importance.csv    — важность признаков (permutation, gboost)
  predictions.gpkg          — кварталы с предсказаниями всех методов (для анализа ошибок)
  agreement.txt             — согласованность двух разметчиков (каппа Коэна)
  protocol.md               — протокол сравнения (п. 4.3.3)
"""
from __future__ import annotations

import json
import platform
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- пути проекта (скрипт можно запускать из любой папки)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# ---------------- настройки ----------------
INPUT = str(PROCESSED / "blocks_features.gpkg")
LABEL = "typology"
EXCLUDE_LABELS = {"excluded", ""}
OUT = RESULTS
SEED = 42
FOLDS, REPEATS = 5, 5
MIN_CLASS = FOLDS            # классы меньше этого не участвуют (их не разложить по фолдам)

# Пороговые правила: черновик, пороги правятся здесь. Правила проверяются по порядку,
# срабатывает первое подходящее.
THRESHOLDS = {
    "green_max_coverage": 0.03,     # почти нет застройки -> green
    "industrial_share": 0.5,        # промзданий + гаражей в застройке или промышленного landuse
    "public_share": 0.5,            # общественных + коммерческих зданий
    "izhs_share": 0.5,              # частных домов
    "high_levels": 9,               # средняя этажность для mkd_high
    "mid_levels": 5,                # средняя этажность для mkd_mid
}
# -------------------------------------------

NON_FEATURES = {"block_id", "district", "landuse_main", "auto_flag", "typology", "annotator",
                "confidence", "comment", "double_label", "typology_2", "annotator_2", "geometry"}


def rules_predict(df: pd.DataFrame, t=THRESHOLDS) -> np.ndarray:
    """Пороговые экспертные правила типологии."""
    out = []
    for _, r in df.iterrows():
        if r["n_buildings"] == 0 or r["coverage"] < t["green_max_coverage"]:
            out.append("green")
        elif (r["bshare_industrial"] + r["bshare_garages"] >= t["industrial_share"]
              or r["lu_industrial"] >= t["industrial_share"]):
            out.append("industrial")
        elif r["bshare_public"] + r["bshare_commercial"] >= t["public_share"]:
            out.append("public")
        elif r["bshare_house"] >= t["izhs_share"]:
            out.append("izhs")
        elif r["mean_levels"] >= t["high_levels"]:
            out.append("mkd_high")
        elif r["mean_levels"] >= t["mid_levels"]:
            out.append("mkd_mid")
        else:
            out.append("mkd_low")
    return np.array(out, dtype=object)


def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=5000, class_weight="balanced",
                                                   random_state=SEED)),
        "gboost": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
                                                 class_weight="balanced", random_state=SEED),
    }


def load():
    if INPUT.endswith(".csv"):
        df = pd.read_csv(INPUT)
        geo = None
    else:
        geo = gpd.read_file(INPUT, layer="blocks")
        df = pd.DataFrame(geo.drop(columns="geometry"))
    df[LABEL] = df[LABEL].fillna("").astype(str).str.strip()
    return df, geo


def agreement(df) -> str:
    if "typology_2" not in df:
        return "Второй разметки нет."
    d = df[df["double_label"].astype(str).str.lower().isin(["true", "1"])].copy()
    d["typology_2"] = d["typology_2"].fillna("").astype(str).str.strip()
    d = d[(d[LABEL] != "") & (d["typology_2"] != "")]
    if len(d) < 10:
        return f"Двойная разметка: {len(d)} кварталов — мало для оценки (нужно ≥ 10)."
    k = cohen_kappa_score(d[LABEL], d["typology_2"])
    acc = (d[LABEL] == d["typology_2"]).mean()
    cm = pd.crosstab(d[LABEL], d["typology_2"], rownames=["разметчик 1"], colnames=["разметчик 2"])
    return (f"Двойная разметка: {len(d)} кварталов\nСовпадение: {acc:.1%}\n"
            f"Каппа Коэна: {k:.3f}\n\n{cm.to_string()}")


def main():
    OUT.mkdir(exist_ok=True)
    df, geo = load()
    labeled = df[~df[LABEL].isin(EXCLUDE_LABELS)].copy()
    counts = labeled[LABEL].value_counts()
    small = counts[counts < MIN_CLASS]
    if len(small):
        print(f"ВНИМАНИЕ: классы меньше {MIN_CLASS} кварталов исключены: {small.to_dict()}")
        labeled = labeled[~labeled[LABEL].isin(small.index)]
    if labeled[LABEL].nunique() < 2:
        raise SystemExit("Размечено слишком мало кварталов или всего один класс — сравнивать нечего.")

    features = [c for c in labeled.columns if c not in NON_FEATURES
                and pd.api.types.is_numeric_dtype(labeled[c])]
    X = labeled[features].astype(float).fillna(0).to_numpy()
    y = labeled[LABEL].to_numpy()
    classes = sorted(set(y))
    print(f"Кварталов в сравнении: {len(y)}, классов: {len(classes)}, признаков: {len(features)}")
    print(labeled[LABEL].value_counts().to_string())

    rule_pred = rules_predict(labeled)
    cv = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED)
    scores = {"rules": [], "logreg": [], "gboost": []}
    oof = {m: np.empty(len(y), dtype=object) for m in ("logreg", "gboost")}   # 1-й повтор

    for i, (tr, te) in enumerate(cv.split(X, y)):
        scores["rules"].append(f1_score(y[te], rule_pred[te], labels=classes, average="macro",
                                        zero_division=0))
        for name, model in make_models().items():
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            scores[name].append(f1_score(y[te], p, labels=classes, average="macro", zero_division=0))
            if i < FOLDS:
                oof[name][te] = p

    preds = {"rules": rule_pred, **oof}
    comp = pd.DataFrame({m: {"f1_macro_mean": np.mean(s), "f1_macro_std": np.std(s, ddof=1),
                             "f1_macro_min": np.min(s), "f1_macro_max": np.max(s)}
                         for m, s in scores.items()}).T.round(4)
    folds = pd.DataFrame(scores).round(4)
    folds.index.name = "fold"
    comp.to_csv(OUT / "comparison.csv", encoding="utf-8-sig")
    folds.to_csv(OUT / "f1_by_fold.csv", encoding="utf-8-sig")

    per_class = pd.DataFrame({m: f1_score(y, p, labels=classes, average=None, zero_division=0)
                              for m, p in preds.items()}, index=classes).round(3)
    per_class["support"] = [int((y == c).sum()) for c in classes]
    per_class.to_csv(OUT / "per_class_f1.csv", encoding="utf-8-sig")
    for m, p in preds.items():
        pd.DataFrame(confusion_matrix(y, p, labels=classes), index=classes, columns=classes) \
            .to_csv(OUT / f"confusion_{m}.csv", encoding="utf-8-sig")

    # важность признаков (модель на всех данных; для исследования объяснимости)
    gb = make_models()["gboost"].fit(X, y)
    imp = permutation_importance(gb, X, y, scoring="f1_macro", n_repeats=10, random_state=SEED)
    importance = pd.DataFrame({"feature": features, "importance": imp.importances_mean,
                               "std": imp.importances_std}).sort_values("importance", ascending=False)
    importance.round(4).to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")

    # предсказания по кварталам — для анализа ошибок (этап 4)
    if geo is not None:
        g = geo.loc[labeled.index, ["block_id", LABEL, "geometry"]].copy()
        for m, p in preds.items():
            g[f"pred_{m}"] = p
            g[f"ok_{m}"] = g[f"pred_{m}"] == g[LABEL]
        p = OUT / "predictions.gpkg"
        if p.exists():
            p.unlink()
        g.to_file(p, layer="predictions", driver="GPKG")

    agr = agreement(df)
    (OUT / "agreement.txt").write_text(agr, encoding="utf-8")

    write_protocol(labeled, features, comp, per_class, importance, agr, len(df))
    print("\nF1-macro (среднее ± ст. откл. по", FOLDS * REPEATS, "фолдам):")
    for m, r in comp.iterrows():
        print(f"  {m:7s} {r.f1_macro_mean:.3f} ± {r.f1_macro_std:.3f}")
    print(f"\nПо классам:\n{per_class.to_string()}")
    print(f"\n{agr}\n\nГотово: папка {OUT}/")


def _md(df, index=True):
    """Таблица в markdown; без пакета tabulate — моноширинный текст."""
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return "```\n" + df.to_string(index=index) + "\n```"


def write_protocol(labeled, features, comp, per_class, importance, agr, n_total):
    versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__, "geopandas": gpd.__version__}
    md = f"""# Протокол сравнения «экспертные правила против обученной модели»

Дата: {date.today().isoformat()}

## Данные
- Файл: `{Path(INPUT).resolve().relative_to(ROOT).as_posix()}`, кварталов всего {n_total}, в сравнении {len(labeled)}
  (исключены метки {sorted(EXCLUDE_LABELS - {''})} и неразмеченные).
- Классы и число кварталов:

{_md(labeled[LABEL].value_counts().rename('кварталов'))}

- Признаки ({len(features)}): {', '.join(features)}

## Методы
- **rules** — пороговые экспертные правила, не обучаются. Пороги:
  `{json.dumps(THRESHOLDS, ensure_ascii=False)}`
- **logreg** — StandardScaler + LogisticRegression(class_weight=balanced, max_iter=5000)
- **gboost** — HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
  class_weight=balanced)

## Условия сравнения
- Одни и те же кварталы и одни и те же фолды для всех методов.
- RepeatedStratifiedKFold: {FOLDS} фолдов × {REPEATS} повторов = {FOLDS * REPEATS} оценок, seed = {SEED}.
- Метрика: F1-macro (среднее F1 по классам, устойчиво к дисбалансу).
- Правила не обучаются, поэтому на каждом фолде оцениваются на той же тестовой части.

## Результаты: F1-macro

{_md(comp)}

## F1 по классам (out-of-fold, первый повтор)

{_md(per_class)}

## Важность признаков (gboost, permutation importance, топ-10)

{_md(importance.head(10).round(4), index=False)}

## Согласованность разметки

```
{agr}
```

## Воспроизводимость
Версии: `{json.dumps(versions)}`. Запуск: `python scripts/05_train_compare.py`.
"""
    (OUT / "protocol.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
