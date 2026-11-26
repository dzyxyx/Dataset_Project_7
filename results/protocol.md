# Протокол сравнения «экспертные правила против обученной модели»

Дата: 2026-11-26

## Данные
- Файл: `data/processed/blocks_features.gpkg`, кварталов всего 375, в сравнении 315
  (исключены метки ['excluded'] и неразмеченные).
- Классы и число кварталов:

| typology   |   кварталов |
|:-----------|------------:|
| izhs       |         109 |
| mkd_mid    |          80 |
| mkd_high   |          50 |
| public     |          33 |
| industrial |          16 |
| mkd_low    |          14 |
| green      |          13 |

- Признаки (30): area_ha, perimeter_m, compactness, elongation, rectangularity, n_buildings, coverage, far, buildings_per_ha, mean_footprint_m2, median_footprint_m2, max_footprint_m2, mean_levels, max_levels, levels_known_share, bshare_apartments, bshare_house, bshare_commercial, bshare_industrial, bshare_public, bshare_garages, bshare_unknown, bshare_other, lu_residential, lu_commercial, lu_industrial, lu_green, lu_other, dist_center_km, dist_major_road_m

## Методы
- **rules** — пороговые экспертные правила, не обучаются. Пороги:
  `{"green_max_coverage": 0.03, "industrial_share": 0.5, "public_share": 0.5, "izhs_share": 0.5, "high_levels": 9, "mid_levels": 5}`
- **logreg** — StandardScaler + LogisticRegression(class_weight=balanced, max_iter=5000)
- **gboost** — HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4,
  class_weight=balanced)

## Условия сравнения
- Одни и те же кварталы и одни и те же фолды для всех методов.
- RepeatedStratifiedKFold: 5 фолдов × 5 повторов = 25 оценок, seed = 42.
- Метрика: F1-macro (среднее F1 по классам, устойчиво к дисбалансу).
- Правила не обучаются, поэтому на каждом фолде оцениваются на той же тестовой части.

## Результаты: F1-macro

|        |   f1_macro_mean |   f1_macro_std |   f1_macro_min |   f1_macro_max |
|:-------|----------------:|---------------:|---------------:|---------------:|
| rules  |          0.4613 |         0.0788 |         0.2868 |         0.6216 |
| logreg |          0.5804 |         0.0898 |         0.4352 |         0.7857 |
| gboost |          0.5917 |         0.0662 |         0.4363 |         0.7219 |

## F1 по классам (out-of-fold, первый повтор)

|            |   rules |   logreg |   gboost |   support |
|:-----------|--------:|---------:|---------:|----------:|
| green      |   0.667 |    0.56  |    0.741 |        13 |
| industrial |   0.273 |    0.588 |    0.71  |        16 |
| izhs       |   0.53  |    0.927 |    0.946 |       109 |
| mkd_high   |   0.575 |    0.621 |    0.68  |        50 |
| mkd_low    |   0.133 |    0.111 |    0.095 |        14 |
| mkd_mid    |   0.49  |    0.531 |    0.675 |        80 |
| public     |   0.632 |    0.535 |    0.636 |        33 |

## Важность признаков (gboost, permutation importance, топ-10)

| feature             |   importance |    std |
|:--------------------|-------------:|-------:|
| dist_center_km      |       0.037  | 0.0074 |
| mean_levels         |       0.0364 | 0.007  |
| lu_industrial       |       0.0335 | 0.0104 |
| bshare_apartments   |       0.025  | 0.0075 |
| bshare_commercial   |       0.0062 | 0.0022 |
| mean_footprint_m2   |       0.0057 | 0.0024 |
| levels_known_share  |       0.0035 | 0.0029 |
| median_footprint_m2 |       0.0018 | 0.0027 |
| elongation          |       0      | 0      |
| rectangularity      |       0      | 0      |

## Согласованность разметки

```
Двойная разметка: 84 кварталов
Совпадение: 73.8%
Каппа Коэна: 0.691

разметчик 2  excluded  green  industrial  izhs  mkd_high  mkd_low  mkd_mid  public
разметчик 1                                                                       
excluded           12      5           0     0         0        1        0       0
green               1      1           0     0         0        0        0       0
industrial          0      0           3     1         0        0        0       0
izhs                0      1           0    18         0        0        0       0
mkd_high            0      0           0     0        12        0        0       0
mkd_low             0      0           0     0         0        1        1       3
mkd_mid             0      0           0     0         3        3        7       2
public              0      0           0     0         0        0        1       8
```

## Воспроизводимость
Версии: `{"python": "3.11.9", "scikit-learn": "1.9.1", "pandas": "3.1.1", "numpy": "2.4.6", "geopandas": "1.2.0"}`. Запуск: `python scripts/05_train_compare.py`.
