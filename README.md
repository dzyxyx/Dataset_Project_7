# Модуль «ИИ-архитектор»: типология застройки кварталов Екатеринбурга

Тема М3 «Нейросеть против свода правил», проект Ц2.48, УрФУ.
Датасет кварталов (OSM) и сравнение «пороговые экспертные правила против обученной модели».

## Структура

```
scripts/          код пайплайна (запускать по порядку)
data/raw/         исходная выгрузка OSM (.pbf)
data/interim/     промежуточные слои: OSM по городу, все кварталы, выбранные районы
data/processed/   датасет: blocks_features.gpkg / .csv (признаки + разметка)
results/          протокол сравнения, метрики, предсказания
docs/             схема разметки (TYPOLOGY.md), порядок разметки (LABELING.md),
                  карточка датасета (DATASET_CARD.md), результаты (RESULTS.md),
                  разбор кода (CODE_GUIDE.md)
labeling.qgz      проект QGIS для разметки; labeling_double.qgz — для второго разметчика
```

## Порядок запуска

```
python scripts/01_parser_osm.py        # .pbf -> data/interim/osm_ekb.gpkg
python scripts/02_build_blocks.py      # -> data/interim/blocks_ekb.gpkg
python scripts/03_select_district.py   # -> data/interim/blocks_subset.gpkg (Кировский + Ленинский)
python scripts/04_features.py          # -> data/processed/blocks_features.gpkg/.csv
# разметка в QGIS: открыть labeling.qgz (см. docs/LABELING.md, классы — docs/TYPOLOGY.md)
python scripts/merge_labels.py <копия>.gpkg   # свести двойную разметку
python scripts/05_train_compare.py     # -> results/
```

Окружение: Python 3.11, `pip install -r requirements.txt`.

## Результаты

315 размеченных кварталов, 7 классов, F1-macro (кросс-валидация 5 × 5):

| Метод | F1-macro |
|---|---|
| Пороговые экспертные правила | 0,461 ± 0,079 |
| Логистическая регрессия | 0,580 ± 0,090 |
| Градиентный бустинг | 0,592 ± 0,066 |

Модели значимо точнее правил (p = 0,0005 для бустинга), между собой не различаются.
Согласованность двух разметчиков: каппа Коэна 0,69. Подробно — `docs/RESULTS.md`,
протокол — `results/protocol.md`.

## Данные, которых нет в репозитории

- `data/raw/ural-fed-district.osm.pbf` — выгрузка Geofabrik по Уральскому ФО
  (download.geofabrik.de → Russian Federation → Ural Federal District), скачана 10.11.2026.
- `data/interim/osm_ekb.gpkg`, `blocks_ekb.gpkg`, `districts_ekb.gpkg` — восстанавливаются
  скриптами 01–03. Готовый датасет лежит в `data/processed/` и пересчитывать его не нужно.
