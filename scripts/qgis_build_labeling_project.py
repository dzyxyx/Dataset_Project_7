"""
Сборка проектов QGIS для разметки типологии кварталов.

  labeling.qgz         — основной разметчик: поле typology
  labeling_double.qgz  — второй разметчик: только кварталы double_label, поле typology_2,
                         первая метка скрыта

Запуск: python с PyQGIS (например, OSGeo4W Shell): python scripts/qgis_build_labeling_project.py
Проекты сохраняются в корень проекта, пути к данным — относительные
(data/processed/blocks_features.gpkg), поэтому их можно положить в корень проекта.
"""
from pathlib import Path

from qgis.core import (Qgis, QgsApplication, QgsAttributeEditorContainer,
                       QgsAttributeEditorField, QgsCategorizedSymbolRenderer,
                       QgsCoordinateReferenceSystem, QgsCoordinateTransform,
                       QgsEditFormConfig, QgsEditorWidgetSetup, QgsFillSymbol,
                       QgsPalLayerSettings, QgsProject, QgsRasterLayer,
                       QgsReferencedRectangle, QgsRendererCategory,
                       QgsTextBufferSettings, QgsTextFormat,
                       QgsVectorLayer, QgsVectorLayerSimpleLabeling)
from qgis.PyQt.QtGui import QColor, QFont

ROOT = Path(__file__).resolve().parents[1]   # корень проекта
GPKG = ROOT / "data" / "processed" / "blocks_features.gpkg"

CLASSES = [  # код, описание, цвет
    ("mkd_high", "Многоэтажная жилая (9+ эт.)", "#c0392b"),
    ("mkd_mid", "Среднеэтажная жилая (5–8 эт.)", "#e67e22"),
    ("mkd_low", "Малоэтажная многоквартирная (до 4 эт.)", "#f1c40f"),
    ("izhs", "Индивидуальная жилая (частные дома)", "#a0522d"),
    ("public", "Общественно-деловая", "#8e44ad"),
    ("industrial", "Производственная, склады, гаражи", "#7f8c8d"),
    ("green", "Рекреационная / незастроенная", "#27ae60"),
    ("excluded", "Не квартал / неоднородный (исключить)", "#2c3e50"),
]
EMPTY = "— не размечено —"
CONFIDENCE = ["высокая", "средняя", "низкая"]

ESRI = ("type=xyz&zmin=0&zmax=19&url=https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/%7Bz%7D/%7By%7D/%7Bx%7D")
OSM = "type=xyz&zmin=0&zmax=19&url=https://tile.openstreetmap.org/%7Bz%7D/%7Bx%7D/%7By%7D.png"


def value_map(values_with_desc, with_empty=True):
    items = ([{EMPTY: ""}] if with_empty else []) + [{d: v} for v, d in values_with_desc]
    return QgsEditorWidgetSetup("ValueMap", {"map": items})


def setup_fields(layer, label_field, annotator_field, editable, visible_in_table):
    fields = layer.fields()
    cfg = layer.editFormConfig()

    # выпадающие списки
    layer.setEditorWidgetSetup(fields.indexOf(label_field), value_map([(c, f"{c} — {d}") for c, d, _ in CLASSES]))
    layer.setEditorWidgetSetup(fields.indexOf("confidence"), value_map([(v, v) for v in CONFIDENCE]))
    layer.setEditorWidgetSetup(fields.indexOf("comment"),
                               QgsEditorWidgetSetup("TextEdit", {"IsMultiline": True}))

    # всё, кроме полей разметки, — только для чтения
    for i, f in enumerate(fields):
        cfg.setReadOnly(i, f.name() not in editable)

    # форма: только нужные поля, признаки не показываются
    cfg.setLayout(Qgis.AttributeFormLayout.DragAndDrop)
    root = cfg.invisibleRootContainer()
    root.clear()
    info = QgsAttributeEditorContainer("Квартал", root)
    for name in ["block_id", "district", "auto_flag"]:
        info.addChildElement(QgsAttributeEditorField(name, fields.indexOf(name), info))
    form = QgsAttributeEditorContainer("Разметка", root)
    for name in editable:
        form.addChildElement(QgsAttributeEditorField(name, fields.indexOf(name), form))
    root.addChildElement(info)
    root.addChildElement(form)
    layer.setEditFormConfig(cfg)

    # подписи полей в форме
    aliases = {"block_id": "Квартал", "district": "Район", "auto_flag": "Подсказка",
               label_field: "Типология", "confidence": "Уверенность", "comment": "Комментарий",
               annotator_field: "Разметчик"}
    for name, alias in aliases.items():
        if name not in editable and name not in ("block_id", "district", "auto_flag"):
            continue
        layer.setFieldAlias(fields.indexOf(name), alias)

    # таблица атрибутов: признаки скрыты
    tcfg = layer.attributeTableConfig()
    cols = tcfg.columns()
    for c in cols:
        c.hidden = c.name not in visible_in_table
    tcfg.setColumns(cols)
    layer.setAttributeTableConfig(tcfg)


def style(layer, label_field):
    cats = []
    empty = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#ffeb3b",
                                        "outline_width": "0.7"})
    cats.append(QgsRendererCategory("", empty, EMPTY))
    for code, desc, color in CLASSES:
        c = QColor(color)
        sym = QgsFillSymbol.createSimple({"color": f"{c.red()},{c.green()},{c.blue()},110",
                                          "outline_color": color, "outline_width": "0.6"})
        cats.append(QgsRendererCategory(code, sym, f"{code} — {desc}"))
    layer.setRenderer(QgsCategorizedSymbolRenderer(label_field, cats))

    # подписи: номер квартала, видны при крупном масштабе
    s = QgsPalLayerSettings()
    s.fieldName = "block_id"
    s.scaleVisibility = True
    s.minimumScale = 15000      # мельче 1:15 000 подписи скрываются
    s.maximumScale = 0
    fmt = QgsTextFormat()
    fmt.setFont(QFont("Arial", 8))
    fmt.setColor(QColor("white"))
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setColor(QColor("black"))
    buf.setSize(0.8)
    fmt.setBuffer(buf)
    s.setFormat(fmt)
    layer.setLabeling(QgsVectorLayerSimpleLabeling(s))
    layer.setLabelsEnabled(True)


def flags_layer(project):
    """Слой-подсказка: кварталы с auto_flag (обрезки, крупные), только для просмотра."""
    lyr = QgsVectorLayer(f"{GPKG}|layername=blocks", "Подсказки (auto_flag)", "ogr")
    lyr.setSubsetString("\"auto_flag\" <> ''")
    lyr.setReadOnly(True)
    lyr.setRenderer(QgsCategorizedSymbolRenderer("auto_flag", []))
    sym = QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "#ff00ff",
                                      "outline_width": "1.0", "outline_style": "dash"})
    from qgis.core import QgsSingleSymbolRenderer
    lyr.setRenderer(QgsSingleSymbolRenderer(sym))
    s = QgsPalLayerSettings()
    s.fieldName = "auto_flag"
    s.scaleVisibility = True
    s.minimumScale = 15000
    fmt = QgsTextFormat()
    fmt.setFont(QFont("Arial", 8))
    fmt.setColor(QColor("#ff00ff"))
    buf = QgsTextBufferSettings()
    buf.setEnabled(True)
    buf.setColor(QColor("white"))
    fmt.setBuffer(buf)
    s.setFormat(fmt)
    lyr.setLabeling(QgsVectorLayerSimpleLabeling(s))
    lyr.setLabelsEnabled(True)
    return lyr


def build(out_name, title, label_field, annotator_field, subset=None, with_flags=True, second=False):
    project = QgsProject.instance()
    project.clear()
    project.setTitle(title)
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    crs = QgsCoordinateReferenceSystem("EPSG:3857")
    project.setCrs(crs)

    sat = QgsRasterLayer(ESRI, "Спутник (ESRI World Imagery)", "wms")
    osm = QgsRasterLayer(OSM, "OpenStreetMap (улицы и подписи)", "wms")
    blocks = QgsVectorLayer(f"{GPKG}|layername=blocks", "Кварталы — разметка", "ogr")
    assert blocks.isValid(), "слой кварталов не открылся"
    if subset:
        blocks.setSubsetString(subset)

    # второй разметчик меняет только свои поля: confidence и comment принадлежат первому
    editable = [label_field, annotator_field] if second else [label_field, "confidence", "comment", annotator_field]
    visible = ["block_id", "district", "auto_flag"] + editable
    setup_fields(blocks, label_field, annotator_field, editable, visible)
    style(blocks, label_field)

    project.addMapLayer(sat, False)
    project.addMapLayer(osm, False)
    project.addMapLayer(blocks, False)
    root = project.layerTreeRoot()
    root.addLayer(blocks)
    if with_flags:
        fl = flags_layer(project)
        project.addMapLayer(fl, False)
        root.insertLayer(0, fl)
    node_osm = root.addLayer(osm)
    node_osm.setItemVisibilityChecked(False)       # по умолчанию выключен
    osm.renderer().setOpacity(0.5)
    root.addLayer(sat)

    ext = QgsCoordinateTransform(blocks.crs(), crs, project).transformBoundingBox(blocks.extent())
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(ext, crs))
    ok = project.write(str(ROOT / out_name))
    print(out_name, "сохранён" if ok else "ОШИБКА", "| кварталов:", blocks.featureCount())


def main():
    qgs = QgsApplication([], False)
    qgs.initQgis()
    build("labeling.qgz", "Разметка типологии кварталов", "typology", "annotator")
    build("labeling_double.qgz", "Двойная разметка (второй разметчик)", "typology_2", "annotator_2",
          subset='"double_label" = 1', with_flags=False, second=True)
    qgs.exitQgis()


if __name__ == "__main__":
    main()
