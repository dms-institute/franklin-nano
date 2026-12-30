import json
from pathlib import Path

import pytest
from franklin_nano import components, gds, layout

EX = Path(__file__).resolve().parents[2] / "examples/layouts"


def test_components():
    path = EX / "stripes.components.json"
    doc = json.loads(path.read_text())
    flat = components.expand(doc)
    assert flat == components.load(path)
    rects = flat["layers"][0]["rectangles"]
    assert [r["width"] for r in rects] == [20, 40, 20]
    assert rects[1]["id"] == "middle/body"
    doc["components"]["pair@1"] = {
        "source": "test",
        "license": "test",
        "shapes": [],
        "instances": doc["instances"][:2],
    }
    doc["instances"] = [dict(doc["instances"][0], ref="pair@1", scale_x=2)]
    nested = components.expand(doc)["layers"][0]["rectangles"]
    assert nested[1]["x"] == 180 and nested[1]["width"] == 80
    doc["components"]["pair@1"]["instances"] = doc["instances"]
    with pytest.raises(ValueError, match="cyclic"):
        components.expand(doc)
    doc["instances"][0]["ref"] = "missing@1"
    with pytest.raises(ValueError, match="Missing"):
        components.expand(doc)


def test_gds(tmp_path):
    pytest.importorskip("gdstk")
    src = layout.load(EX / "array.json")
    src["layers"][0]["rectangles"][0].update(x=20.01234, width=30.01234)
    path = tmp_path / "sample.gds"
    gds.export_gds(src, path)
    result = gds.import_gds(path, 200, 100)
    assert [l["name"] for l in result["layers"]] == ["GDS 1/0", "GDS 2/0"]
    for a, b in zip(src["layers"], result["layers"], strict=True):
        for f, g in zip(a["rectangles"], b["rectangles"], strict=True):
            for k, size in [("x", "width"), ("y", "height")]:
                assert abs(f[k] - g[k]) <= 0.00050001
                assert abs(f[k] + f[size] - g[k] - g[size]) <= 0.00050001
    src["layers"][0]["rectangles"][0]["width"] = 0.00001
    with pytest.raises(ValueError, match="collapses"):
        gds.export_gds(src, path)


def test_gds_rejects_triangle(tmp_path):
    gd = pytest.importorskip("gdstk")
    lib = gd.Library()
    lib.new_cell("TRI").add(gd.Polygon([(0, 0), (10, 0), (0, 10)]))
    p = tmp_path / "tri.gds"
    lib.write_gds(p)
    with pytest.raises(ValueError, match="rectangle"):
        gds.import_gds(p, 20, 20)


def test_desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("QT_QPA_PLATFORMTHEME", "none")
    monkeypatch.setenv("QT_STYLE_OVERRIDE", "Fusion")
    pytest.importorskip("PySide6.QtWidgets")
    from franklin_nano.editor import Editor, QApplication, Qt
    from PySide6.QtTest import QTest

    app = QApplication.instance() or QApplication([])
    win = Editor(layout.load(EX / "array.json"))
    win.show()
    app.processEvents()
    win.fields["grid"].setValue(5)
    viewport = win.view.viewport()
    start = win.view.mapFromScene(30, 25)
    end = win.view.mapFromScene(42, 25)
    button = Qt.MouseButton.LeftButton
    QTest.mousePress(viewport, button, pos=start)
    QTest.mouseMove(viewport, end)
    QTest.mouseRelease(viewport, button, pos=end)
    assert win.selected == "left" and win.features["left"]["x"] == 30
    win.fields["width"].setValue(41)
    win.apply()
    assert win.features["left"]["width"] == 40
    win.undo()
    assert win.features["left"]["width"] == 30
    win.layers[0].setChecked(False)
    assert not win.items["left"].isVisible() and win.selected is None
    out = tmp_path / "saved.json"
    win.save_to(out)
    reopened = layout.load(out)
    expected = layout.load(EX / "array.json")
    expected["layers"][0]["rectangles"][0]["x"] = 30
    assert reopened == expected
    win.close()


def test_external_layer_roundtrip(tmp_path):
    gd = pytest.importorskip("gdstk")
    lib = gd.Library(unit=1e-6, precision=1e-9)
    lib.new_cell("TEST").add(gd.rectangle((0, -0.05), (0.1, 0), layer=27, datatype=5))
    src = tmp_path / "source.gds"
    lib.write_gds(src)
    data = gds.import_gds(src, 200, 100)
    assert data["layers"][0]["rectangles"][0]["width"] == pytest.approx(100)
    dest = tmp_path / "out.gds"
    gds.export_gds(data, dest)
    shape = gd.read_gds(dest).cells[0].polygons[0]
    assert (shape.layer, shape.datatype) == (27, 5)
