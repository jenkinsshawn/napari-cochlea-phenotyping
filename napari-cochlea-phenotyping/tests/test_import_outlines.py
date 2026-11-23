"""Import-outlines command for hair cells from another tool (no Qt needed)."""
import pytest

from napari_cochlea_phenotyping._run import import_outlines_command


def _scripts(tmp_path):
    sc = tmp_path / "scripts"; sc.mkdir(); (sc / "import_outlines.py").write_text("", encoding="utf-8")
    return sc


def test_import_command_table(tmp_path):
    sc = _scripts(tmp_path)
    t = tmp_path / "cells.csv"; t.write_text("field,cell,x,y,row\n", encoding="utf-8")
    g = tmp_path / "groups.csv"; g.write_text("mouse,group\nA1,WT\n", encoding="utf-8")
    argv, env = import_outlines_command(str(t), str(tmp_path / "out"), 0.108, str(g), "WT", scripts_folder=str(sc), python="py")
    assert argv == ["py", str(sc / "import_outlines.py"), "--table", str(t), "--pixel-um", "0.108", "--out", str(tmp_path / "out"),
                    "--groups", str(g), "--control", "WT"]
    assert env["PYTHONPATH"] == ""


def test_import_command_labels_need_rows(tmp_path):
    sc = _scripts(tmp_path)
    lab = tmp_path / "labels"; lab.mkdir()
    with pytest.raises(FileNotFoundError):
        import_outlines_command(str(lab), str(tmp_path / "out"), 0.108, scripts_folder=str(sc), python="py")
    rows = tmp_path / "rows.csv"; rows.write_text("field,cell,row\n", encoding="utf-8")
    argv, _ = import_outlines_command(str(lab), str(tmp_path / "out"), 0.108, rows_csv=str(rows), scripts_folder=str(sc), python="py")
    assert argv[2:6] == ["--labels", str(lab), "--rows", str(rows)]


def test_import_command_bad_pixel_size(tmp_path):
    sc = _scripts(tmp_path)
    t = tmp_path / "cells.csv"; t.write_text("field,cell,x,y,row\n", encoding="utf-8")
    with pytest.raises(ValueError):
        import_outlines_command(str(t), str(tmp_path / "out"), 0.0, scripts_folder=str(sc), python="py")
