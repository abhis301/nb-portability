"""Black-box tests using synthetic notebook inputs. No notebook execution is required."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from nb_portability.cli import main


def notebook(*sources):
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"language": "python", "name": "python3", "display_name": "Python 3"}
        },
        "cells": [
            {
                "cell_type": "code",
                "metadata": {},
                "source": s,
                "id": f"cell-{i}",
                "outputs": [],
                "execution_count": None,
            }
            for i, s in enumerate(sources)
        ],
    }


class TestCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "notes.ipynb"
        self.copy = self.root / "notes.portable.ipynb"

    def add(self, name, contents=""):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(contents, encoding="utf8")
        return path

    def put(self, *source):
        self.add("notes.ipynb", json.dumps(notebook(*source)))

    def invoke(self, *args, expect=1):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = main(["--root", str(self.root), *map(str, args)])
        self.assertEqual(status, expect, err.getvalue() + out.getvalue())
        return out.getvalue() or err.getvalue()

    def report(self, *args, expect=1):
        return json.loads(self.invoke("--json", *args, expect=expect))

    def rules(self, *args, expect=1):
        return [i["rule"] for i in self.report(*args, expect=expect)["details"]]

    def test_literal_paths(self):
        self.put(
            r'pd.read_csv(r"C:\data\table.csv")',
            'read_excel(io="C:/folder/file.xlsx")',
            r'Path(r"\\host\folder\data")',
            'open("/var/data")',
            'np.loadtxt(fname="~/x.csv")',
        )
        self.assertEqual(self.rules(), ["PATH"] * 5)

    def test_nested_pathlib(self):
        self.put(
            'pd.read_csv(Path("/secret/input.csv"))', 'pd.read_excel(io=Path("/data/input.xlsx"))'
        )
        self.assertEqual(self.rules(), ["PATH", "PATH"])

    def test_pathlib_reads(self):
        self.add("data/present.txt")
        self.put(
            'from pathlib import Path\ntext = Path("notes/input.txt").read_text(encoding="utf-8")',
            'pathlib.Path("data/input.bin").read_bytes()',
            'Path("data/present.txt").read_text("utf-8")',
            'Path("data/present.txt").read_bytes()',
            'Path("/tmp/missing").read_text()',
            'Path("../outside").read_bytes()',
        )
        findings = self.report()["details"]
        self.assertEqual(
            [(f["cell"], f["line"], f["rule"]) for f in findings],
            [(1, 2, "DATA"), (2, 1, "DATA"), (5, 1, "PATH"), (6, 1, "PATH")],
        )

    def test_pathlib_reads_use_data_base_without_suggesting_edits(self):
        self.add("data/input.txt")
        self.add("notebooks/load.ipynb", json.dumps(notebook('Path("data/input.txt").read_text()')))
        findings = self.report("--preview")["details"]
        self.assertEqual([f["rule"] for f in findings], ["DATA"])
        self.assertIsNone(findings[0]["replacement"])
        self.assertEqual(self.rules("--data-base", "root", expect=0), [])

    def test_pathlib_ignores_outputs_and_computed_paths(self):
        self.put(
            'Path("out.txt").write_text("hello")',
            'Path("out.bin").write_bytes(b"x")',
            'Path("data", filename).read_bytes()',
            "Path(filename).read_text()",
            'Path("notes.txt").read_text',
            'stream.read_text("utf-8")',
        )
        self.assertEqual(self.rules(expect=0), [])

    def test_missing_data_and_present_data(self):
        self.add("data/in.csv")
        self.put(
            'pd.read_csv("data/in.csv")',
            'np.loadtxt("missing.csv")',
            'open(file="another.csv", mode="rb")',
        )
        self.assertEqual(self.rules(), ["DATA", "DATA"])

    def test_input_base(self):
        self.add("data/a.csv")
        self.add("notebooks/load.ipynb", json.dumps(notebook('open("data/a.csv")')))
        self.assertEqual(self.rules(), ["DATA"])
        self.assertEqual(self.rules("--data-base", "root", expect=0), [])

    def test_never_execute_or_install(self):
        sentinel = self.root / "should-not-exist"
        self.put(f'open({str(sentinel)!r}, "w").write("bad")', "import this_package_does_not_exist")
        self.assertEqual(self.rules(expect=0), [])
        self.assertFalse(sentinel.exists())

    def test_exclusions(self):
        self.put(
            'open("out.log","a")',
            'open("out.csv",mode="w")',
            "open(runtime_var)",
            'pd.read_csv("https://example.org/input.csv")',
            'open(f"{base}/file")',
            'print("import sklearn.grid_search")',
            '# open("/tmp/x")',
            'Path("out.csv")',
        )
        self.assertEqual(self.rules(expect=0), [])

    def test_markdown_and_magic(self):
        doc = notebook(
            ["%matplotlib inline\n", "from sklearn.cross_validation import cross_val_score\n"]
        )
        doc["cells"].insert(0, {"cell_type": "markdown", "source": 'open("/tmp/demo")'})
        self.add("notes.ipynb", json.dumps(doc))
        f = self.report()["details"][0]
        self.assertEqual((f["cell"], f["line"], f["rule"]), (2, 2, "IMPORT"))

    def test_legacy_import_forms(self):
        self.put(
            "import sklearn.grid_search as gs",
            "from sklearn import learning_curve",
            "from sklearn.model_selection import cross_val_score",
        )
        self.assertEqual(self.rules(), ["IMPORT", "IMPORT"])
        self.assertIsNone(self.report("--preview")["details"][0]["replacement"])

    def test_python2_resumes_at_next_cell(self):
        self.put('print "old"\nprint "again"', 'print("new")', 'open("input.csv")')
        self.assertEqual(self.rules(), ["PRINT", "DATA"])

    def test_syntax_and_magics_are_visible(self):
        self.put("%%bash\necho hi", "!pip list", "if (")
        self.assertEqual(self.rules(expect=2), ["SKIP"] * 3)
        self.assertEqual(self.rules("--ignore", "skip", expect=0), [])

    def test_non_python(self):
        doc = notebook("x <- 2")
        doc["metadata"] = {"language_info": {"name": "R"}}
        self.add("notes.ipynb", json.dumps(doc))
        self.assertEqual(self.rules(expect=2), ["SKIP"])

    def test_undeclared_packages(self):
        self.add("requirements.txt", "Pillow>=8\nscikit_learn[extra]\n-r base.txt\n")
        self.add("base.txt", "# example\nPyYAML==6.0\n-r requirements.txt")
        self.add("src/project_tools/__init__.py")
        self.add("helper.py")
        self.put(
            "import PIL, sklearn, os, json, helper, project_tools, pandas, yaml",
            "import pandas as pd",
        )
        data = self.report("--deps")
        self.assertEqual(data["findings"], 1)
        self.assertEqual(data["dependencies"], ["pandas", "Pillow", "PyYAML", "scikit-learn"])
        self.assertIn("pandas", data["details"][0]["message"])

    def test_manifest_selection(self):
        self.add("pyproject.toml", '[project]\ndependencies = ["numpy>=1.0"]')
        self.add("lab/ex.ipynb", json.dumps(notebook("import numpy")))
        self.assertEqual(self.rules(expect=0), [])
        self.add("lab/requirements.txt", "pandas\n")
        self.assertEqual(self.rules(), ["DEP"])
        self.assertEqual(self.rules("--requirements", self.root / "pyproject.toml", expect=0), [])

    def test_missing_manifest_only_infers(self):
        self.put("import cv2, sys, sklearn")
        self.assertEqual(
            self.report("--deps", expect=0)["dependencies"], ["opencv-python", "scikit-learn"]
        )

    def test_ignore_specific_rules(self):
        self.put('open("missing")', 'open("/absolute")', 'print "hello"')
        self.assertEqual(self.rules("--ignore", "data,PATH"), ["PRINT"])
        self.assertIn("unknown rules", self.invoke("--ignore", "TYPO", expect=2))

    def test_ambiguous_name_no_guess(self):
        self.add("a/table.csv")
        self.add("b/table.csv")
        self.put('pd.read_csv("/home/name/table.csv")')
        self.assertIsNone(self.report("--fix")["details"][0]["replacement"])
        self.assertFalse(self.copy.exists())

    def test_preview_fix_and_rescan(self):
        self.add("data/table.csv")
        doc = notebook(
            ["from sklearn.cross_validation import cross_val_score as score\n"],
            'value="λ"; pd.read_csv("/private/table.csv"); open("lost/table.csv")',
        )
        doc["cells"][0].update({"outputs": [{"text": "old results"}], "execution_count": 5})
        raw = json.dumps(doc)
        self.add("notes.ipynb", raw)
        result = self.report("--preview")
        self.assertEqual(result["findings"], 3)
        self.assertEqual(result["details"][1]["replacement"], "'data/table.csv'")
        self.assertFalse(self.copy.exists())
        fixed = self.report("--fix", expect=0)
        self.assertEqual(fixed["copies"], ["notes.portable.ipynb"])
        cells = json.loads(self.copy.read_text())["cells"]
        self.assertEqual(
            cells[0]["source"], ["from sklearn.model_selection import cross_val_score as score\n"]
        )
        self.assertEqual(cells[1]["source"].count("'data/table.csv'"), 2)
        self.assertEqual(cells[0]["outputs"], [])
        self.assertIsNone(cells[0]["execution_count"])
        self.assertEqual(self.path.read_text(), raw)

    def test_refuses_overwrite(self):
        self.put("from sklearn.grid_search import GridSearchCV")
        self.add(self.copy.name, "leave this alone")
        self.assertIn("refusing to overwrite", self.invoke("--fix", self.path, expect=2))
        self.assertEqual(self.copy.read_text(), "leave this alone")

    def test_no_source_disclosure(self):
        self.put('open("/home/private-name/secret.csv") # PRIVATE_STRING')
        for fmt in ("json", "text", "markdown"):
            out = self.invoke("--format", fmt, "--preview")
            self.assertNotIn("private-name", out)
            self.assertNotIn("PRIVATE_STRING", out)

    def test_markdown_escapes_filenames(self):
        self.add("x&y.ipynb", json.dumps(notebook('open("x")')))
        self.assertIn("x&amp;y", self.invoke("--format", "markdown"))

    def test_malformed_notebook(self):
        for obj in ({}, {"cells": ["bad"]}, notebook(25), {"cells": None}):
            self.add("notes.ipynb", json.dumps(obj))
            self.invoke(expect=2)
        self.add("notes.ipynb", "{")
        self.invoke(expect=2)

    def test_empty_and_deduplicated(self):
        self.invoke(expect=2)
        self.add(".ipynb_checkpoints/bad.ipynb", "invalid")
        self.put("pass")
        self.assertEqual(self.report(self.path, self.root, expect=0)["notebooks"], 1)

    def test_paths_outside_project(self):
        self.put('open("../../unrelated.csv")')
        self.assertEqual(self.rules(), ["PATH"])
        self.add("requirements.txt", "-r ../outside.txt")
        self.assertIn("inside the project", self.invoke(expect=2))

    def test_symlink_skipped(self):
        self.put("pass")
        try:
            (self.root / "extra.ipynb").symlink_to(self.path)
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual(self.report(expect=0)["notebooks"], 1)
        self.invoke(self.root / "extra.ipynb", expect=2)
