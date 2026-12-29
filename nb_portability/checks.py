"""Cell checks. Analyze syntax trees only, without importing any notebook modules."""

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from .project import normalize, under

OLD_MODULES = {"sklearn.cross_validation", "sklearn.grid_search", "sklearn.learning_curve"}
NEW_MODULE = "sklearn.model_selection"
READERS = {
    "open",
    "read_csv",
    "read_excel",
    "read_json",
    "read_parquet",
    "read_table",
    "read_pickle",
    "read_feather",
    "read_fwf",
    "read_html",
    "read_xml",
    "read_orc",
    "loadtxt",
    "genfromtxt",
    "imread",
    "read_sas",
    "read_stata",
    "read_hdf",
}
CONSTRUCTORS = {"Path", "PosixPath", "WindowsPath"}
PATH_KEYS = {"file", "filepath_or_buffer", "path", "path_or_buf", "io", "fname", "filename"}
RULES = {"PATH", "DATA", "IMPORT", "PRINT", "DEP", "SKIP"}
MAGIC = re.compile(r"(?m)^([ \t]*)%(?:matplotlib|load_ext|autoreload)\b[^\n]*")


@dataclass(frozen=True)
class Edit:
    # AST columns are offsets in UTF-8 bytes, not character indexes.
    start: int
    end: int
    replacement: str


@dataclass(frozen=True)
class Finding:
    cell: int
    line: int
    rule: str
    message: str
    edit: Edit | None = None


def call_name(call):
    return getattr(call.func, "id", None) or getattr(call.func, "attr", None)


def path_argument(call):
    if call.args:
        return call.args[0]
    return next((a.value for a in call.keywords if a.arg in PATH_KEYS), None)


def literal_argument(call):
    if call_name(call) == "open":
        mode = (
            call.args[1]
            if len(call.args) > 1
            else next((a.value for a in call.keywords if a.arg == "mode"), None)
        )
        if mode is not None and (
            not isinstance(mode, ast.Constant) or not str(mode.value).startswith("r")
        ):
            return None
    arg = path_argument(call)
    if isinstance(arg, ast.Call) and call_name(arg) in CONSTRUCTORS and len(arg.args) == 1:
        arg = arg.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg
    return None


def path_finding(call, number, path, project, fixes, *, path_read=False):
    name = call_name(call)
    if name not in READERS | CONSTRUCTORS:
        return None
    arg = literal_argument(call)
    if not arg:
        return None
    raw = arg.value
    if not raw or any(c in raw for c in "\n\r\0") or "://" in raw:
        return None
    posix, windows = PurePosixPath(raw), PureWindowsPath(raw)
    absolute = posix.is_absolute() or windows.is_absolute()
    if absolute or raw.startswith(("~/", "~\\")):
        rule = "PATH"
        msg = "This path is tied to one machine. Use a project-relative path."
    elif name in CONSTRUCTORS and not path_read:
        return None
    else:
        candidate = under(project.root, project.base(path) / raw)
        if candidate is None:
            return Finding(number, arg.lineno, "PATH", "Input points outside the project root.")
        if candidate.exists():
            return None
        rule = "DATA"
        msg = "Input not found. Check the working directory or document how to obtain the file."
    edit = None
    # Only suggest a replacement for a read, never for a standalone path or output.
    if fixes and name in READERS and arg.lineno == arg.end_lineno:
        replacement = project.suggestion(windows.name, path)
        if replacement is not None:
            edit = Edit(arg.col_offset, arg.end_col_offset, repr(replacement))
    return Finding(number, arg.lineno, rule, msg, edit)


def import_finding(node, number, lines, fixes):
    if isinstance(node, ast.ImportFrom):
        if node.level:
            return None
        names = {node.module}
        if node.module == "sklearn":
            names.update("sklearn." + a.name for a in node.names)
    else:
        names = {a.name for a in node.names}
    old = sorted(names & OLD_MODULES)
    if not old:
        return None
    edit = None
    # Restrict automatic edits to direct from-imports, preserving names and aliases.
    if fixes and isinstance(node, ast.ImportFrom) and node.module in OLD_MODULES:
        raw = lines[node.lineno - 1].encode()
        match = re.match(rb"from[ \t]+([.\w]+)[ \t]+import\b", raw[node.col_offset :])
        if match and match[1].decode() == node.module:
            edit = Edit(
                node.col_offset + match.start(1), node.col_offset + match.end(1), NEW_MODULE
            )
    return Finding(
        number,
        node.lineno,
        "IMPORT",
        f"Replace {', '.join(old)} with {NEW_MODULE}. Check the API.",
        edit,
    )


def imported(node):
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    if node.level or not node.module:
        return []
    return [node.module.split(".")[0]]


def parse(source, number):
    if source.lstrip().startswith("%%"):
        return None, Finding(number, 1, "SKIP", "Review this cell magic manually.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return ast.parse(MAGIC.sub(r"\1pass", source)), None
    except SyntaxError as exc:
        if "Missing parentheses in call to 'print'" in exc.msg:
            return None, Finding(
                number,
                exc.lineno or 1,
                "PRINT",
                "Use print(...) in Python 3, then rescan this cell.",
            )
        return None, Finding(
            number,
            exc.lineno or 1,
            "SKIP",
            "Unparsed cell. Check Python syntax or IPython directives.",
        )
    except (ValueError, RecursionError):
        return None, Finding(number, 1, "SKIP", "Python could not parse this cell.")


def scan(notebook, path, project, *, fixes=False, ignore=frozenset()):
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("expected a notebook with a cells array")
    metadata = notebook.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("invalid notebook metadata")
    for key, field in (("language_info", "name"), ("kernelspec", "language")):
        info = metadata.get(key)
        lang = info.get(field) if isinstance(info, dict) else None
        if lang:
            if not str(lang).lower().startswith("python"):
                if "SKIP" in ignore:
                    return [], []
                return [Finding(0, 0, "SKIP", "Non-Python notebook. Review separately.")], []
            break

    declared = project.declared(path) if "DEP" not in ignore else None
    results = []
    dependencies = {}
    for n, cell in enumerate(notebook["cells"], 1):
        if not isinstance(cell, dict) or "cell_type" not in cell:
            raise ValueError(f"invalid cell {n}")
        if cell["cell_type"] != "code":
            continue
        src = cell.get("source")
        if isinstance(src, list) and all(isinstance(line, str) for line in src):
            src = "".join(src)
        if not isinstance(src, str):
            raise ValueError(f"invalid source in cell {n}")
        tree, warning = parse(src, n)
        if warning:
            results.append(warning)
            continue
        lines = src.split("\n")
        # An inner Path in read_csv(Path(...)) belongs to that single read.
        nested = {
            inner
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and call_name(call) in READERS
            and isinstance((inner := path_argument(call)), ast.Call)
            and call_name(inner) in CONSTRUCTORS
            and len(inner.args) == 1
        }
        # The path is the receiver. The first argument of read_text() is an encoding.
        path_reads = {
            receiver
            for call in ast.walk(tree)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr in {"read_text", "read_bytes"}
            and isinstance((receiver := call.func.value), ast.Call)
            and call_name(receiver) in CONSTRUCTORS
            and len(receiver.args) == 1
            and isinstance(receiver.args[0], ast.Constant)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node not in nested:
                issue = path_finding(node, n, path, project, fixes, path_read=node in path_reads)
                if issue:
                    results.append(issue)
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                issue = import_finding(node, n, lines, fixes)
                if issue:
                    results.append(issue)
                for name in imported(node):
                    pkg = project.distribution(name, path)
                    if pkg and normalize(pkg) not in dependencies:
                        dependencies[normalize(pkg)] = pkg
                        if declared is not None and normalize(pkg) not in declared:
                            results.append(
                                Finding(
                                    n,
                                    node.lineno,
                                    "DEP",
                                    f"Check dependency '{pkg}'. It is not declared.",
                                )
                            )
    return (
        sorted(
            (f for f in results if f.rule not in ignore), key=lambda f: (f.cell, f.line, f.rule)
        ),
        sorted(dependencies.values(), key=str.lower),
    )
