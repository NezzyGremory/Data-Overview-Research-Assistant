"""Persistent Python worker used by the Editor Analysis notebook UI.

The UI and this worker exchange one JSON object per line.

Requests (stdin):
    {"kind": "execute", "id": n, "code": "..."}
    {"kind": "interrupt"}
    {"kind": "complete", "id": "...", "code": "text before the cursor"}
    {"kind": "inspect", "id": "...", "code": "text before the cursor"}
    {"kind": "shutdown"}

Messages (stdout):
    {"kind": "ready"}
    {"kind": "stream", "id": n, "name": "stdout"|"stderr", "text": "..."}
    {"kind": "display", "id": n, "output": {...nbformat output...}}
    {"kind": "result", "id": n, "execution_count": k, "outputs": [...], "error": bool,
     "output": "...", "charts": [...], "rich_outputs": [...]}
    {"kind": "complete_reply", "id": "...", "token": "...", "matches": [...]}
    {"kind": "inspect_reply", "id": "...", "text": "..."}

``outputs`` follows the Jupyter nbformat 4 output shapes, so the UI can save
them to an ``.ipynb`` file unchanged. ``output``, ``charts`` and
``rich_outputs`` keep the older fields filled for compatibility.
"""

from __future__ import annotations

import _thread
import ast
import base64
import builtins
import contextlib
import importlib
import importlib.abc
import importlib.util
import inspect
import io
import json
import keyword
import linecache
import os
import queue
import re
import rlcompleter
import shlex
import subprocess
import sys
import threading
import time
import timeit
import traceback
import types
from pathlib import Path

_WRITE_LOCK = threading.Lock()
_MAX_IMAGES = 20
_MAX_HTML = 1_500_000
_KERNEL_FILE = os.path.abspath(__file__)


def _write_message(message: dict):
    payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with _WRITE_LOCK:
        sys.__stdout__.buffer.write(payload + b"\n")
        sys.__stdout__.buffer.flush()


class UsageError(Exception):
    """Raised for a magic command that is unknown or used incorrectly."""


# ---------------------------------------------------------------------------
# Rich representation of values
# ---------------------------------------------------------------------------
def _mime_bundle(value) -> dict:
    """Return a Jupyter-style MIME bundle for ``value``."""
    data: dict = {}
    try:
        from matplotlib.figure import Figure
    except Exception:  # pragma: no cover - matplotlib is always present in DORA
        Figure = ()
    if Figure and isinstance(value, Figure):
        image = io.BytesIO()
        value.savefig(image, format="png", dpi=100, bbox_inches="tight")
        data["image/png"] = base64.b64encode(image.getvalue()).decode("ascii")
        data["text/plain"] = f"<Figure size {int(value.get_figwidth() * 100)}x{int(value.get_figheight() * 100)} with {len(value.axes)} Axes>"
        return data

    for method, mime in (("_repr_png_", "image/png"), ("_repr_markdown_", "text/markdown")):
        renderer = getattr(value, method, None)
        if callable(renderer):
            try:
                rendered = renderer()
            except Exception:
                rendered = None
            if isinstance(rendered, (bytes, bytearray)) and mime == "image/png":
                data[mime] = base64.b64encode(bytes(rendered)).decode("ascii")
            elif isinstance(rendered, str) and rendered:
                data[mime] = rendered

    html_value = None
    renderer = getattr(value, "to_html", None)
    if callable(renderer) and not isinstance(value, type):
        for kwargs in ({"max_rows": 50, "max_cols": 20, "border": 0}, {"max_rows": 50, "border": 0}, {}):
            try:
                html_value = renderer(**kwargs)
                break
            except TypeError:
                continue
            except Exception:
                html_value = None
                break
    if not html_value:
        html_renderer = getattr(value, "_repr_html_", None)
        if callable(html_renderer) and not isinstance(value, type):
            try:
                html_value = html_renderer()
            except Exception:
                html_value = None
    if isinstance(html_value, str) and html_value and len(html_value) <= _MAX_HTML:
        data["text/html"] = html_value

    try:
        plain = repr(value)
    except Exception as error:
        plain = f"<{type(value).__name__}: repr gagal ({error})>"
    data["text/plain"] = plain
    return data


# ---------------------------------------------------------------------------
# Output capture
# ---------------------------------------------------------------------------
class _Capture:
    """Collect ordered outputs for one execution and stream them to the UI."""

    def __init__(self, request_id):
        self.request_id = request_id
        self.outputs: list[dict] = []
        self._live: list[tuple[str, str]] = []
        self._last_send = 0.0
        self._lock = threading.Lock()

    def add_stream(self, name: str, text: str):
        if not text:
            return
        with self._lock:
            last = self.outputs[-1] if self.outputs else None
            if last and last.get("output_type") == "stream" and last.get("name") == name:
                last["text"] += text
            else:
                self.outputs.append({"output_type": "stream", "name": name, "text": text})
            self._live.append((name, text))
            now = time.monotonic()
            due = now - self._last_send >= 0.1
        if due:
            self.flush_stream()

    def flush_stream(self):
        with self._lock:
            pending, self._live = self._live, []
            self._last_send = time.monotonic()
        merged: list[list[str]] = []
        for name, text in pending:
            if merged and merged[-1][0] == name:
                merged[-1][1] += text
            else:
                merged.append([name, text])
        for name, text in merged:
            _write_message({"kind": "stream", "id": self.request_id, "name": name, "text": text})

    def add_output(self, output: dict):
        self.flush_stream()
        images = sum(1 for item in self.outputs if "image/png" in (item.get("data") or {}))
        if "image/png" in (output.get("data") or {}) and images >= _MAX_IMAGES:
            return
        with self._lock:
            self.outputs.append(output)
        _write_message({"kind": "display", "id": self.request_id, "output": output})

    def add_display(self, value, output_type: str = "display_data", execution_count=None):
        output = {"output_type": output_type, "data": _mime_bundle(value), "metadata": {}}
        if output_type == "execute_result":
            output["execution_count"] = execution_count
        self.add_output(output)


class _StreamWriter(io.TextIOBase):
    def __init__(self, capture: _Capture, name: str):
        super().__init__()
        self._capture = capture
        self._name = name

    @property
    def encoding(self):
        return "utf-8"

    def writable(self):
        return True

    def isatty(self):
        return False

    def write(self, text):
        if not isinstance(text, str):
            text = str(text)
        self._capture.add_stream(self._name, text)
        return len(text)

    def flush(self):
        self._capture.flush_stream()


# ---------------------------------------------------------------------------
# IPython compatibility
# ---------------------------------------------------------------------------
def _install_ipython_shim(kernel: "_Kernel"):
    """Provide ``IPython.display`` when IPython itself is not installed.

    The shim is offered by a finder placed at the end of ``sys.meta_path``: a
    real IPython (for example one installed later with ``%pip``) always wins,
    and nothing appears in ``sys.modules`` until user code imports IPython.
    """

    class _Rich:
        def __init__(self, data=None, filename=None, url=None):
            if filename is not None and data is None:
                data = Path(filename).read_bytes() if self._binary else Path(filename).read_text(encoding="utf-8")
            self.data = data
            self.url = url

        _binary = False

    class HTML(_Rich):
        def _repr_html_(self):
            return str(self.data or "")

        def __repr__(self):
            return "<IPython.core.display.HTML object>"

    class Markdown(_Rich):
        def _repr_markdown_(self):
            return str(self.data or "")

        def __repr__(self):
            return "<IPython.core.display.Markdown object>"

    class Image(_Rich):
        _binary = True

        def _repr_png_(self):
            return self.data if isinstance(self.data, (bytes, bytearray)) else None

        def __repr__(self):
            return "<IPython.core.display.Image object>"

    def clear_output(wait=False):
        capture = kernel.capture
        if capture is not None:
            capture.flush_stream()
            capture.outputs.clear()

    def build(name: str):
        if name == "IPython":
            module = types.ModuleType("IPython")
            module.__path__ = []  # a package, so IPython.display can be imported
            module.version_info = (0, 0, 0, "dora-shim")
            module.__version__ = "0.0.0+dora-shim"
            module.get_ipython = lambda: None
            return module
        module = types.ModuleType("IPython.display")
        module.display = kernel.display
        module.HTML = HTML
        module.Markdown = Markdown
        module.Image = Image
        module.clear_output = clear_output
        return module

    class _ShimLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return build(spec.name)

        def exec_module(self, module):
            if module.__name__ == "IPython.display":
                sys.modules["IPython"].display = module

    class _ShimFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name in {"IPython", "IPython.display"}:
                return importlib.util.spec_from_loader(name, _ShimLoader(), is_package=name == "IPython")
            return None

    sys.meta_path.append(_ShimFinder())


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
_SHELL_LINE = re.compile(r"^(\s*)!(.*)$")
_LINE_MAGIC = re.compile(r"^(\s*)%(?!%)([A-Za-z_]\w*)(.*)$")
_HELP_SUFFIX = re.compile(r"^(\s*)([A-Za-z_][\w.]*)\s*(\?\??)\s*$")
_HELP_PREFIX = re.compile(r"^(\s*)(\?\??)\s*([A-Za-z_][\w.]*)\s*$")
_TRIPLE_QUOTES = re.compile(r'"""|\'\'\'')
_COLUMN_KEY = re.compile(r"([A-Za-z_][\w.]*)\[\s*(['\"])([^'\"]*)$")
_INSPECT_TOKEN = re.compile(r"([A-Za-z_][\w.]*)\s*\(?\s*$")


class _Kernel:
    def __init__(self, namespace: dict, pyplot, packages_path: Path):
        self.namespace = namespace
        self.pyplot = pyplot
        self.packages_path = packages_path
        self.execution_count = 0
        self.capture: _Capture | None = None
        self.executing = False
        self._interrupt_lock = threading.Lock()
        self._original_show = pyplot.show
        # Resolve the Agg backend now; a later lazy switch would rewrite show().
        pyplot.switch_backend("Agg")

        def show(*_args, **_kwargs):
            """Show the current figures inline in the cell output."""
            self._flush_figures()

        pyplot.show = show
        namespace["display"] = self.display
        namespace["_dora_magic"] = self._magic
        namespace["_dora_shell"] = self._shell
        namespace["_dora_help"] = self._help

    # -- display -----------------------------------------------------------
    def display(self, *values, **_kwargs):
        capture = self.capture
        for value in values:
            if value is None:
                continue
            if capture is None:
                print(repr(value))
            else:
                capture.add_display(value)

    def _flush_figures(self):
        capture = self.capture
        if capture is None:
            self.pyplot.close("all")
            return
        for number in self.pyplot.get_fignums():
            figure = self.pyplot.figure(number)
            try:
                capture.add_display(figure)
            except Exception:
                capture.add_stream("stderr", traceback.format_exc())
        self.pyplot.close("all")

    # -- interrupt ---------------------------------------------------------
    def interrupt(self):
        with self._interrupt_lock:
            if self.executing:
                _thread.interrupt_main()

    # -- source transformation ---------------------------------------------
    def transform(self, source: str) -> str:
        """Turn IPython syntax (``!cmd``, ``%magic``, ``obj?``) into Python calls."""
        lines = source.split("\n")
        first = next((index for index, line in enumerate(lines) if line.strip()), None)
        if first is not None and lines[first].lstrip().startswith("%%"):
            header = lines[first].strip()[2:]
            name, _, args = header.partition(" ")
            body = "\n".join(lines[first + 1:])
            prefix = "\n" * first
            return prefix + f"_dora_magic({('%%' + name)!r}, {args.strip()!r}, {body!r})" + "\n" * body.count("\n")

        output = []
        in_string = False
        for line in lines:
            if not in_string:
                shell = _SHELL_LINE.match(line)
                magic = _LINE_MAGIC.match(line)
                help_suffix = _HELP_SUFFIX.match(line)
                help_prefix = _HELP_PREFIX.match(line)
                if shell:
                    line = f"{shell.group(1)}_dora_shell({shell.group(2).strip()!r})"
                elif magic:
                    line = f"{magic.group(1)}_dora_magic({magic.group(2)!r}, {magic.group(3).strip()!r})"
                elif help_suffix:
                    line = f"{help_suffix.group(1)}_dora_help({help_suffix.group(2)!r}, {len(help_suffix.group(3)) > 1})"
                elif help_prefix:
                    line = f"{help_prefix.group(1)}_dora_help({help_prefix.group(3)!r}, {len(help_prefix.group(2)) > 1})"
            if len(_TRIPLE_QUOTES.findall(line)) % 2:
                in_string = not in_string
            output.append(line)
        return "\n".join(output)

    # -- execution -----------------------------------------------------------
    def execute(self, request: dict) -> dict:
        self.execution_count += 1
        count = self.execution_count
        capture = _Capture(request.get("id"))
        self.capture = capture
        source = str(request.get("code", ""))
        filename = f"<Cell In[{count}]>"
        lines = source.splitlines(keepends=True)
        linecache.cache[filename] = (len(source), None, lines, filename)
        stdout = _StreamWriter(capture, "stdout")
        stderr = _StreamWriter(capture, "stderr")
        error = False
        try:
            importlib.invalidate_caches()
            tree = ast.parse(self.transform(source), filename=filename, mode="exec")
            trailing = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            statements = tree.body[:-1] if trailing else tree.body
            body = None
            if statements:
                body = ast.Module(body=statements, type_ignores=[])
                ast.fix_missing_locations(body)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.executing = True
                try:
                    if body is not None:
                        exec(compile(body, filename, "exec"), self.namespace)
                    value = None
                    if trailing is not None:
                        expression = ast.Expression(body=trailing.value)
                        ast.fix_missing_locations(expression)
                        value = eval(compile(expression, filename, "eval"), self.namespace)
                finally:
                    with self._interrupt_lock:
                        self.executing = False
                if value is not None and not source.rstrip().endswith(";"):
                    self.namespace["_"] = value
                    self.namespace[f"_{count}"] = value
                    self._flush_figures()
                    capture.add_display(value, "execute_result", count)
            self._flush_figures()
        except BaseException as exc:  # includes KeyboardInterrupt from an interrupt
            with self._interrupt_lock:
                self.executing = False
            error = True
            capture.add_output(self._error_output(exc))
            try:
                self.pyplot.close("all")
            except Exception:
                pass
        finally:
            capture.flush_stream()
            self.capture = None
        return self._result(request.get("id"), count, capture.outputs, error)

    @staticmethod
    def _error_output(exc: BaseException) -> dict:
        tb = exc.__traceback__
        while tb is not None and os.path.abspath(tb.tb_frame.f_code.co_filename) == _KERNEL_FILE:
            tb = tb.tb_next
        text = "".join(traceback.format_exception(type(exc), exc, tb))
        return {
            "output_type": "error",
            "ename": type(exc).__name__,
            "evalue": str(exc),
            "traceback": text.rstrip("\n").split("\n"),
        }

    @staticmethod
    def _result(request_id, count: int, outputs: list[dict], error: bool) -> dict:
        text_parts, charts, rich_outputs = [], [], []
        for output in outputs:
            kind = output.get("output_type")
            if kind == "stream":
                text_parts.append(output.get("text", ""))
            elif kind == "error":
                text_parts.append("\n".join(output.get("traceback", [])) + "\n")
            else:
                data = output.get("data") or {}
                if "image/png" in data:
                    charts.append(data["image/png"])
                elif "text/html" in data:
                    rich_outputs.append({"data": {"text/plain": data.get("text/plain", ""), "text/html": data["text/html"]}, "metadata": {}})
                elif "text/plain" in data:
                    text_parts.append(str(data["text/plain"]) + "\n")
        return {
            "kind": "result",
            "id": request_id,
            "execution_count": count,
            "outputs": outputs,
            "error": error,
            "output": "".join(text_parts),
            "charts": charts[:8],
            "rich_outputs": rich_outputs,
        }

    # -- shell and magics ------------------------------------------------------
    def _run_process(self, command, shell: bool = False) -> int:
        environment = dict(os.environ)
        environment.setdefault("PYTHONUTF8", "1")
        environment.setdefault("PIP_NO_INPUT", "1")
        process = subprocess.Popen(
            command,
            shell=shell,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=os.getcwd(),
            env=environment,
            text=True,
            encoding="utf-8" if not shell else None,
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for line in process.stdout:
                sys.stdout.write(line)
            return process.wait()
        except KeyboardInterrupt:
            process.kill()
            raise

    def _pip(self, args: str):
        arguments = shlex.split(args, posix=os.name != "nt")
        if arguments and arguments[0] == "install":
            arguments = ["install", "--disable-pip-version-check", "--target", str(self.packages_path), *arguments[1:]]
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--dora-editor-pip", *arguments]
        else:
            command = [sys.executable, "-m", "pip", *arguments]
        code = self._run_process(command)
        importlib.invalidate_caches()
        if code == 0 and arguments and arguments[0] == "install":
            print("Catatan: library terpasang untuk proyek ini dan bisa langsung di-import.")
        return None

    def _shell(self, command: str):
        stripped = command.strip()
        if re.match(r"^(pip3?|python(3)?\s+-m\s+pip)\s", stripped):
            return self._pip(re.sub(r"^(pip3?|python(3)?\s+-m\s+pip)\s+", "", stripped))
        self._run_process(stripped, shell=True)
        return None

    def _timed(self, source: str, mode: str = "exec"):
        start_wall = time.perf_counter()
        start_cpu = time.process_time()
        value = None
        if mode == "eval":
            value = eval(compile(source, "<magic>", "eval"), self.namespace)
        else:
            exec(compile(source, "<magic>", "exec"), self.namespace)
        cpu = time.process_time() - start_cpu
        wall = time.perf_counter() - start_wall
        print(f"CPU times: total: {self._format_time(cpu)}\nWall time: {self._format_time(wall)}")
        return value

    @staticmethod
    def _format_time(seconds: float) -> str:
        if seconds >= 1:
            return f"{seconds:.2f} s"
        if seconds >= 1e-3:
            return f"{seconds * 1e3:.2f} ms"
        if seconds >= 1e-6:
            return f"{seconds * 1e6:.2f} µs"
        return f"{seconds * 1e9:.0f} ns"

    def _timeit(self, statement: str):
        timer = timeit.Timer(statement, globals=self.namespace)
        number, _ = timer.autorange()
        runs = timer.repeat(repeat=7, number=number)
        per_loop = [run / number for run in runs]
        mean = sum(per_loop) / len(per_loop)
        deviation = (sum((value - mean) ** 2 for value in per_loop) / len(per_loop)) ** 0.5
        print(
            f"{self._format_time(mean)} ± {self._format_time(deviation)} per loop "
            f"(mean ± std. dev. of 7 runs, {number:,} loops each)"
        )

    def _user_names(self) -> list[str]:
        hidden = {"display", "In", "Out", "exit", "quit", "get_ipython"}
        return sorted(
            name for name, value in self.namespace.items()
            if not name.startswith("_") and name not in hidden and not isinstance(value, types.ModuleType)
        )

    def _magic(self, name: str, args: str = "", body: str | None = None):
        if name.startswith("%%"):
            cell_magic = name[2:]
            if cell_magic == "time":
                return self._timed(body or "")
            if cell_magic == "timeit":
                return self._timeit(body or "pass")
            if cell_magic == "writefile":
                path = Path(args.replace("-a", "").strip().strip("'\""))
                if not str(path):
                    raise UsageError("%%writefile memerlukan nama file.")
                mode = "a" if "-a" in args.split() else "w"
                existed = path.exists()
                with path.open(mode, encoding="utf-8") as handle:
                    handle.write(body or "")
                print(("Appending to " if mode == "a" else ("Overwriting " if existed else "Writing ")) + str(path))
                return None
            if cell_magic == "html":
                self.display(_HtmlValue(body or ""))
                return None
            if cell_magic == "capture":
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    exec(compile(body or "", "<magic>", "exec"), self.namespace)
                return None
            raise UsageError(f"Cell magic `%%{cell_magic}` not found.")

        if name == "pip":
            return self._pip(args)
        if name == "time":
            try:
                compile(args, "<magic>", "eval")
            except SyntaxError:
                return self._timed(args)
            return self._timed(args, "eval")
        if name == "timeit":
            return self._timeit(args or "pass")
        if name in {"matplotlib", "config", "load_ext", "autoreload", "reload_ext"}:
            return None
        if name == "who":
            names = self._user_names()
            print("\t".join(names) if names else "Interactive namespace is empty.")
            return None
        if name == "whos":
            names = self._user_names()
            if not names:
                print("Interactive namespace is empty.")
                return None
            rows = [(item, type(self.namespace[item]).__name__, repr(self.namespace[item]).replace("\n", " ")[:60]) for item in names]
            width = max(8, max(len(row[0]) for row in rows))
            print(f"{'Variable':<{width}}   {'Type':<16}Data/Info")
            print("-" * (width + 40))
            for item, kind, info in rows:
                print(f"{item:<{width}}   {kind:<16}{info}")
            return None
        if name == "pwd":
            return os.getcwd()
        if name == "cd":
            target = os.path.expanduser(args.strip().strip("'\"") or "~")
            os.chdir(target)
            print(os.getcwd())
            return None
        if name in {"ls", "dir"}:
            return self._shell(("dir " if os.name == "nt" else "ls ") + args)
        if name == "env":
            if "=" in args:
                key, _, value = args.partition("=")
                os.environ[key.strip()] = value.strip()
                print(f"env: {key.strip()}={value.strip()}")
                return None
            if args.strip():
                return os.environ.get(args.strip())
            return dict(os.environ)
        if name == "reset":
            keep = {"__name__", "__builtins__", "df", "pd", "np", "plt", "display", "_dora_magic", "_dora_shell", "_dora_help"}
            for item in list(self.namespace):
                if item not in keep:
                    del self.namespace[item]
            print("Variabel sesi dihapus (df, pd, np, dan plt tetap tersedia).")
            return None
        if name == "run":
            path = Path(args.strip().strip("'\""))
            code = path.read_text(encoding="utf-8")
            exec(compile(code, str(path), "exec"), self.namespace)
            return None
        if name in {"lsmagic", "magic"}:
            print(
                "Line magics: %cd %env %ls %matplotlib %pip %pwd %reset %run %time %timeit %who %whos\n"
                "Cell magics: %%capture %%html %%time %%timeit %%writefile\n"
                "Shell: !perintah  ·  Bantuan: objek? atau objek??"
            )
            return None
        raise UsageError(f"Line magic function `%{name}` not found.")

    def _help(self, expression: str, detailed: bool = False):
        value = eval(expression, self.namespace)
        print(self._describe(expression, value, detailed))

    @staticmethod
    def _describe(expression: str, value, detailed: bool = False, limit: int = 4000) -> str:
        lines = []
        try:
            signature = str(inspect.signature(value))
        except (TypeError, ValueError):
            signature = ""
        lines.append(f"Signature: {expression}{signature}" if signature else f"Name:      {expression}")
        lines.append(f"Type:      {type(value).__name__}")
        if not callable(value) or isinstance(value, (int, float, str, list, dict, tuple, set)):
            text = repr(value)
            lines.append("String form: " + (text[:300] + "…" if len(text) > 300 else text))
        doc = inspect.getdoc(value)
        if doc:
            lines.append("Docstring:\n" + (doc[:limit] + "\n…" if len(doc) > limit else doc))
        if detailed:
            try:
                lines.append("Source:\n" + inspect.getsource(value))
            except (OSError, TypeError):
                pass
            try:
                lines.append(f"File:      {inspect.getfile(value)}")
            except TypeError:
                pass
        return "\n".join(lines)

    # -- completion and inspection ---------------------------------------------
    def complete(self, request: dict) -> dict:
        code = str(request.get("code", ""))[-2000:]
        line = code.split("\n")[-1]
        matches: list[str] = []
        token = ""
        column = _COLUMN_KEY.search(line)
        if column is not None:
            token = column.group(3)
            try:
                value = eval(column.group(1), self.namespace)
                keys = list(getattr(value, "columns", None) if hasattr(value, "columns") else value.keys())
            except Exception:
                keys = []
            matches = [str(key) for key in keys if str(key).startswith(token)][:200]
            return {"kind": "complete_reply", "id": request.get("id"), "token": token, "matches": matches}
        found = re.search(r"[A-Za-z_][\w.]*$", line)
        token = found.group(0) if found else ""
        if not token:
            return {"kind": "complete_reply", "id": request.get("id"), "token": "", "matches": []}
        completer = rlcompleter.Completer(self.namespace)
        seen = set()
        for state in range(400):
            try:
                candidate = completer.complete(token, state)
            except Exception:
                break
            if candidate is None:
                break
            candidate = candidate.rstrip("(")
            if candidate not in seen:
                seen.add(candidate)
                matches.append(candidate)
        if "." in token:
            # Hide private attributes unless the user typed an underscore.
            last = token.rsplit(".", 1)[1]
            if not last.startswith("_"):
                matches = [match for match in matches if not match.rsplit(".", 1)[1].startswith("_")]
        else:
            for word in keyword.kwlist:
                if word.startswith(token) and word not in seen:
                    matches.append(word)
        return {"kind": "complete_reply", "id": request.get("id"), "token": token, "matches": sorted(matches, key=lambda item: (item.lower(), item))[:300]}

    def inspect_request(self, request: dict) -> dict:
        code = str(request.get("code", ""))[-2000:]
        line = code.split("\n")[-1]
        found = _INSPECT_TOKEN.search(line)
        text = ""
        if found is not None:
            expression = found.group(1).rstrip(".")
            try:
                value = eval(expression, self.namespace)
            except Exception:
                value = None
                text = ""
            else:
                text = self._describe(expression, value, limit=1500)
        return {"kind": "inspect_reply", "id": request.get("id"), "text": text}


class _HtmlValue:
    def __init__(self, html: str):
        self.html = html

    def _repr_html_(self):
        return self.html

    def __repr__(self):
        return "<HTML>"


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("Usage: editor_notebook_kernel.py <project_site_packages> <dataset_pickle> <workdir> [app_site_packages]")

    packages_path = Path(sys.argv[1]).resolve()
    dataset_path = Path(sys.argv[2]).resolve()
    workdir = Path(sys.argv[3]).resolve()
    app_site_packages = Path(sys.argv[4]).resolve() if len(sys.argv) == 5 and sys.argv[4] else None
    packages_path.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)
    sys.path.insert(0, str(packages_path))
    if app_site_packages is not None:
        sys.path.insert(1, str(app_site_packages))
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(workdir / "matplotlib"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    dataframe = pd.read_pickle(dataset_path)
    dataframe.columns = dataframe.columns.map(str)

    namespace = {
        "__name__": "__main__",
        "__builtins__": builtins,
        "df": dataframe,
        "pd": pd,
        "np": np,
        "plt": plt,
    }
    kernel = _Kernel(namespace, plt, packages_path)
    _install_ipython_shim(kernel)

    requests: queue.Queue = queue.Queue()

    def read_requests():
        for line in sys.stdin:
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = request.get("kind")
            if kind == "interrupt":
                kernel.interrupt()
            elif kind == "complete":
                try:
                    _write_message(kernel.complete(request))
                except Exception:
                    _write_message({"kind": "complete_reply", "id": request.get("id"), "token": "", "matches": []})
            elif kind == "inspect":
                try:
                    _write_message(kernel.inspect_request(request))
                except Exception:
                    _write_message({"kind": "inspect_reply", "id": request.get("id"), "text": ""})
            else:
                requests.put(request)
        requests.put({"kind": "shutdown"})

    threading.Thread(target=read_requests, name="dora-kernel-stdin", daemon=True).start()
    _write_message({"kind": "ready"})

    while True:
        try:
            request = requests.get()
        except KeyboardInterrupt:
            # An interrupt that arrived just after a cell finished.
            continue
        if request.get("kind") == "shutdown":
            break
        if request.get("kind") != "execute":
            continue
        try:
            result = kernel.execute(request)
        except KeyboardInterrupt:
            result = kernel._result(
                request.get("id"),
                kernel.execution_count,
                [{"output_type": "error", "ename": "KeyboardInterrupt", "evalue": "", "traceback": ["KeyboardInterrupt"]}],
                True,
            )
        while True:
            try:
                _write_message(result)
                break
            except KeyboardInterrupt:
                # A late interrupt must not drop the reply the UI is waiting for.
                continue


if __name__ == "__main__":
    main()
