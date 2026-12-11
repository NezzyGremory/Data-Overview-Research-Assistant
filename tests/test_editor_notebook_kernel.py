"""Protocol tests for the Editor Analysis notebook kernel (run as a subprocess)."""

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

KERNEL = Path(__file__).resolve().parents[1] / "app" / "ui" / "editor_notebook_kernel.py"


class KernelClient:
    def __init__(self, tmp_path: Path):
        dataset = tmp_path / "data.pkl"
        pd.DataFrame({"a": [1, 2, 3], "label": ["x", "y", "x"]}).to_pickle(dataset)
        self.process = subprocess.Popen(
            [sys.executable, "-I", str(KERNEL), str(tmp_path / "pkgs"), str(dataset), str(tmp_path / "work")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        self.messages: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.next_id = 0
        assert self.wait_for(lambda message: message.get("kind") == "ready", timeout=60)

    def _read(self):
        for line in self.process.stdout:
            try:
                self.messages.put(json.loads(line))
            except json.JSONDecodeError:
                self.messages.put({"kind": "raw", "text": line.decode("utf-8", "replace")})

    def send(self, payload: dict):
        self.process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def wait_for(self, predicate, timeout=30.0):
        deadline = time.monotonic() + timeout
        seen = []
        while time.monotonic() < deadline:
            try:
                message = self.messages.get(timeout=0.2)
            except queue.Empty:
                continue
            seen.append(message)
            if predicate(message):
                return message
        raise AssertionError(f"Pesan tidak datang. Diterima: {seen}")

    def execute(self, code: str, timeout=60.0) -> tuple[dict, list[dict]]:
        self.next_id += 1
        request_id = self.next_id
        self.send({"kind": "execute", "id": request_id, "code": code})
        live = []

        def done(message):
            if message.get("id") == request_id and message.get("kind") in {"stream", "display"}:
                live.append(message)
            return message.get("kind") == "result" and message.get("id") == request_id

        return self.wait_for(done, timeout), live

    def close(self):
        try:
            self.send({"kind": "shutdown"})
            self.process.wait(timeout=10)
        except Exception:
            self.process.kill()


@pytest.fixture
def kernel(tmp_path):
    client = KernelClient(tmp_path)
    yield client
    client.close()


def _types(result):
    return [output["output_type"] for output in result["outputs"]]


def test_outputs_are_ordered_like_jupyter(kernel):
    result, live = kernel.execute("print('awal')\ndisplay(df.head(1))\nprint('akhir')\ndf.shape")
    assert not result["error"]
    assert _types(result) == ["stream", "display_data", "stream", "execute_result"]
    assert result["outputs"][0]["text"] == "awal\n"
    assert "text/html" in result["outputs"][1]["data"]
    assert result["outputs"][3]["data"]["text/plain"] == "(3, 2)"
    assert result["outputs"][3]["execution_count"] == result["execution_count"] == 1
    assert any(message["kind"] == "stream" for message in live)


def test_execution_count_is_global_and_variables_persist(kernel):
    first, _ = kernel.execute("x = 41")
    second, _ = kernel.execute("x + 1")
    assert (first["execution_count"], second["execution_count"]) == (1, 2)
    assert second["outputs"][-1]["data"]["text/plain"] == "42"


def test_semicolon_hides_the_result(kernel):
    result, _ = kernel.execute("1 + 1;")
    assert result["outputs"] == []


def test_error_output_shows_the_cell_source_line(kernel):
    result, _ = kernel.execute("a = 1\nb = undefined_name")
    assert result["error"]
    error = result["outputs"][-1]
    assert error["output_type"] == "error"
    assert error["ename"] == "NameError"
    text = "\n".join(error["traceback"])
    assert "Cell In[1]" in text and "b = undefined_name" in text
    assert "editor_notebook_kernel" not in text


def test_plot_show_is_inline_at_its_position(kernel):
    result, _ = kernel.execute("print('sebelum')\nplt.plot([1, 2])\nplt.show()\nprint('sesudah')")
    assert _types(result) == ["stream", "display_data", "stream"]
    assert "image/png" in result["outputs"][1]["data"]
    assert len(result["charts"]) == 1


def test_magics_shell_and_help(kernel):
    result, _ = kernel.execute("%time y = sum(range(1000))\ny")
    text = "".join(output.get("text", "") for output in result["outputs"])
    assert "Wall time" in text
    assert result["outputs"][-1]["data"]["text/plain"] == str(sum(range(1000)))

    result, _ = kernel.execute("!echo halo-dora")
    assert "halo-dora" in "".join(output.get("text", "") for output in result["outputs"])

    result, _ = kernel.execute("len?")
    assert "Docstring" in "".join(output.get("text", "") for output in result["outputs"])

    result, _ = kernel.execute("%%time\nz = 2\nz * 3")
    assert "Wall time" in "".join(output.get("text", "") for output in result["outputs"])

    result, _ = kernel.execute("%tidak_ada")
    assert result["error"] and result["outputs"][-1]["ename"] == "UsageError"


def test_ipython_display_shim(kernel):
    result, _ = kernel.execute("from IPython.display import display, HTML\ndisplay(HTML('<b>tebal</b>'))")
    assert not result["error"], result
    assert result["outputs"][0]["data"]["text/html"] == "<b>tebal</b>"


def test_interrupt_keeps_the_session(kernel):
    kernel.execute("nilai = 7")
    kernel.next_id += 1
    request_id = kernel.next_id
    kernel.send({"kind": "execute", "id": request_id, "code": "while True:\n    pass"})
    time.sleep(1.0)
    kernel.send({"kind": "interrupt"})
    result = kernel.wait_for(lambda m: m.get("kind") == "result" and m.get("id") == request_id, timeout=20)
    assert result["error"] and result["outputs"][-1]["ename"] == "KeyboardInterrupt"
    after, _ = kernel.execute("nilai")
    assert after["outputs"][-1]["data"]["text/plain"] == "7"


def test_completion_and_inspection(kernel):
    kernel.send({"kind": "complete", "id": "c1", "code": "df.gro"})
    reply = kernel.wait_for(lambda m: m.get("kind") == "complete_reply" and m.get("id") == "c1")
    assert "df.groupby" in reply["matches"] and reply["token"] == "df.gro"

    kernel.send({"kind": "complete", "id": "c2", "code": "df['la"})
    reply = kernel.wait_for(lambda m: m.get("kind") == "complete_reply" and m.get("id") == "c2")
    assert reply["matches"] == ["label"]

    kernel.send({"kind": "inspect", "id": "i1", "code": "pd.DataFrame("})
    reply = kernel.wait_for(lambda m: m.get("kind") == "inspect_reply" and m.get("id") == "i1")
    assert "Signature" in reply["text"] or "Docstring" in reply["text"]
