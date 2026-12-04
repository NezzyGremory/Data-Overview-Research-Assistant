"""Ringkasan dataset Tanya DORA: perhitungan deterministik, tool agent, dan tombol cepat."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QStackedWidget

from app.ai.conversation_store import ConversationStore
from app.ai.dataset_summary import describe_column, format_summary_text, summarize_dataframe
from app.ai.knowledge_base import DoraKnowledgeBase
from app.ai.model_versioning import ModelVersionStore
from app.ai.rag_pipeline import RAGPipeline
from app.ai.tool_calling import DoraToolRegistry, ToolChatResult, build_dora_tool_registry
from app.ui.tanya_dora_page import (
    LOCAL_SUMMARY_MODEL,
    NO_DATASET_ANSWER,
    SUMMARY_REQUEST_TEXT,
    TanyaDoraPage,
)


def sample_frame(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "customer_id": np.arange(rows),
            "umur": rng.integers(18, 70, rows).astype(float),
            "pendapatan": np.r_[rng.normal(8_000_000, 900_000, rows - 8), [90_000_000] * 8],
            "kota": rng.choice(["Jakarta", "Bandung", "Surabaya"], rows),
            "tanggal_daftar": pd.date_range("2024-01-01", periods=rows, freq="D").astype(str),
            "status_aktif": rng.choice([True, False], rows),
            "churn": rng.choice(["ya", "tidak"], rows, p=[0.25, 0.75]),
        }
    )
    frame["pendapatan_bersih"] = frame["pendapatan"] * 0.9
    frame.loc[: rows // 2, "umur"] = np.nan
    return pd.concat([frame, frame.head(3)], ignore_index=True)


class TestDatasetSummary(unittest.TestCase):
    def test_summary_reports_shape_quality_types_and_findings(self):
        summary = summarize_dataframe(sample_frame(), "pelanggan.csv")

        self.assertEqual((summary["rows"], summary["columns"]), (403, 8))
        self.assertFalse(summary["sampled"])
        self.assertEqual(summary["duplicates"]["duplicate_rows"], 3)
        self.assertEqual(summary["missing"]["top_columns"][0]["column"], "umur")
        self.assertIn("customer_id", summary["identifier_columns"])
        self.assertEqual(summary["target_candidates"][0]["column"], "churn")
        self.assertEqual(summary["target_candidates"][0]["suggested_task"], "klasifikasi")
        self.assertEqual(summary["datetime_columns"][0]["start"], "2024-01-01")
        pair = summary["strong_correlations"][0]
        self.assertEqual(set(pair["columns"]), {"pendapatan", "pendapatan_bersih"})
        income = next(item for item in summary["numeric_columns"] if item["column"] == "pendapatan")
        self.assertGreaterEqual(income["outliers_iqr"], 8)
        self.assertTrue(summary["observations"])
        self.assertTrue(summary["suggested_next_steps"])
        # Must fit comfortably inside the tool result budget and be valid JSON.
        self.assertLess(len(json.dumps(summary, ensure_ascii=False, allow_nan=False)), 20_000)

    def test_large_tables_are_sampled(self):
        frame = pd.DataFrame({"x": np.arange(5_000), "y": np.arange(5_000) % 3})
        summary = summarize_dataframe(frame, max_rows=1_000)
        self.assertTrue(summary["sampled"])
        self.assertEqual(summary["rows"], 5_000)
        self.assertEqual(summary["summarized_rows"], 1_000)

    def test_column_details_and_unknown_column(self):
        frame = sample_frame()
        detail = describe_column(frame, "PENDAPATAN")
        self.assertTrue(detail["available"])
        self.assertEqual(detail["kind"], "numeric")
        self.assertEqual(sum(item["count"] for item in detail["histogram"]), 403)
        city = describe_column(frame, "kota")
        self.assertEqual(city["unique"], 3)
        missing = describe_column(frame, "tidak_ada")
        self.assertFalse(missing["available"])
        self.assertIn("kota", missing["columns"])

    def test_plain_text_rendering_has_all_sections_without_markdown(self):
        text = format_summary_text(summarize_dataframe(sample_frame(), "pelanggan.csv"))
        for heading in ("Gambaran umum", "Kualitas data", "Kolom penting", "Temuan", "Saran langkah berikutnya"):
            self.assertIn(heading, text)
        self.assertIn("403 baris × 8 kolom", text)
        self.assertNotIn("**", text)


class TestSummaryTools(unittest.TestCase):
    def test_registry_exposes_agent_tools_that_read_the_dataframe(self):
        frame = sample_frame()
        registry = build_dora_tool_registry(
            {"active_dataset": {"name": "pelanggan.csv"}, "analysis": {}, "dataframe": frame},
            DoraKnowledgeBase(Path(tempfile.mkdtemp()) / "kb"),
        )
        summary = registry.execute("summarize_dataset", {})
        self.assertTrue(summary.success)
        self.assertTrue(summary.provides_evidence)
        self.assertEqual(summary.result["dataset"], "pelanggan.csv")
        column = registry.execute("get_column_details", {"column": "kota"})
        self.assertTrue(column.result["available"])
        for name in ("get_outlier_analysis", "get_data_quality"):
            self.assertFalse(registry.execute(name, {}).provides_evidence)

    def test_tools_report_missing_dataset(self):
        registry = build_dora_tool_registry(None, DoraKnowledgeBase(Path(tempfile.mkdtemp()) / "kb"))
        result = registry.execute("summarize_dataset", {})
        self.assertFalse(result.provides_evidence)
        self.assertIn("Tidak ada dataset aktif", result.result["detail"])

    def test_agent_answer_is_grounded_on_summary_tool(self):
        class AgentLLM:
            def chat_with_tools(self, messages, *, tool_registry: DoraToolRegistry, **_kwargs):
                execution = tool_registry.execute("summarize_dataset", {})
                rows = execution.result["rows"]
                return ToolChatResult(f"• Dataset berisi {rows} baris.", (execution,))

        knowledge_base = DoraKnowledgeBase(Path(tempfile.mkdtemp()) / "kb")
        registry = build_dora_tool_registry(
            {"active_dataset": {"name": "x.csv"}, "analysis": {}, "dataframe": sample_frame()},
            knowledge_base,
        )
        pipeline = RAGPipeline(knowledge_base, AgentLLM(), chat_model="local", tool_registry=registry)
        response = pipeline.answer(SUMMARY_REQUEST_TEXT, allow_general_answers=True)
        self.assertTrue(response.grounded)
        self.assertIn("403 baris", response.answer)
        self.assertIn("summarize_dataset", pipeline.DEFAULT_LOCAL_CHAT_SYSTEM_PROMPT)


class TestSummarizeButton(unittest.TestCase):
    def setUp(self):
        self.application = QApplication.instance() or QApplication([])
        temporary = tempfile.TemporaryDirectory(prefix="tanya-summary-")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.context = {"active_dataset": None, "analysis": {}}
        self.host = QStackedWidget()
        self.host.resize(1200, 800)
        self.host.show()
        self.page = TanyaDoraPage(
            conversation_store=ConversationStore(root / "history"),
            knowledge_base=DoraKnowledgeBase(root / "knowledge"),
            model_version_store=ModelVersionStore(root / "models"),
            tool_context_provider=lambda: self.context,
            compact_mode=True,
            parent=self.host,
        )
        self.page.show()
        self._pump()

        def cleanup():
            self.page.shutdown()
            self.page.close()
            self.page.deleteLater()
            self.host.close()
            self.application.sendPostedEvents(None, QEvent.DeferredDelete)
            self.application.processEvents()

        self.addCleanup(cleanup)

    def _pump(self, times: int = 20):
        for _ in range(times):
            self.application.processEvents()

    def _wait_for_assistant(self, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._pump(5)
            conversation_id = self.page._active_conversation_id
            if conversation_id:
                messages = self.page.conversation_store.get_messages(conversation_id)
                if messages and messages[-1].role == "assistant" and not self.page._is_generating():
                    return messages
            time.sleep(0.02)
        self.fail("Ringkasan tidak muncul tepat waktu.")

    def test_button_is_visible_in_compact_chat(self):
        button = self.page.summarize_button
        self.assertTrue(button.isVisible())
        self.assertEqual(button.text(), "Rangkum dataset")
        self.assertTrue(button.isEnabled())

    def test_without_model_button_posts_local_summary(self):
        self.context = {
            "active_dataset": {"name": "pelanggan.csv"},
            "analysis": {},
            "dataframe": sample_frame(),
        }
        self.page.summarize_button.click()
        messages = self._wait_for_assistant()
        self.assertEqual(messages[-2].content, SUMMARY_REQUEST_TEXT)
        self.assertEqual(messages[-1].model, LOCAL_SUMMARY_MODEL)
        self.assertIn("Ringkasan dataset pelanggan.csv", messages[-1].content)
        self.assertIn("churn", messages[-1].content)
        self.assertTrue(self.page.summarize_button.isEnabled())

    def test_without_dataset_button_explains_next_step(self):
        self.page.summarize_button.click()
        messages = self._wait_for_assistant()
        self.assertEqual(messages[-1].content, NO_DATASET_ANSWER)

    def test_with_model_button_routes_through_agent_chat(self):
        sent = {}
        self.page.model_combo.addItem("qwen2.5:7b", "qwen2.5:7b")
        self.page.model_combo.setCurrentIndex(self.page.model_combo.count() - 1)

        def fake_send(*, regenerate=False):
            sent["question"] = self.page.message_input.toPlainText()
            sent["instructions"] = self.page._next_turn_instructions

        self.page._send_message = fake_send
        self.page.summarize_button.click()
        self.assertEqual(sent["question"], SUMMARY_REQUEST_TEXT)
        self.assertIn("summarize_dataset", sent["instructions"])


if __name__ == "__main__":
    unittest.main()
