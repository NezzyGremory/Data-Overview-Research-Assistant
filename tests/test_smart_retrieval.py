from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from app.ai.knowledge_base import DoraKnowledgeBase, KnowledgeDocumentMetadata
from app.ai.rag_pipeline import RAGPipeline
from app.ai.retrieval_text import analyze_query, stem
from app.ai.tool_calling import ToolChatResult, build_dora_tool_registry


DOCUMENTS = {
    "missing.md": (
        "Missing Values",
        "data_analysis",
        "Missing values appear when a field has no recorded observation. Imputation fills "
        "missing values with an estimate such as the median of the training split.",
    ),
    "outlier.md": (
        "Pencilan",
        "statistics",
        "Pencilan adalah nilai ekstrem yang jauh dari sebagian besar data. Pemeriksaan pencilan "
        "memakai IQR atau z-score dan tidak otomatis menghapus nilai.",
    ),
    "leakage.md": (
        "Data Leakage",
        "machine_learning",
        "Data leakage happens when training uses information unavailable at prediction time, "
        "for example scaling fitted on the full dataset before the train test split.",
    ),
    "python.md": (
        "Python Basics",
        "programming",
        "Python functions group reusable operations and return values to the caller.",
    ),
}


class TestRetrievalText(unittest.TestCase):
    def test_stemmer_collapses_indonesian_and_english_inflections(self):
        self.assertEqual(stem("pengujian"), stem("menguji"))
        self.assertEqual(stem("outliers"), "outlier")
        self.assertEqual(stem("datanya"), stem("data"))

    def test_query_analysis_drops_stopwords_and_expands_synonyms(self):
        analyzed = analyze_query("apa itu nilai kosong pada dataset?")
        labels = [concept.label for concept in analyzed.concepts]
        self.assertNotIn("apa", labels)
        self.assertNotIn("itu", labels)
        missing = next(concept for concept in analyzed.concepts if concept.label == "nilai kosong")
        self.assertIn("missing values", missing.phrases)

    def test_typo_is_corrected_against_indexed_vocabulary(self):
        analyzed = analyze_query(
            "korelsi",
            vocabulary_lookup=lambda letter: {"korelasi": 4, "kolom": 9} if letter == "k" else {},
        )
        self.assertEqual(analyzed.corrections, {"korelsi": "korelasi"})


class TestSmartKnowledgeSearch(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.kb = DoraKnowledgeBase(root / "kb")
        self.documents = {}
        for filename, (title, category, text) in DOCUMENTS.items():
            path = root / filename
            path.write_text(text, encoding="utf-8")
            document = self.kb.import_document(path, KnowledgeDocumentMetadata(title=title, category=category))
            self.documents[title] = document.document_id

    def top_title(self, query, **kwargs):
        results, _mode = self.kb.search_smart(query, **kwargs)
        return results[0].title if results else None

    def test_indonesian_question_finds_english_source(self):
        self.assertEqual(self.top_title("bagaimana menangani nilai kosong?"), "Missing Values")
        self.assertEqual(self.top_title("apa itu kebocoran data?"), "Data Leakage")

    def test_english_question_finds_indonesian_source(self):
        self.assertEqual(self.top_title("how to detect outliers"), "Pencilan")

    def test_typo_still_retrieves(self):
        self.assertEqual(self.top_title("leakge"), "Data Leakage")

    def test_irrelevant_passages_are_filtered(self):
        results, mode = self.kb.search_smart("apa itu kebocoran data?", limit=5)
        self.assertEqual(mode, "smart_lexical")
        self.assertNotIn("Python Basics", {result.title for result in results})
        self.assertEqual(self.kb.search_smart("zzzz qqqq")[0], ())

    def test_incomplete_embeddings_fall_back_to_lexical(self):
        results, mode = self.kb.search_smart(
            "pencilan",
            query_embedding=(1.0, 0.0),
            embedding_model="embed:missing",
        )
        self.assertEqual(mode, "smart_lexical_embedding_fallback")
        self.assertEqual(results[0].title, "Pencilan")

    def test_complete_embeddings_use_hybrid_mode(self):
        for title, document_id in self.documents.items():
            vector = (1.0, 0.0) if title == "Data Leakage" else (0.0, 1.0)
            chunks = self.kb.get_chunks(document_id)
            self.kb.save_embeddings(document_id, "embed:test", {chunk.chunk_index: vector for chunk in chunks})
        results, mode = self.kb.search_smart(
            "train split", query_embedding=(1.0, 0.0), embedding_model="embed:test"
        )
        self.assertEqual(mode, "smart_hybrid")
        self.assertEqual(results[0].title, "Data Leakage")


class ToolSearchLLM:
    """Fake local model that calls the DKB tool and cites what it returns."""

    def __init__(self):
        self.tool_payloads = []

    def chat_with_tools(self, messages, *, model, temperature, on_delta, on_tool_call, cancel_event, tool_registry):
        execution = tool_registry.execute("search_knowledge_base", {"query": "kebocoran data"})
        self.tool_payloads.append(execution.result)
        source_id = execution.result["sources"][0]["source_id"] if execution.result.get("sources") else "S9"
        return ToolChatResult(f"Leakage memakai info masa depan. [{source_id}]", (execution,))


class UncitedToolLLM(ToolSearchLLM):
    def chat_with_tools(self, messages, **kwargs):
        result = super().chat_with_tools(messages, **kwargs)
        return ToolChatResult("Jawaban umum tanpa kutipan.", result.executions)


class TestPipelineWithSmartRetrieval(TestSmartKnowledgeSearch):
    def test_tool_search_passages_get_source_ids_and_appear_in_response(self):
        llm = ToolSearchLLM()
        registry = build_dora_tool_registry(None, self.kb)
        pipeline = RAGPipeline(self.kb, llm, chat_model="local", tool_registry=registry)

        response = pipeline.answer("zzzz", allow_general_answers=True)

        self.assertTrue(response.grounded)
        self.assertEqual(response.retrieval_mode, "smart_lexical")
        self.assertEqual(response.sources[0].source_id, "S1")
        self.assertEqual(response.sources[0].result.title, "Data Leakage")
        self.assertEqual(response.cited_source_ids, ("S1",))
        self.assertIn("[S1]", response.answer)

    def test_tool_reuses_ids_of_prefetched_passages(self):
        llm = ToolSearchLLM()
        registry = build_dora_tool_registry(None, self.kb)
        pipeline = RAGPipeline(self.kb, llm, chat_model="local", tool_registry=registry)

        response = pipeline.answer("apa itu kebocoran data?", allow_general_answers=True)

        leakage_ids = [source.source_id for source in response.sources if source.result.title == "Data Leakage"]
        self.assertEqual(len(leakage_ids), 1)
        self.assertEqual(llm.tool_payloads[0]["sources"][0]["source_id"], leakage_ids[0])

    def test_uncited_knowledge_search_does_not_mark_answer_grounded(self):
        registry = build_dora_tool_registry(None, self.kb)
        pipeline = RAGPipeline(self.kb, UncitedToolLLM(), chat_model="local", tool_registry=registry)

        response = pipeline.answer("zzzz", allow_general_answers=True)

        self.assertFalse(response.grounded)

    def test_embedding_failure_degrades_to_lexical(self):
        class BrokenEmbeddings(ToolSearchLLM):
            def embed_texts(self, texts, *, model):
                raise RuntimeError("ollama offline")

        registry = build_dora_tool_registry(None, self.kb)
        pipeline = RAGPipeline(
            self.kb, BrokenEmbeddings(), chat_model="local", embedding_model="embed:x", tool_registry=registry
        )
        response = pipeline.answer("pencilan", allow_general_answers=True)
        self.assertEqual(response.retrieval_mode, "smart_lexical_embedding_fallback")

    def test_follow_up_question_reuses_previous_topic(self):
        query = RAGPipeline._contextualize_retrieval_query(
            "contohnya?",
            [{"role": "user", "content": "Apa itu kebocoran data?"}],
        )
        self.assertIn("kebocoran data", query)
        standalone = RAGPipeline._contextualize_retrieval_query(
            "Apa itu regresi logistik?",
            [{"role": "user", "content": "Apa itu kebocoran data?"}],
        )
        self.assertEqual(standalone, "Apa itu regresi logistik?")


if __name__ == "__main__":
    unittest.main()
