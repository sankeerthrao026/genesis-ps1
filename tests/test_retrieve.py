"""Tests for hybrid retrieval, RRF, embedding cache invalidation, and BM25 fallback."""

from __future__ import annotations

import json
from pathlib import Path

from rag.ingest import DEFAULT_PDF_PATH, load_or_build_index
from rag.retrieve import DEFAULT_TOP_K, HybridRetriever, reciprocal_rank_fusion


class FakeEmbedder:
    def __init__(self, model: str = "fake-embed-1", fail: bool = False) -> None:
        self.embed_model = model
        self.fail = fail
        self.doc_calls = 0
        self.query_calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError("Embedding model unavailable")
        self.doc_calls += 1
        vecs = []
        for t in texts:
            tl = t.lower()
            vecs.append([float(tl.count("attendance") + 1), float(tl.count("credit") + 1)])
        return vecs

    def embed_query(self, query: str) -> list[float]:
        if self.fail:
            raise RuntimeError("Embedding query failed")
        self.query_calls += 1
        ql = query.lower()
        return [float(ql.count("attendance") + 1), float(ql.count("credit") + 1)]


SAMPLE_CHUNKS = [
    {"id": "c1", "section": "Attendance", "text": "Minimum attendance is 85% for promotion.", "printed_pages": [12], "pdf_pages": [11]},
    {"id": "c2", "section": "Credit Limits", "text": "Maximum credit load per semester is 30 credits.", "printed_pages": [6], "pdf_pages": [5]},
    {"id": "c3", "section": "Malpractice", "text": "Impersonation results in expulsion.", "printed_pages": [22], "pdf_pages": [21]},
]


def test_rrf_prefers_items_ranked_high_in_both() -> None:
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 2]])
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {0, 1}
    assert fused[-1][0] == 2


def test_embedding_cache_rebuilds_on_model_or_text_change(tmp_path: Path) -> None:
    retriever = HybridRetriever(SAMPLE_CHUNKS, data_dir=tmp_path)
    embedder = FakeEmbedder(model="model-v1")

    res1 = retriever.search("minimum attendance", top_k=2, backend=embedder)
    assert res1["mode"] == "hybrid"
    assert embedder.doc_calls == 1

    res2 = retriever.search("maximum credits", top_k=2, backend=embedder)
    assert res2["mode"] == "hybrid"
    assert embedder.doc_calls == 1

    embedder_v2 = FakeEmbedder(model="model-v2")
    retriever.search("minimum attendance", top_k=2, backend=embedder_v2)
    assert embedder_v2.doc_calls == 1

    changed = [dict(c) for c in SAMPLE_CHUNKS]
    changed[0]["text"] += " Updated clause."
    retriever_changed = HybridRetriever(changed, data_dir=tmp_path)
    retriever_changed.search("minimum attendance", top_k=2, backend=embedder_v2)
    assert embedder_v2.doc_calls == 2


def test_embedding_failure_falls_back_to_bm25(tmp_path: Path) -> None:
    retriever = HybridRetriever(SAMPLE_CHUNKS, data_dir=tmp_path)
    failing = FakeEmbedder(fail=True)
    outcome = retriever.search("minimum attendance", top_k=2, backend=failing)
    assert outcome["mode"] == "bm25"
    assert outcome["warning"] is not None
    assert "BM25" in outcome["warning"]
    assert outcome["results"][0]["printed_pages"] == [12]


def test_vision_transcription_rebuilds_bm25_and_embeddings(tmp_path: Path) -> None:
    chunks_before, manifest_before = load_or_build_index(
        pdf_path=DEFAULT_PDF_PATH,
        data_dir=tmp_path,
        vision_transcriber=None,
    )
    assert 16 in manifest_before["pending_vision_pages"]
    retriever_before = HybridRetriever(chunks_before, data_dir=tmp_path)
    embedder = FakeEmbedder(model="BAAI/bge-small-en-v1.5")
    res_before = retriever_before.search("VERYUNIQUEGRADEZ", top_k=3, backend=embedder)
    assert embedder.doc_calls == 1
    assert not any("VERYUNIQUEGRADEZ" in c["text"] for c in res_before["results"])

    def fake_vision(png_bytes: bytes) -> str:
        return "| Grade | Marks |\n| --- | --- |\n| VERYUNIQUEGRADEZ | 70 - 79 |"

    chunks_after, manifest_after = load_or_build_index(
        pdf_path=DEFAULT_PDF_PATH,
        data_dir=tmp_path,
        vision_transcriber=fake_vision,
    )
    assert manifest_after["pending_vision_pages"] == []

    class TokenEmbedder(FakeEmbedder):
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.doc_calls += 1
            return [[float("veryuniquegradez" in t.lower()) + 0.1, 1.0] for t in texts]

        def embed_query(self, query: str) -> list[float]:
            self.query_calls += 1
            return [float("veryuniquegradez" in query.lower()) + 0.1, 1.0]

    token_embedder = TokenEmbedder(model="BAAI/bge-small-en-v1.5")
    retriever_after = HybridRetriever(chunks_after, data_dir=tmp_path)
    bm25_hits = retriever_after.search_bm25("VERYUNIQUEGRADEZ", top_k=3)
    assert any("VERYUNIQUEGRADEZ" in c["text"] for c in bm25_hits)

    hyb_hits = retriever_after.search("VERYUNIQUEGRADEZ", top_k=3, backend=token_embedder)
    assert hyb_hits["mode"] == "hybrid"
    assert token_embedder.doc_calls == 1
    assert any("VERYUNIQUEGRADEZ" in c["text"] for c in hyb_hits["results"])


def test_embedding_cache_rebuilds_when_format_changes(tmp_path: Path) -> None:
    retriever = HybridRetriever(SAMPLE_CHUNKS, data_dir=tmp_path)
    embedder = FakeEmbedder(model="BAAI/bge-small-en-v1.5")
    retriever.search("minimum attendance", top_k=2, backend=embedder)
    assert embedder.doc_calls == 1

    meta_path = tmp_path / "embeddings_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["embed_format"] = "old-cache-format"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    retriever.search("minimum attendance", top_k=2, backend=embedder)
    assert embedder.doc_calls == 2


def test_default_top_k_is_six() -> None:
    assert DEFAULT_TOP_K == 6


def test_faq_cap_limits_to_one_in_bm25_and_hybrid(tmp_path: Path) -> None:
    chunks = [
        {"id": "f1", "section": "FAQs - Attendance", "text": "attendance rule 85% minimum attendance promotion", "printed_pages": [30], "pdf_pages": [29]},
        {"id": "f2", "section": "Frequently Asked FAQs", "text": "attendance rule 85% minimum attendance exam", "printed_pages": [31], "pdf_pages": [30]},
        {"id": "f3", "section": "FAQs General", "text": "attendance rule 85% minimum attendance condonation", "printed_pages": [32], "pdf_pages": [31]},
        {"id": "p1", "section": "Attendance Policy", "text": "attendance minimum 85%", "printed_pages": [12], "pdf_pages": [11]},
        {"id": "p2", "section": "Examination Eligibility", "text": "attendance criteria for exams", "printed_pages": [14], "pdf_pages": [13]},
    ]
    retriever = HybridRetriever(chunks, data_dir=tmp_path)

    bm25_results = retriever.search_bm25("attendance rule 85% minimum", top_k=3)
    bm25_faqs = [c for c in bm25_results if "faqs" in c["section"].lower()]
    assert len(bm25_results) == 3
    assert len(bm25_faqs) <= 1

    embedder = FakeEmbedder(model="faq-cap-test")
    hyb_outcome = retriever.search("attendance rule 85% minimum", top_k=3, backend=embedder)
    assert hyb_outcome["mode"] == "hybrid"
    hyb_faqs = [c for c in hyb_outcome["results"] if "faqs" in c["section"].lower()]
    assert len(hyb_outcome["results"]) == 3
    assert len(hyb_faqs) <= 1

    bm25_via_search = retriever.search("attendance rule 85% minimum", top_k=3, use_embeddings=False)
    assert bm25_via_search["mode"] == "bm25"
    bm25_via_search_faqs = [c for c in bm25_via_search["results"] if "faqs" in c["section"].lower()]
    assert len(bm25_via_search["results"]) == 3
    assert len(bm25_via_search_faqs) <= 1


def test_faq_cap_backfills_only_when_insufficient_non_faqs(tmp_path: Path) -> None:
    chunks = [
        {"id": "f1", "section": "FAQs 1", "text": "attendance rule one", "printed_pages": [30], "pdf_pages": [29]},
        {"id": "f2", "section": "FAQs 2", "text": "attendance rule two", "printed_pages": [31], "pdf_pages": [30]},
        {"id": "p1", "section": "Attendance Policy", "text": "attendance policy", "printed_pages": [12], "pdf_pages": [11]},
    ]
    retriever = HybridRetriever(chunks, data_dir=tmp_path)
    results = retriever.search_bm25("attendance", top_k=3)
    assert len(results) == 3
    assert sum("faqs" in c["section"].lower() for c in results) == 2
