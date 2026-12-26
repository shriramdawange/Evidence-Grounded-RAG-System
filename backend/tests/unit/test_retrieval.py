from app.retrieval.embeddings import HashingEmbedder, pack_vector, unpack_vector
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import bm25_rank
from app.retrieval.reranker import LexicalReranker
from app.retrieval.text import has_negation, numbers, stem, tokens
from app.retrieval.vector_search import vector_rank


def test_tokens_drop_stopwords_and_stem():
    assert tokens("The approval of passwords") == ["approv", "password"]
    assert stem("approved") == stem("approval") == "approv"


def test_numbers_and_negation_helpers():
    assert numbers("Up to 1,500 USD and 12 days") == {"1500", "12"}
    assert has_negation("A doctor's note is not required")
    assert not has_negation("A doctor's note is required")


def test_hashing_embedder_is_deterministic_and_normalised():
    emb = HashingEmbedder()
    a = emb.embed_one("annual leave policy for employees")
    b = emb.embed_one("annual leave policy for employees")
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
    assert len(unpack_vector(pack_vector(a))) == emb.dim


def test_vector_rank_prefers_similar_text_and_ignores_other_models():
    emb = HashingEmbedder()
    chunks = [
        {"id": "c1", "embedding": pack_vector(emb.embed_one("password must be fourteen characters")),
         "embedding_model": emb.name},
        {"id": "c2", "embedding": pack_vector(emb.embed_one("expense claims need approval")),
         "embedding_model": emb.name},
        {"id": "c3", "embedding": pack_vector(emb.embed_one("password length rules")),
         "embedding_model": "other-model"},
    ]
    ranked = vector_rank(emb.embed_one("how long must a password be"), chunks, 5, emb.name)
    assert ranked[0][0] == "c1"
    assert all(cid != "c3" for cid, _ in ranked)


def test_bm25_rewards_exact_codes_and_names():
    chunks = [{"id": "a", "text": "Policy ZX-900 governs laptops."},
              {"id": "b", "text": "General guidance on laptops and phones."}]
    ranked = bm25_rank("What does ZX-900 govern?", chunks, 5)
    assert ranked[0][0] == "a"


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert [cid for cid, _ in fused[:2]] == ["a", "b"] or [cid for cid, _ in fused[:2]] == ["b", "a"]
    assert fused[-1][0] in {"c", "d"}


def test_lexical_reranker_orders_by_query_coverage():
    scores = LexicalReranker().score("annual leave days", [
        "The cafeteria opens at noon.",
        "Employees get 12 days of annual leave.",
    ])
    assert scores[1] > scores[0]
