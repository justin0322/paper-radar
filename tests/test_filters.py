from __future__ import annotations

from conftest import make_paper
from paper_radar.ingest.filters import KeywordTagger, in_target_categories

RULES = {
    "ser": ["speech emotion recognition", "emotional speech"],
    "multimodal": ["multi-modal"],
    "retrieval": ["rag"],
}


def test_case_insensitive_phrase_match():
    tagger = KeywordTagger(RULES)
    assert tagger.tag_text("A Study of Speech Emotion Recognition") == {"ser"}


def test_word_boundary_prevents_substring_hits():
    tagger = KeywordTagger(RULES)
    assert tagger.tag_text("a fragment-level model for storage") == set()
    assert tagger.tag_text("We propose a RAG pipeline.") == {"retrieval"}


def test_hyphen_and_space_are_interchangeable():
    tagger = KeywordTagger(RULES)
    assert tagger.tag_text("multi modal fusion") == {"multimodal"}
    assert tagger.tag_text("multi-modal fusion") == {"multimodal"}


def test_tag_uses_title_and_abstract():
    tagger = KeywordTagger(RULES)
    paper = make_paper(title="Unrelated title", abstract="We record emotional speech.")
    assert tagger.tag(paper) == {"ser"}


def test_empty_rules_produce_no_tags():
    assert KeywordTagger({"x": ["  "]}).tag_text("anything") == set()


def test_in_target_categories_accepts_cross_lists():
    paper = make_paper(categories=("cs.LG", "eess.AS"))
    assert in_target_categories(paper, ["eess.AS", "cs.SD", "cs.CL"])
    assert not in_target_categories(make_paper(categories=("cs.CV",)), ["cs.CL"])
