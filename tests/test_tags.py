import pandas as pd

from anime_recsys.data.tags import build_taxonomy, canonical, parse_list


def test_canonical_merges_spelling_variants():
    variants = ["Sci-Fi", "sci fi", "Science Fiction", "science-fiction", "SCI_FI"]
    assert {canonical(v) for v in variants} == {"science fiction"}


def test_parse_list_handles_python_literal_and_csv():
    assert parse_list("['Action', 'Drama']") == ["Action", "Drama"]
    assert parse_list("Action, Drama") == ["Action", "Drama"]
    assert parse_list(float("nan")) == []


def test_taxonomy_prunes_by_document_frequency_and_keeps_max_weight():
    n = 20
    mal = pd.DataFrame(
        {
            "animeID": range(n),
            # "common" is on every title -> uninformative; "rare" on one title -> noise
            "genres": [["Common", "Drama"] if i < 10 else ["Common"] for i in range(n)],
            "genres_detailed": [["sci fi"] if i < 10 else (["rare"] if i == 15 else [])
                                for i in range(n)],
        }
    )
    anilist = pd.DataFrame(
        {"anime_id": [0], "tag": ["Science-Fiction"], "rank": [90], "is_spoiler": [False]}
    )
    tax = build_taxonomy(mal, anilist, min_titles=3, max_title_share=0.6)
    assert set(tax["tag"]) == {"drama", "science fiction"}
    w = tax.set_index(["anime_id", "tag"])["weight"]
    assert w[(0, "science fiction")] == 0.9    # AniList rank wins over MAL detailed 0.5
    assert w[(1, "science fiction")] == 0.5
