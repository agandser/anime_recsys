import numpy as np
import pandas as pd

from anime_recsys.data.catalog import franchise_components


def test_franchise_groups_story_relations_but_not_cameos():
    ids = np.array([1, 2, 3, 4, 5])
    rel = pd.DataFrame(
        {
            "anime_id": [1, 2, 3, 4],
            "related_anime_id": [2, 3, 4, 5],
            "relation": ["SEQUEL", "SIDE_STORY", "CHARACTER", "PREQUEL"],
        }
    )
    fr = franchise_components(ids, rel).set_index("anime_id")["franchise_id"]
    assert fr[1] == fr[2] == fr[3]       # sequel + side story chain
    assert fr[4] == fr[5]
    assert fr[3] != fr[4]                # a cameo does not merge franchises


def test_crossover_does_not_merge_two_franchises():
    # 1 = Conan, 2 = Lupin, 3 = "Lupin vs Conan", 4 = its movie sequel
    ids = np.array([1, 2, 3, 4])
    rel = pd.DataFrame(
        {
            "anime_id": [3, 3, 1, 2, 3, 4],
            "related_anime_id": [1, 2, 3, 3, 4, 3],
            "relation": ["PARENT", "PARENT", "SIDE_STORY", "SIDE_STORY", "SEQUEL", "PREQUEL"],
        }
    )
    fr = franchise_components(ids, rel).set_index("anime_id")["franchise_id"]
    assert fr[1] != fr[2]
    assert fr[3] == fr[4]


def test_attach_orphans_by_title_prefix_with_guards():
    import pandas as pd

    from anime_recsys.data.catalog import attach_orphans

    cat = pd.DataFrame({
        "anime_id": [1, 2, 3, 4, 5, 6],
        "title": ["Bastard!! Heavy Metal, Dark Fantasy",
                  "Bastard!! Heavy Metal, Dark Fantasy Part 2", "Monster", "Monster Musume",
                  "Naruto", "Naruto Movie 3"],
        "title_english": [None] * 6, "alternative_title": [None] * 6,
        "anilist_id": [10.0, None, 30.0, None, 50.0, None],
    })
    fr = pd.DataFrame({"anime_id": cat["anime_id"], "franchise_id": [0, 1, 2, 3, 4, 5]})
    out = attach_orphans(cat, fr).set_index("anime_id")["franchise_id"]
    assert out[2] == 0          # 2+ word base: attached
    assert out[4] == 3          # one-word base without a part word: left alone
    assert out[6] == 4          # one-word base + "movie": attached
