import pandas as pd
import pytest

from accent_asr.wer import align_counts, bootstrap_ci, summarise, utterance_errors, wer


def test_identical_has_no_errors():
    assert align_counts("the cat sat".split(), "the cat sat".split()) == (0, 0, 0)


@pytest.mark.parametrize("hyp, expected", [
    ("the dog sat", (1, 0, 0)),          # substitution
    ("the sat", (0, 1, 0)),              # deletion
    ("the big cat sat", (0, 0, 1)),      # insertion
    ("", (0, 3, 0)),                     # nothing transcribed
])
def test_error_types(hyp, expected):
    assert align_counts("the cat sat".split(), hyp.split()) == expected


def test_utterance_wer_can_exceed_one():
    counts = utterance_errors("hi", "oh hi there you")
    assert counts["insertions"] == 3 and counts["errors"] / counts["ref_words"] == 3


def test_group_wer_is_pooled_not_averaged():
    frame = pd.DataFrame({"errors": [1, 0], "ref_words": [1, 9]})
    assert wer(frame) == pytest.approx(0.1)   # an average of rates would give 0.5


def test_summary_and_bootstrap():
    rows = []
    for speaker, accent, errs in [("a", "X", 1), ("b", "X", 2), ("c", "Y", 0), ("d", "Y", 0)]:
        for _ in range(5):
            rows.append({"speaker": speaker, "accent": accent, "ref_words": 10,
                         "substitutions": errs, "deletions": 0, "insertions": 0, "errors": errs})
    frame = pd.DataFrame(rows)
    table = summarise(frame, "accent").set_index("accent")
    assert table.loc["X", "wer"] == pytest.approx(0.15)
    assert table.loc["X", "speakers"] == 2
    ci = bootstrap_ci(frame, "accent", n_boot=200).set_index("accent")
    assert ci.loc["X", "ci_low"] <= 0.15 <= ci.loc["X", "ci_high"]
    assert ci.loc["Y", "ci_high"] == 0
