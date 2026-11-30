import pandas as pd
import pytest

from accent_asr.data import eval_sentences, eval_set
from accent_asr.evaluate import score
from accent_asr.text import basic_normalise


def manifest():
    rows = []
    for speaker, accent in [("S1", "US English"), ("S2", "Arabic"), ("S3", "Arabic")]:
        for n in range(1, 11):
            if speaker == "S3" and n == 10:
                continue          # S3 missed one sentence
            for ps in "ab":
                rows.append({"corpus": "c", "speaker": speaker, "accent": accent, "gender": "F",
                             "utterance": f"arctic_{ps}{n:04d}", "prompt_set": ps,
                             "duration_s": 1.0, "path": f"{speaker}/{ps}{n}.flac",
                             "text": f"Sentence {n}."})
    return pd.DataFrame(rows)


def test_same_b_sentences_for_every_speaker():
    chosen = eval_sentences(manifest(), n=5)
    assert len(chosen) == 5 and all(u.startswith("arctic_b") for u in chosen)
    assert "arctic_b0010" not in chosen      # not recorded by every speaker
    rows = eval_set(manifest(), n=5)
    assert rows.groupby("speaker")["utterance"].apply(frozenset).nunique() == 1


def test_too_few_shared_sentences_is_an_error():
    with pytest.raises(ValueError):
        eval_sentences(manifest(), n=50)


def test_score_normalises_both_sides():
    rows = eval_set(manifest(), n=2)
    hyps = [r["text"].upper() for _, r in rows.iterrows()]      # same words, different case
    out = score(rows, hyps, basic_normalise)
    assert out["errors"].sum() == 0
    assert (out["reference_norm"] == out["hypothesis_norm"]).all()
