import pandas as pd
import pytest

from accent_asr.data import eval_sentences
from accent_asr.splits import make_splits


def fake_manifest():
    """4 speakers; each reads 10 'a' sentences and 250 'b' sentences."""
    rows = []
    for speaker in ["PNV", "HQTV", "TLV", "THV"]:
        for prompt_set, n in [("a", 10), ("b", 250)]:
            for i in range(1, n + 1):
                rows.append({"corpus": "l2arctic", "speaker": speaker, "accent": "Vietnamese",
                             "utterance": f"arctic_{prompt_set}{i:04d}", "prompt_set": prompt_set,
                             "duration_s": 3.0})
    return pd.DataFrame(rows)


def test_split_sizes_and_speakers():
    train, val, test = make_splits(fake_manifest())
    assert len(train) == 20                      # 2 speakers x 10 "a" sentences
    assert len(val) == 100 and len(test) == 100
    assert set(train["speaker"]) == {"PNV", "HQTV"}
    assert set(val["speaker"]) == {"TLV"}
    assert set(test["speaker"]) == {"THV"}


def test_test_set_matches_part1_and_val_is_separate():
    m = fake_manifest()
    _, val, test = make_splits(m)
    assert set(test["utterance"]) == set(eval_sentences(m))   # same sentences as Part 1
    assert not set(val["utterance"]) & set(test["utterance"])


def test_validation_is_reproducible():
    _, val1, _ = make_splits(fake_manifest())
    _, val2, _ = make_splits(fake_manifest())
    assert val1["utterance"].tolist() == val2["utterance"].tolist()


def test_too_few_validation_clips_raises():
    with pytest.raises(ValueError):
        make_splits(fake_manifest(), n_val=200)  # only 150 "b" clips are left after the test 100