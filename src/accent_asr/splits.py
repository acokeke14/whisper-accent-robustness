"""Train / validation / test splits for Part 2 (fine-tuning on one accent).

Rules:
- Different speakers in each split (the model can't memorise a test voice).
- Training uses prompt set "a"; validation and test use "b" (no shared text).
- Test = the same 100 "b" sentences as Part 1, so results are comparable.
- Validation = 100 other "b" sentences, so validation and test share nothing.
"""
import pandas as pd

from .data import eval_sentences

TRAIN_SPEAKERS = ("PNV", "HQTV")
VAL_SPEAKER = "TLV"
TEST_SPEAKER = "THV"


def make_splits(manifest, train_speakers=TRAIN_SPEAKERS, val_speaker=VAL_SPEAKER,
                test_speaker=TEST_SPEAKER, n_val=100, seed=42):
    """Return (train, val, test) DataFrames, each a subset of the manifest's rows."""
    # The 100 Part 1 test sentence ids, e.g. "arctic_b0123".
    test_ids = set(eval_sentences(manifest))

    is_a = manifest["prompt_set"] == "a"
    is_b = manifest["prompt_set"] == "b"
    in_test_ids = manifest["utterance"].isin(test_ids)

    # Training: both training speakers, every "a" sentence they recorded.
    train = manifest[manifest["speaker"].isin(train_speakers) & is_a]

    # Test: the test speaker, Part 1's 100 sentences.
    test = manifest[(manifest["speaker"] == test_speaker) & in_test_ids]

    # Validation: the validation speaker, "b" sentences NOT in the test set,
    # then a fixed random 100 of them (keeps validation quick during training).
    val_pool = manifest[(manifest["speaker"] == val_speaker) & is_b & ~in_test_ids]
    if len(val_pool) < n_val:
        raise ValueError(f"only {len(val_pool)} validation clips available, need {n_val}")
    val = val_pool.sample(n=n_val, random_state=seed)

    # Tidy: sort and renumber rows 0, 1, 2, ...
    train, val, test = (df.sort_values(["speaker", "utterance"]).reset_index(drop=True)
                        for df in (train, val, test))

    _check(train, val, test, n_test=len(test_ids))
    return train, val, test


def _check(train, val, test, n_test):
    """Stop with an error if any fairness rule is broken."""
    assert len(train) > 0, "training split is empty"
    assert len(test) == n_test, f"test has {len(test)} clips, expected {n_test}"

    # No speaker may appear in two splits.
    tr, va, te = (set(df["speaker"]) for df in (train, val, test))
    assert not (tr & va or tr & te or va & te), "a speaker appears in more than one split"

    # No sentence may appear in both training and validation/test.
    train_text = set(train["utterance"])
    assert not train_text & set(val["utterance"]), "train and val share sentences"
    assert not train_text & set(test["utterance"]), "train and test share sentences"
    assert not set(val["utterance"]) & set(test["utterance"]), "val and test share sentences"