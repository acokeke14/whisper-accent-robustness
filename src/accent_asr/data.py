"""The manifest and the fixed evaluation set."""
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_PROMPT_SET = "b"        # Part 2 trains on "a" sentences, so everything is tested on "b"
EVAL_SENTENCES = 100
EVAL_SEED = 42


def load_manifest(path):
    manifest = pd.read_csv(path, dtype={"prompt_set": str})
    manifest["path"] = manifest["path"].astype(str)
    return manifest


def eval_sentences(manifest, n=EVAL_SENTENCES, prompt_set=EVAL_PROMPT_SET, seed=EVAL_SEED,
                   speakers=None):
    """The same n sentence IDs for every speaker, drawn from those all speakers recorded."""
    pool = manifest[manifest["prompt_set"] == prompt_set]
    if speakers is not None:
        pool = pool[pool["speaker"].isin(speakers)]
    per_speaker = pool.groupby("speaker")["utterance"].apply(set)
    shared = sorted(set.intersection(*per_speaker))
    if len(shared) < n:
        raise ValueError(f"Only {len(shared)} '{prompt_set}' sentences are shared by all speakers")
    rng = np.random.default_rng(seed)
    return sorted(str(u) for u in rng.choice(shared, size=n, replace=False))


def eval_set(manifest, n=EVAL_SENTENCES, speakers=None):
    """Manifest rows for the evaluation set: every speaker x the shared sentences."""
    sentences = set(eval_sentences(manifest, n=n, speakers=speakers))
    rows = manifest[manifest["utterance"].isin(sentences)]
    if speakers is not None:
        rows = rows[rows["speaker"].isin(speakers)]
    return rows.sort_values(["corpus", "speaker", "utterance"]).reset_index(drop=True)


def audio_path(data_dir, row):
    return Path(data_dir) / row["path"]
