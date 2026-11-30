"""Part 1: word error rate of Whisper models by accent."""
from pathlib import Path

import pandas as pd

from .data import audio_path, eval_set, load_manifest
from .wer import bootstrap_ci, summarise, utterance_errors

ID_COLUMNS = ["corpus", "speaker", "accent", "gender", "utterance", "duration_s", "text"]


def score(rows, hypotheses, normalise):
    """One row per utterance: reference, hypothesis, normalised forms and error counts."""
    out = rows[ID_COLUMNS].copy().rename(columns={"text": "reference"})
    out["hypothesis"] = hypotheses
    out["reference_norm"] = out["reference"].map(normalise)
    out["hypothesis_norm"] = out["hypothesis"].fillna("").map(normalise)
    counts = [utterance_errors(r, h) for r, h in zip(out["reference_norm"], out["hypothesis_norm"])]
    return pd.concat([out, pd.DataFrame(counts, index=out.index)], axis=1)


def evaluate_model(model, data_dir, manifest_path, out_dir, n_sentences=100, limit=None,
                   batch_size=16, label=None):
    """Transcribe the evaluation set with one model and save per-utterance results."""
    from .text import whisper_normaliser
    from .transcribe import Transcriber

    rows = eval_set(load_manifest(manifest_path), n=n_sentences)
    if limit:
        # A small, balanced smoke test: a few clips from every speaker.
        per_speaker = max(1, limit // rows["speaker"].nunique())
        rows = rows.groupby("speaker").head(per_speaker).reset_index(drop=True)
    label = label or model
    print(f"{label}: {len(rows)} clips from {rows['speaker'].nunique()} speakers")

    transcriber = Transcriber(model, batch_size=batch_size)
    print(f"device: {transcriber.device}")
    paths = [str(audio_path(data_dir, r)) for _, r in rows.iterrows()]
    hypotheses = transcriber.transcribe(paths, durations=rows["duration_s"].to_numpy())

    results = score(rows, hypotheses, whisper_normaliser(transcriber.processor.tokenizer))
    results.insert(0, "model", label)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / f"transcripts_{label}.csv", index=False)
    print(summarise(results, "accent")[["accent", "speakers", "utterances", "wer"]]
          .sort_values("wer").to_string(index=False, float_format="%.3f"))
    return results


def summarise_models(out_dir, n_boot=2000):
    """Combine every transcripts_*.csv into accent- and speaker-level tables."""
    out_dir = Path(out_dir)
    frames = [pd.read_csv(f) for f in sorted(out_dir.glob("transcripts_*.csv"))]
    if not frames:
        raise FileNotFoundError(f"No transcripts_*.csv files in {out_dir}")
    results = pd.concat(frames, ignore_index=True)

    by_accent = []
    for model, sub in results.groupby("model", sort=False):
        table = summarise(sub, "accent").merge(
            bootstrap_ci(sub, "accent", n_boot=n_boot)[["accent", "ci_low", "ci_high"]],
            on="accent")
        us = table.loc[table["accent"] == "US English", "wer"]
        if len(us):
            table["wer_ratio_to_us"] = table["wer"] / us.iloc[0]
        table.insert(0, "model", model)
        by_accent.append(table)
    by_accent = pd.concat(by_accent, ignore_index=True)
    by_speaker = pd.concat([summarise(sub, ["accent", "gender", "speaker"]).assign(model=m)
                            for m, sub in results.groupby("model", sort=False)], ignore_index=True)

    by_accent.to_csv(out_dir / "wer_by_accent.csv", index=False)
    by_speaker.to_csv(out_dir / "wer_by_speaker.csv", index=False)
    return by_accent, by_speaker
