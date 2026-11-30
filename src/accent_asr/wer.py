"""Word error rate with a substitution / deletion / insertion breakdown.

WER = (S + D + I) / N, where N is the number of words in the reference.
Errors are always summed before dividing, so a group's WER weights each
utterance by its length rather than averaging per-utterance rates.
"""
import numpy as np
import pandas as pd


def align_counts(reference, hypothesis):
    """Minimum-edit alignment between two word lists -> (substitutions, deletions, insertions)."""
    n, m = len(reference), len(hypothesis)
    # cost[i][j] = (edits, S, D, I) for reference[:i] vs hypothesis[:j]
    cost = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = (0, 0, 0, 0)
    for i in range(1, n + 1):
        cost[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        cost[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
                continue
            e, s, d, ins = cost[i - 1][j - 1]
            options = [(e + 1, s + 1, d, ins)]                    # substitution
            e, s, d, ins = cost[i - 1][j]
            options.append((e + 1, s, d + 1, ins))                # deletion
            e, s, d, ins = cost[i][j - 1]
            options.append((e + 1, s, d, ins + 1))                # insertion
            cost[i][j] = min(options)
    _, s, d, ins = cost[n][m]
    return s, d, ins


def utterance_errors(reference, hypothesis):
    """Error counts for one normalised reference/hypothesis pair."""
    ref, hyp = reference.split(), hypothesis.split()
    s, d, i = align_counts(ref, hyp)
    return {"ref_words": len(ref), "substitutions": s, "deletions": d, "insertions": i,
            "errors": s + d + i}


def wer(frame):
    """Pooled WER of a set of utterances (total errors / total reference words)."""
    return frame["errors"].sum() / frame["ref_words"].sum()


def summarise(frame, by):
    """WER and its S/D/I parts per group."""
    grouped = frame.groupby(by)
    out = grouped[["ref_words", "substitutions", "deletions", "insertions", "errors"]].sum()
    out["utterances"] = grouped.size()
    out["speakers"] = grouped["speaker"].nunique()
    for part in ["substitutions", "deletions", "insertions"]:
        out[f"{part[:3]}_rate"] = out[part] / out["ref_words"]
    out["wer"] = out["errors"] / out["ref_words"]
    return out.reset_index()


def bootstrap_ci(frame, group_col, n_boot=2000, seed=0, level=0.95):
    """Two-level bootstrap CI for each group's WER.

    Speakers are resampled within each group, then utterances within each
    sampled speaker. With only a few speakers per accent, ignoring the
    speaker level would make the intervals far too narrow.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for group, sub in frame.groupby(group_col):
        speakers = {s: (g["errors"].to_numpy(), g["ref_words"].to_numpy())
                    for s, g in sub.groupby("speaker")}
        names = list(speakers)
        estimates = np.empty(n_boot)
        for b in range(n_boot):
            errors = words = 0
            for s in rng.choice(names, size=len(names), replace=True):
                e, w = speakers[s]
                idx = rng.integers(0, len(e), size=len(e))
                errors += e[idx].sum()
                words += w[idx].sum()
            estimates[b] = errors / words
        alpha = (1 - level) / 2
        rows.append({group_col: group, "wer": wer(sub),
                     "ci_low": np.quantile(estimates, alpha),
                     "ci_high": np.quantile(estimates, 1 - alpha)})
    return pd.DataFrame(rows)
