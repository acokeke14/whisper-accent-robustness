"""Charts and tables for the README, drawn from the committed result CSVs.

Expected layout under the results folder:
    wer_by_accent.csv, wer_by_speaker.csv          Part 1 (tiny, base, small)
    evaluation_ft/wer_by_accent.csv, wer_by_speaker.csv, transcripts_ft_*.csv   Part 2 scoring
    finetune/history_<setup>.csv                   Part 2 training histories
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# ---- look ---------------------------------------------------------------------------
INK, INK2, GRID, GREY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
BLUE = "#257de0"
MODEL_COLOURS = {"tiny": "#257de0", "base": "#f47230", "small": "#00b894"}  # validated set
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#1b64be", "#efefef", "#c62f30"])

# ---- study design -------------------------------------------------------------------
MODELS = ["tiny", "base", "small"]
PARAMS_M = {"tiny": 39, "base": 74, "small": 244}
SINGLE_SPEAKER = {"Canadian English", "Scottish English", "Indian English"}
L2 = ["Arabic", "Hindi", "Korean", "Mandarin", "Spanish", "Vietnamese"]
SETUPS = ["full", "encoder", "decoder", "lora"]
SETUP_NAMES = {"full": "Full", "encoder": "Encoder only", "decoder": "Decoder only", "lora": "LoRA"}
TEST_SPEAKER = "THV"
PART2_SPEAKERS = {"PNV", "HQTV", "TLV", "THV"}  # trained on, validated on, or tested on
LOOP_INSERTIONS = 20  # a clip with this many inserted words is treated as a repetition loop

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlelocation": "left", "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def _clean(ax, grid_axis="x"):
    """Recessive axes: no top/right frame, hairline grid behind the data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _spread(values, min_gap):
    """Nudge label positions apart so no two are closer than min_gap (keeps order)."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)
    for k in range(1, len(order)):
        prev, cur = order[k - 1], order[k]
        placed[cur] = max(placed[cur], placed[prev] + min_gap)
    return placed


def _pct(x):
    return f"{100 * x:.1f}%"


# ---- loading ------------------------------------------------------------------------
def load(results):
    r = Path(results)
    data = {
        "p1_accent": pd.read_csv(r / "wer_by_accent.csv"),
        "p1_speaker": pd.read_csv(r / "wer_by_speaker.csv"),
        "p2_accent": pd.read_csv(r / "evaluation_ft" / "wer_by_accent.csv"),
        "p2_speaker": pd.read_csv(r / "evaluation_ft" / "wer_by_speaker.csv"),
        "history": pd.concat([pd.read_csv(r / "finetune" / f"history_{s}.csv") for s in SETUPS], ignore_index=True),
    }
    transcripts = [pd.read_csv(p) for p in sorted((r / "evaluation_ft").glob("transcripts_ft_*.csv"))]
    data["p2_transcripts"] = pd.concat(transcripts, ignore_index=True) if transcripts else None
    return data


def _pooled(speaker_rows):
    """Pooled WER over a set of speaker rows: total errors / total words."""
    return speaker_rows["errors"].sum() / speaker_rows["ref_words"].sum()


def repetition_loops(data):
    """Clips where a fine-tuned model got stuck repeating words, with the group WER
    for that model and accent recomputed without the clip."""
    t = data["p2_transcripts"]
    if t is None:
        return pd.DataFrame()
    loops = t[t["insertions"] >= LOOP_INSERTIONS]
    rows = []
    for clip in loops.itertuples():
        group = t[(t["model"] == clip.model) & (t["accent"] == clip.accent)]
        rest = group[~((group["speaker"] == clip.speaker) & (group["utterance"] == clip.utterance))]
        rows.append({"model": clip.model, "accent": clip.accent, "speaker": clip.speaker,
                     "utterance": clip.utterance, "inserted_words": int(clip.insertions),
                     "group_wer": _pooled(group), "group_wer_without_clip": _pooled(rest),
                     "hypothesis_start": " ".join(str(clip.hypothesis_norm).split()[:12]) + " ..."})
    return pd.DataFrame(rows)


# ---- Part 1 -------------------------------------------------------------------------
def chart_wer_by_accent(data):
    """1. WER by accent for each model size, with 95% bootstrap intervals."""
    df = data["p1_accent"]
    order = (df[df.model == "tiny"].sort_values("wer")["accent"].tolist())  # worst at top
    fig, ax = plt.subplots(figsize=(8, 5.6))
    offsets = {"tiny": 0.22, "base": 0.0, "small": -0.22}
    for m in MODELS:
        d = df[df.model == m].set_index("accent").loc[order]
        y = np.arange(len(order)) + offsets[m]
        x = 100 * d["wer"].to_numpy()
        err = 100 * np.vstack([d["wer"] - d["ci_low"], d["ci_high"] - d["wer"]])
        ax.errorbar(x, y, xerr=err, fmt="none", ecolor=MODEL_COLOURS[m], elinewidth=1.4, capsize=0,
                    alpha=0.9)
        single = d.index.isin(SINGLE_SPEAKER)
        ax.scatter(x[~single], y[~single], s=42, color=MODEL_COLOURS[m], edgecolor="white",
                   linewidth=1.5, zorder=3, label=f"{m} ({PARAMS_M[m]}M)")
        ax.scatter(x[single], y[single], s=42, facecolor="white", edgecolor=MODEL_COLOURS[m],
                   linewidth=1.6, zorder=3)
    ax.set_yticks(range(len(order)),
                  [a + ("  (1 speaker)" if a in SINGLE_SPEAKER else "") for a in order])
    ax.set_xlabel("Word error rate (%)")
    ax.set_xlim(0, None)
    _clean(ax)
    ax.legend(loc="lower right", title="Whisper model", title_fontsize=9)
    ax.set_title("Every non-native group is transcribed worse than US English, at every size\n",
                 fontweight="bold")
    ax.text(0, 1.015, "WER on the same 100 sentences per speaker; whiskers = 95% bootstrap interval. "
            "Hollow = single speaker (illustrative only).", transform=ax.transAxes, fontsize=8.5,
            color=INK2)
    return fig


def chart_gap_vs_size(data):
    """2. Absolute WER falls for everyone; the ratio to US English rises."""
    df = data["p1_accent"]
    groups = ["US English"] + L2
    x = [PARAMS_M[m] for m in MODELS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.45})

    def draw(ax, column, groups_here, scale):
        ends = []
        for g in groups_here:
            d = df[df.accent == g].set_index("model").loc[MODELS]
            y = scale * d[column].to_numpy()
            is_us = g == "US English"
            ax.plot(x, y, color=BLUE if is_us else GREY, linewidth=2.4 if is_us else 1.6,
                    marker="o", markersize=5, markeredgecolor="white", zorder=3 if is_us else 2)
            ends.append((g, y[-1], is_us))
        ys = _spread([e[1] for e in ends], min_gap=(ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.055)
        for (g, _, is_us), yl in zip(ends, ys):
            ax.text(x[-1] * 1.12, yl, g, va="center", fontsize=9,
                    color=BLUE if is_us else INK2, fontweight="bold" if is_us else "normal")
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{m}\n{PARAMS_M[m]}M" for m in MODELS])
        ax.minorticks_off()
        ax.set_xlim(32, 300)
        _clean(ax, "y")

    left.set_ylim(0, 40)
    draw(left, "wer", groups, 100)
    left.set_ylabel("Word error rate (%)")
    left.set_title("Absolute: WER falls for every group", fontsize=11)

    right.set_ylim(0, 12)
    right.axhline(1, color=BLUE, linewidth=1.5)
    right.text(x[0], 1.35, "US English = 1×", color=BLUE, fontsize=9)
    draw(right, "wer_ratio_to_us", L2, 1)
    right.set_ylabel("WER relative to US English (×)")
    right.set_title("Relative: the gap to US English widens", fontsize=11)

    fig.suptitle("Bigger Whisper models help every group, but US English speakers most",
                 x=0.07, y=1.04, ha="left", fontweight="bold", fontsize=13)
    return fig


def chart_speaker_spread(data):
    """3. Per-speaker WER (tiny): speakers vary within an accent about as much as accents do."""
    sp = data["p1_speaker"]
    sp = sp[sp["model"] == "tiny"] if "model" in sp else sp
    acc = data["p1_accent"]
    order = acc[acc.model == "tiny"].sort_values("wer")["accent"].tolist()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, a in enumerate(order):
        d = sp[sp.accent == a]
        group_wer = acc[(acc.model == "tiny") & (acc.accent == a)]["wer"].iloc[0]
        ax.plot([100 * group_wer] * 2, [i - 0.28, i + 0.28], color=INK2, linewidth=1.6, zorder=2)
        hollow = a in SINGLE_SPEAKER
        jitter = np.linspace(-0.2, 0.2, len(d)) if len(d) > 1 else np.zeros(1)  # separate equal values
        d = d.sort_values("wer")
        ax.scatter(100 * d["wer"], i + jitter, s=46, zorder=3,
                   facecolor="white" if hollow else BLUE, edgecolor=BLUE if hollow else "white",
                   linewidth=1.5, alpha=0.95)
        for name in ("PNV", "SKA"):
            hit = d[d.speaker == name]
            if len(hit):
                ax.annotate(name, (100 * hit["wer"].iloc[0], i), xytext=(0, 11),
                            textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(order)),
                  [a + ("  (1 speaker)" if a in SINGLE_SPEAKER else "") for a in order])
    ax.set_xlabel("Word error rate (%), whisper-tiny")
    ax.set_xlim(0, None)
    _clean(ax)
    ax.set_title("Speakers within one accent differ as much as accents do\n", fontweight="bold")
    ax.text(0, 1.015, "Each dot is one speaker (100 sentences); the grey tick is the group's pooled WER.",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    return fig


# ---- Part 2 -------------------------------------------------------------------------
def _thv(data):
    sp = data["p2_speaker"]
    return sp[sp.speaker == TEST_SPEAKER].set_index("model")


def _uninvolved(data):
    """Pooled WER per model over the 27 speakers not used anywhere in Part 2."""
    sp = data["p2_speaker"]
    rest = sp[~sp.speaker.isin(PART2_SPEAKERS)]
    return rest.groupby("model").apply(_pooled, include_groups=False)


def chart_thv(data):
    """5. Main result: the unseen test speaker before and after fine-tuning."""
    thv = _thv(data)
    rows = ["tiny"] + [f"ft_{s}" for s in SETUPS] + ["small"]
    names = {"tiny": "Untouched tiny (39M)", "small": "Untouched small (244M)",
             **{f"ft_{s}": f"Fine-tuned tiny: {SETUP_NAMES[s]}" for s in SETUPS}}
    d = thv.loc[rows, "wer"].sort_values(ascending=True)  # largest at top after invert
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(d))
    colours = [GREY if m in ("tiny", "small") else BLUE for m in d.index]
    ax.barh(y, 100 * d.values, height=0.55, color=colours)
    for yi, v in zip(y, d.values):
        ax.text(100 * v + 0.6, yi, _pct(v), va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [names[m] for m in d.index])
    ax.axvline(100 * thv.loc["tiny", "wer"], color=INK2, linewidth=1, zorder=0)
    ax.set_xlim(0, 50)
    ax.set_xlabel("Word error rate (%) on THV, Vietnamese speaker never seen in training")
    _clean(ax)
    ax.set_title("Fine-tuning cut the unseen speaker's errors by up to 20%,\n"
                 "but no setup reached the 6× larger model", fontweight="bold")
    return fig


def chart_tradeoff(data):
    """6. Gain for the target speaker vs change for everyone else."""
    thv, other = _thv(data)["wer"], _uninvolved(data)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.axvline(0, color=INK2, linewidth=1)
    ax.axhline(0, color=INK2, linewidth=1)
    for s in SETUPS:
        m = f"ft_{s}"
        gain = 100 * (thv["tiny"] - thv[m])
        harm = 100 * (other[m] - other["tiny"])
        ax.scatter(harm, gain, s=80, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(SETUP_NAMES[s], (harm, gain), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=10)
    ax.set_xlim(-2, 5)
    ax.set_ylim(0, 10)
    ax.text(-1.9, 9.6, "better for THV\nand for everyone else", fontsize=8.5, color=INK2, va="top")
    ax.text(4.9, 9.6, "better for THV,\nworse for everyone else", fontsize=8.5, color=INK2,
            va="top", ha="right")
    ax.set_xlabel("Change in WER for the 27 uninvolved speakers (percentage points)\n"
                  "← better            worse →")
    ax.set_ylabel("WER reduction for THV (percentage points)")
    _clean(ax, "both")
    ax.set_title("Full fine-tuning: biggest gain, no overall harm. LoRA: the reverse\n",
                 fontweight="bold")
    ax.text(0, 1.015, f"Untouched small, for reference: THV −{100 * (thv['tiny'] - thv['small']):.1f} pts, "
            f"others −{100 * (other['tiny'] - other['small']):.1f} pts (off this scale).",
            transform=ax.transAxes, fontsize=8.5, color=INK2)
    return fig


def chart_side_effects(data):
    """7. Change in WER vs untouched tiny, per accent and setup (Vietnamese group excluded)."""
    acc = data["p2_accent"].set_index(["model", "accent"])["wer"]
    other = _uninvolved(data)
    rows = ["US English", "Hindi", "Korean", "Spanish", "Arabic", "Mandarin",
            "Scottish English", "Canadian English", "Indian English"]
    grid = np.array([[100 * (acc[(f"ft_{s}", a)] - acc[("tiny", a)]) for s in SETUPS] for a in rows])
    grid = np.vstack([grid, [100 * (other[f"ft_{s}"] - other["tiny"]) for s in SETUPS]])
    labels = [a + (" (1 spk)" if a in SINGLE_SPEAKER else "") for a in rows] + ["All 27 uninvolved"]

    loops = repetition_loops(data)
    marks = {(r.model, r.accent) for r in loops.itertuples()}

    fig, ax = plt.subplots(figsize=(7.2, 6))
    lim = np.ceil(np.abs(grid).max())
    ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i, a in enumerate(rows + ["__all__"]):
        for j, s in enumerate(SETUPS):
            v = grid[i, j]
            mark = "†" if (f"ft_{s}", a) in marks else ""
            ax.text(j, i, f"{v:+.1f}{mark}", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > 0.6 * lim else INK)
    ax.axhline(len(rows) - 0.5, color="white", linewidth=4)
    ax.set_xticks(range(len(SETUPS)), [SETUP_NAMES[s] for s in SETUPS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Side effects: change in WER vs untouched tiny (percentage points)\n"
                 "blue = better, red = worse; Vietnamese excluded (its group includes training speakers)",
                 fontsize=10, color=INK, pad=34)
    notes = [f"† includes one repetition-loop clip ({r.speaker}, {r.inserted_words} inserted words); "
             f"{r.accent} WER is {_pct(r.group_wer_without_clip)} without it, vs {_pct(r.group_wer)} with it."
             for r in loops.itertuples() if r.accent in rows]
    if notes:
        ax.text(-0.35, -0.03, "\n".join(notes), transform=ax.transAxes, fontsize=8.5, color=INK2,
                va="top")
    return fig


def chart_learning_curves(data):
    """8. Validation WER (TLV) and training loss per epoch, one column per setup."""
    h = data["history"]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey="row",
                             gridspec_kw={"hspace": 0.35, "wspace": 0.12})
    for j, s in enumerate(SETUPS):
        d = h[h.setup == s].sort_values("epoch")
        top, bottom = axes[0, j], axes[1, j]
        best = d.loc[d["val_wer"].idxmin()]
        top.plot(d["epoch"], 100 * d["val_wer"], color=BLUE, linewidth=2, marker="o", markersize=4.5,
                 markeredgecolor="white")
        top.scatter([best["epoch"]], [100 * best["val_wer"]], s=90, facecolor="white", edgecolor=BLUE,
                    linewidth=2, zorder=4)
        top.annotate(f"saved\n{_pct(best['val_wer'])}", (best["epoch"], 100 * best["val_wer"]),
                     xytext=(0, -26), textcoords="offset points", ha="center", fontsize=8.5,
                     color=INK2)
        params = d["trainable_params"].iloc[0] / 1e6
        top.set_title(f"{SETUP_NAMES[s]}\n{params:.1f}M weights, lr {d['lr'].iloc[0]:g}", fontsize=10)
        t = d.dropna(subset=["train_loss"])
        bottom.plot(t["epoch"], t["train_loss"], color=GREY, linewidth=2, marker="o", markersize=4.5,
                    markeredgecolor="white")
        for ax in (top, bottom):
            _clean(ax, "y")
            ax.set_xticks(range(0, 6))
        bottom.set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation WER (%)\nspeaker TLV")
    axes[0, 0].set_ylim(25, 50)
    axes[1, 0].set_ylabel("Training loss")
    axes[1, 0].set_ylim(0, None)
    fig.suptitle("Validation WER levelled off within 3 epochs (encoder: 5) while training loss kept falling",
                 x=0.07, y=1.06, ha="left", fontweight="bold", fontsize=13)
    fig.text(0.07, 0.995, "Epoch 0 = untouched tiny. The ringed point is the epoch kept by early stopping.",
             fontsize=9, color=INK2)
    return fig


CHARTS = {
    "1_wer_by_accent": chart_wer_by_accent,
    "2_gap_vs_model_size": chart_gap_vs_size,
    "3_speaker_spread": chart_speaker_spread,
    "5_thv_before_after": chart_thv,
    "6_gain_vs_side_effects": chart_tradeoff,
    "7_side_effects_by_accent": chart_side_effects,
    "8_learning_curves": chart_learning_curves,
}


# ---- tables (markdown for the README) ---------------------------------------------------
def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def tables(data):
    out = {}
    acc = data["p1_accent"]
    order = acc[acc.model == "tiny"].sort_values("wer", ascending=False)["accent"]
    t = pd.DataFrame({"Accent": [a + (" (1 speaker)" if a in SINGLE_SPEAKER else "") for a in order]})
    for m in MODELS:
        d = acc[acc.model == m].set_index("accent").loc[order]
        t[f"{m} WER (95% CI)"] = [f"{100*w:.1f}% ({100*lo:.1f}–{100*hi:.1f})"
                                  for w, lo, hi in zip(d.wer, d.ci_low, d.ci_high)]
        t[f"{m} × US"] = [f"{r:.1f}" for r in d.wer_ratio_to_us]
    out["Part 1: WER by accent and model size"] = t

    d = acc[acc.model == "tiny"].set_index("accent").loc[order]
    out["Part 1: error types, whisper-tiny"] = pd.DataFrame({
        "Accent": t["Accent"], "Substitutions": [_pct(v) for v in d.sub_rate],
        "Deletions": [_pct(v) for v in d.del_rate], "Insertions": [_pct(v) for v in d.ins_rate],
        "WER": [_pct(v) for v in d.wer], "Share that are substitutions": [
            f"{100 * s / e:.0f}%" for s, e in zip(d.substitutions, d.errors)]})

    thv = _thv(data)
    rows = ["tiny"] + [f"ft_{s}" for s in SETUPS] + ["small"]
    names = {"tiny": "Untouched tiny", "small": "Untouched small (6× larger)",
             **{f"ft_{s}": f"Fine-tuned: {SETUP_NAMES[s]}" for s in SETUPS}}
    base = thv.loc["tiny", "wer"]
    out["Part 2: test speaker THV"] = pd.DataFrame({
        "Model": [names[m] for m in rows], "THV WER": [_pct(thv.loc[m, "wer"]) for m in rows],
        "Change vs tiny": ["–" if m == "tiny" else f"{100*(thv.loc[m,'wer']-base):+.1f} pts "
                           f"({100*(thv.loc[m,'wer']/base-1):+.0f}%)" for m in rows],
        "Substitutions / deletions / insertions": [
            f"{int(thv.loc[m,'substitutions'])} / {int(thv.loc[m,'deletions'])} / {int(thv.loc[m,'insertions'])}"
            for m in rows]})

    sp, other = data["p2_speaker"], _uninvolved(data)
    rest = sp[~sp.speaker.isin(PART2_SPEAKERS)]
    piv = rest.pivot(index="speaker", columns="model", values="wer")
    us = sp[sp.accent == "US English"].groupby("model").apply(_pooled, include_groups=False)
    l2 = rest[rest.accent.isin(L2)].groupby("model").apply(_pooled, include_groups=False)
    out["Part 2: side effects on speakers not used in Part 2"] = pd.DataFrame({
        "Model": [names[m] for m in rows],
        "27 uninvolved speakers": [_pct(other[m]) for m in rows],
        "US English": [_pct(us[m]) for m in rows],
        "5 other non-native groups": [_pct(l2[m]) for m in rows],
        "Speakers worse than tiny": ["–" if m in ("tiny", "small") else
                                     f"{int((piv[m] > piv['tiny']).sum())} of {len(piv)}" for m in rows]})

    h = data["history"]
    best = h.loc[h.groupby("setup")["val_wer"].idxmin()].set_index("setup").loc[SETUPS]
    start = h[h.epoch == 0].set_index("setup").loc[SETUPS]
    out["Part 2: training (validation speaker TLV)"] = pd.DataFrame({
        "Setup": [SETUP_NAMES[s] for s in SETUPS],
        "Trainable weights": [f"{p/1e6:.2f}M ({100*p/37760640:.1f}%)" for p in best.trainable_params],
        "Learning rate": [f"{v:g}" for v in best.lr], "Best epoch": best.epoch.astype(int).tolist(),
        "Validation WER, untouched → best": [f"{_pct(a)} → {_pct(b)}"
                                             for a, b in zip(start.val_wer, best.val_wer)]})

    loops = repetition_loops(data)
    if len(loops):
        out["Part 2: repetition loops"] = pd.DataFrame({
            "Setup": [SETUP_NAMES[m.replace("ft_", "")] for m in loops.model],
            "Speaker (accent)": [f"{s} ({a})" for s, a in zip(loops.speaker, loops.accent)],
            "Clip": loops.utterance, "Inserted words": loops.inserted_words,
            "Group WER with / without clip": [f"{_pct(a)} / {_pct(b)}" for a, b in
                                              zip(loops.group_wer, loops.group_wer_without_clip)],
            "Output begins": loops.hypothesis_start})
    return out


def make_all(results="results", out="figures"):
    """Draw every chart to <out>/*.png and write the tables to <out>/tables.md."""
    data = load(results)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in CHARTS.items():
        fig = draw(data)
        fig.savefig(out / f"{name}.png", facecolor="white")
        plt.close(fig)
        print(f"wrote {out / name}.png")
    md = "\n\n".join(f"### {title}\n\n{_md(df)}" for title, df in tables(data).items())
    (out / "tables.md").write_text(md + "\n", encoding="utf-8")
    print(f"wrote {out / 'tables.md'}")
