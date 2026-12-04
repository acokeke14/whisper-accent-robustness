# Whisper accent robustness

**How well does OpenAI's Whisper transcribe non-native English, and can a small model be fine-tuned to close the gap?**

This project measures Whisper's word error rate (WER) across 10 English accent groups and three model sizes. It then fine-tunes the smallest model on the worst-served accent in four different ways, to see how much each one helps an unseen speaker and how that change alters each model's performance for other accents.

## Key findings

- **There is a clear accent gap.** On identical sentences, whisper-tiny makes **2.7–7.2× as many errors** on non-native speakers as on US English speakers. Every non-native group is significantly worse than US English at every model size, given non-overlapping 95% confidence intervals.
- **Bigger models help everyone, but native speakers most.** From tiny (39M parameters) to small (244M), WER fell by 56% for US English but only 35–47% for the six non-native groups. The gap **narrows in absolute terms** (Vietnamese vs US: 32 → 22 percentage points) but **widens in relative terms** (7× → 10×).
- **Fine-tuning helps an unseen speaker.** Training whisper-tiny on 1.25 hours of Vietnamese-accented speech (2 speakers) cut a third, held-out Vietnamese speaker's WER from **41.4% to 33.1%**. That closes about half the gap to the 6× larger whisper-small (26.7%).
- **Full fine-tuning gave the best trade-off.** It had the largest gain and slightly *improved* the 27 speakers not involved in training. **LoRA**, despite updating only 1.6% of the weights, gave the smallest gain and made 26 of those 27 speakers worse.
- **Averages hide failures.** Two fine-tuned models occasionally fell into repetition loops ("slight slight slight …"). One such clip accounts for almost all of an apparent side effect on Arabic speakers.

---

## Data

Two corpora in which every speaker reads the same [CMU ARCTIC](http://festvox.org/cmu_arctic/) prompts. Because the text is identical for everyone, differences in WER come from the speaker, not the content.

| Corpus | Accent groups | Speakers |
|---|---|---|
| [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) v5.0 | Arabic, Hindi, Korean, Mandarin, Spanish, Vietnamese (first language) | 24 (4 per group, 2 male, 2 female) |
| CMU ARCTIC | US English (4), Canadian English (1), Scottish English (1), Indian English (1) | 7 |

- **34,778 recordings (33.85 hours)**, converted to 16 kHz mono FLAC with a single manifest (`notebooks/00_prepare_data.ipynb`).
- The prompts come in two sets: **"a" (593 sentences)** and **"b" (539)**. All evaluation uses "b". Fine-tuning trains on "a", so test sentences are never seen in training.
- **Hindi** (L2-ARCTIC: Hindi-first-language speakers of English) and **Indian English** (CMU ARCTIC: a speaker of an Indian variety of English) are different categories and are kept separate.
- **Single-speaker groups** (Canadian, Scottish, Indian English) are shown as illustrations only: with one voice, the accent can't be separated from the individual.

The audio is not included in this repository. L2-ARCTIC is available for non-commercial research use on request.

---

## Part 1: Evaluation

### Method

- **Models:** Whisper tiny (39M), base (74M) and small (244M), via Hugging Face Transformers. Greedy decoding, English transcription, no fine-tuning.
- **Test set:** the same **100 "b" sentences for all 31 speakers**, chosen at random (seed 42) from the sentences every speaker recorded. That's 3,100 clips per model.
- **Text normalisation:** reference and output both pass through Whisper's own English normaliser (lower case, no punctuation, standardised spellings), so formatting differences aren't counted as errors.
- **Metric:** WER = (substitutions + deletions + insertions) / reference words, **pooled** per group (total errors ÷ total words) rather than averaged per clip.
- **Uncertainty:** 95% confidence intervals from a **two-level bootstrap** (2,000 resamples). Speakers are resampled within each accent, then sentences within each speaker, because with only 4 speakers per group, speaker-to-speaker variation dominates.

### Results

![WER by accent and model size](figures/1_wer_by_accent.png)

| Accent | tiny | base | small | small × US |
|---|---|---|---|---|
| Vietnamese | 37.7% | 31.4% | 24.5% | 10.5 |
| Mandarin | 28.3% | 20.6% | 15.7% | 6.7 |
| Arabic | 24.2% | 19.9% | 15.4% | 6.6 |
| Spanish | 23.2% | 17.6% | 13.7% | 5.9 |
| Korean | 17.8% | 14.3% | 9.4% | 4.0 |
| Hindi | 14.3% | 11.1% | 8.1% | 3.5 |
| *Indian English (1 speaker)* | *18.6%* | *11.4%* | *7.3%* | *3.1* |
| *Canadian English (1 speaker)* | *9.4%* | *6.5%* | *3.9%* | *1.7* |
| *Scottish English (1 speaker)* | *9.3%* | *6.7%* | *3.7%* | *1.6* |
| **US English** | **5.3%** | **4.1%** | **2.3%** | **1.0** |

Confidence intervals for every cell are in [`results/wer_by_accent.csv`](results/wer_by_accent.csv) and in figure 1.

**Is there an accent gap?** Yes. Every non-native group's interval sits entirely above US English's for all three models. The *ranking among* the non-native groups is not reliable, though, because their intervals overlap. Vietnamese has the highest WER, but it isn't significantly higher than Mandarin.

![Absolute vs relative gap by model size](figures/2_gap_vs_model_size.png)

**Does a bigger model close the gap?** WER falls at every step for every group. But US English improves more in relative terms (−56% from tiny to small) than the non-native groups (−35% to −47%). So the absolute gap shrinks while the relative gap grows. Whether this continues beyond whisper-small (medium, large) was not tested.

![Per-speaker WER](figures/3_speaker_spread.png)

**The individual speaker matters about as much as the accent.** Within Vietnamese, whisper-tiny's WER ranges from 19.7% (PNV) to 45.6% (HQTV). One Arabic speaker (SKA, 38.3%) is twice as hard as the other three.

**Error types.** About three-quarters of all errors are substitutions (wrong words) for every group. Non-native speakers get slightly more insertions than deletions, while US English shows the reverse.

---

## Part 2: Fine-tuning

### Design

The highest-WER accent from Part 1, **Vietnamese**, was used to fine-tune **whisper-tiny**. Its four speakers were split so that improvement has to come from learning the accent, not memorising voices or text:

| Split | Speakers | Sentences | Clips |
|---|---|---|---|
| Training | PNV (F), HQTV (M) | all "a" sentences | ~1,180 (1.25 h) |
| Validation | TLV (M) | 100 "b" sentences **not** in the test set | 100 |
| Test | THV (F) | the 100 Part 1 test sentences | 100 |

THV was scored once, at the end. Validation was used only for early stopping. PNV, an unusually easy speaker, was put in training so she wouldn't make the evaluation unrepresentative.

Four setups, each compared with the untouched model:

| Setup | What is trained | Trainable weights | Learning rate | Question it answers |
|---|---|---|---|---|
| Full | everything | 37.8M (100%) | 1e-5 | how much can be gained? |
| Encoder only | the "listening" half | 8.2M (22%) | 1e-5 | is the problem mainly acoustic? |
| Decoder only | the "writing" half | 29.6M (78%) | 1e-5 | can it be fixed in how sounds become words? |
| LoRA | rank-32 adapters on attention query/value | 0.6M (1.6%) | 1e-3 | can a cheap method get most of the gain? |

**Shared settings:** AdamW, 10% linear warm-up then linear decay, gradient clipping at 1.0, batch size 16, seed 42, up to 5 epochs. **Early stopping:** validation WER (TLV) was measured before training and after every epoch, the best epoch was kept, and training stopped after 2 epochs without improvement. LoRA adapters were merged into the weights before saving, so every checkpoint is a plain Whisper model scored by the same Part 1 evaluation code.

Every fine-tuned model was then evaluated on the **full Part 1 test set** (3,100 clips). THV gives the main result, and the 27 speakers not involved in Part 2 give the side-effect check.

### Results: the unseen test speaker

![THV before and after fine-tuning](figures/5_thv_before_after.png)

| Model | THV WER | Change vs tiny |
|---|---|---|
| Untouched tiny | 41.4% | – |
| Full fine-tuning | **33.1%** | −8.3 pts (−20%) |
| Decoder only | 35.2% | −6.2 pts (−15%) |
| Encoder only | 35.5% | −5.8 pts (−14%) |
| LoRA | 37.1% | −4.3 pts (−10%) |
| Untouched small (6× larger) | 26.7% | −14.7 pts (−36%) |

Every setup helped, mostly by reducing wrong-word substitutions (274 → 224 for full fine-tuning). Encoder-only had beaten decoder-only on validation (34.9% vs 37.8%), which looked like evidence that the problem is mainly acoustic, but on the test speaker the two are tied (3 errors apart). **The validation result did not generalise**, which is exactly why the test speaker is kept separate.

### Results: side effects on everyone else

![Gain vs side effects](figures/6_gain_vs_side_effects.png)

| Model | 27 uninvolved speakers | US English | Speakers worse than tiny |
|---|---|---|---|
| Untouched tiny | 18.1% | 5.3% | – |
| Full | 17.0% | 5.9% | 6 of 27 |
| Decoder only | 17.4% | 5.4% | 8 of 27 |
| Encoder only | 19.1% | 7.3% | 18 of 27 |
| LoRA | 22.3% | 8.4% | **26 of 27** |

![Side effects by accent](figures/7_side_effects_by_accent.png)

- **Full and decoder-only fine-tuning slightly improved the model overall**, including Korean, Mandarin and Spanish speakers they never heard. Some of what was learned from Vietnamese-accented speech transfers to other non-native accents.
- **Encoder-only had a moderate cost** (US English +2.1 points): changing how the model hears helped Vietnamese speakers but shifted how other voices are heard.
- **LoRA was worst on both counts.** LoRA is usually considered low-risk because the original weights are untouched and the adapters can be switched off. Here, though, the adapters were merged, and its 100× higher learning rate changed attention in every layer more sharply than full fine-tuning's small steps. A lower LoRA learning rate is the obvious next experiment.

### Training curves

![Learning curves](figures/8_learning_curves.png)

Validation WER levelled off within 3 epochs for full, decoder and LoRA, while training loss kept falling. That's the overfitting pattern early stopping is there to catch. Encoder-only was still improving at epoch 5 and might benefit from longer training.

### Failure analysis: repetition loops

Two fine-tuned models produced a repetition loop on one clip each, cut off only by the 128-token generation limit:

| Setup | Speaker | Output | Group WER with / without the clip |
|---|---|---|---|
| Decoder only | SKA (Arabic) | "camour looked at his hand with a slight slight slight …" (116 extra words) | 27.1% / 23.8% |
| LoRA | LXC (Mandarin) | "let us see if saint saint saint …" (56 extra words) | 32.2% / 30.4% |

The decoder-only model's apparent Arabic side effect (+2.9 points) comes almost entirely from this single clip: without it, Arabic improves slightly. The clips are kept in all reported results, because they're real model behaviour. Standard mitigations (a repetition penalty, `no_repeat_ngram_size`, or Whisper's compression-ratio fallback) were not applied.

---

## Limitations

- **One test speaker** in Part 2, so the order of the middle three setups (within 2 points of each other) is not reliable. "Fine-tuning helps" and "full fine-tuning is best" are the robust conclusions.
- **Small groups:** 4 speakers per non-native accent, 1 for three of the native varieties.
- **One run per setup** (single seed), with learning rates not tuned.
- **Read speech only:** ARCTIC sentences are short, scripted and recorded in quiet conditions. Spontaneous or noisy speech may behave differently.
- **Three model sizes**, so nothing can be said about medium or large.
- Some side-effect differences are small relative to the confidence intervals. A paired bootstrap of the differences would make those comparisons formal.

## Future work

- Swap the validation and test speakers (TLV ↔ THV) and average, to halve the single-speaker weakness.
- Re-run LoRA at a lower learning rate (e.g. 1e-4) to see whether its side effects come from the method or the step size.
- Fine-tune on several accents at once, or on larger models.
- Add repetition safeguards to decoding and measure their effect.

---

## Repository structure

```
src/accent_asr/
    data.py            manifest loading and the fixed 100-sentence evaluation set
    transcribe.py      batched Whisper transcription (model name or checkpoint path)
    text.py            Whisper English text normaliser
    wer.py             edit-distance WER with S/D/I counts; two-level bootstrap
    evaluate.py        transcribe + score a model; summarise results across models
    splits.py          Part 2 train / validation / test speaker splits
    finetune_data.py   dataset and batch collator for fine-tuning
    setups.py          the four fine-tuning setups (freezing, LoRA)
    finetune.py        training loop, validation WER, early stopping, saving
    figures.py         the charts and tables in this README
    __main__.py        command-line interface
tests/                 pytest tests
notebooks/
    00_prepare_data.ipynb   download and convert both corpora (Colab)
    01_evaluate.ipynb       Part 1 runs (Colab)
    02_finetune.ipynb       Part 2 training runs (Colab, T4 GPU)
results/               Part 1 transcripts and summaries
    evaluation_ft/     Part 2 transcripts and summaries (fine-tuned models + baselines)
    finetune/          Part 2 training histories
figures/               charts used in this README, plus tables.md
```

## How to run

Requires Python 3.10+. The GPU steps were run on a free Google Colab T4, with data and results kept on Google Drive.

```bash
git clone https://github.com/acokeke14/whisper-accent-robustness.git
cd whisper-accent-robustness
pip install -e .
```

1. **Prepare the data:** run `notebooks/00_prepare_data.ipynb` (L2-ARCTIC must be requested first). It produces a folder of 16 kHz FLAC files and `manifest.csv`.
2. **Part 1: evaluate and summarise**
   ```bash
   python -m accent_asr evaluate --model tiny --data <data folder> --results results
   python -m accent_asr evaluate --model small --data <data folder> --results results
   python -m accent_asr summarise --results results
   ```
   Add `--limit 62` for a quick test on 2 clips per speaker.
3. **Part 2: fine-tune, then score each checkpoint**
   ```bash
   python -m accent_asr finetune --setup full --data <data folder> --results checkpoints
   python -m accent_asr evaluate --model checkpoints/full --label ft_full --data <data folder> --results results/evaluation_ft
   ```
   `--setup` is one of `full`, `encoder`, `decoder` or `lora`. Each run takes about 5–15 minutes on a T4.
4. **Charts and tables** (CPU only, from the committed CSVs)
   ```bash
   python -m accent_asr figures --results results --out figures
   ```
5. **Tests:** `pytest`

## References

- Radford et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). ICML.
- Zhao et al. (2018). *L2-ARCTIC: A Non-native English Speech Corpus*. Interspeech.
- Kominek & Black (2004). *The CMU Arctic speech databases*. ISCA Speech Synthesis Workshop.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.

## AI declaration

Generative AI (Anthropic's Claude) was used to support code development and error checking in this project.
The research questions, experiment design, key decisions and the interpretation of the results are my own.
