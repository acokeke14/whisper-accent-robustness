### Part 1: WER by accent and model size

| Accent | tiny WER (95% CI) | tiny × US | base WER (95% CI) | base × US | small WER (95% CI) | small × US |
|---|---|---|---|---|---|---|
| Vietnamese | 37.7% (25.4–45.7) | 7.2 | 31.4% (20.4–38.8) | 7.7 | 24.5% (15.6–30.7) | 10.5 |
| Mandarin | 28.3% (24.4–32.4) | 5.4 | 20.6% (17.7–23.7) | 5.1 | 15.7% (12.7–18.4) | 6.7 |
| Arabic | 24.2% (17.7–33.6) | 4.6 | 19.9% (14.5–28.2) | 4.9 | 15.4% (10.2–23.4) | 6.6 |
| Spanish | 23.2% (14.5–31.4) | 4.4 | 17.6% (11.3–23.9) | 4.3 | 13.7% (8.8–19.5) | 5.9 |
| Indian English (1 speaker) | 18.6% (14.4–22.7) | 3.5 | 11.4% (8.7–14.3) | 2.8 | 7.3% (5.1–9.6) | 3.1 |
| Korean | 17.8% (13.5–23.4) | 3.4 | 14.3% (11.4–17.7) | 3.5 | 9.4% (6.5–13.1) | 4.0 |
| Hindi | 14.3% (10.5–19.0) | 2.7 | 11.1% (7.7–15.9) | 2.7 | 8.1% (5.6–11.4) | 3.5 |
| Canadian English (1 speaker) | 9.4% (7.1–11.9) | 1.8 | 6.5% (4.5–8.7) | 1.6 | 3.9% (2.7–5.3) | 1.7 |
| Scottish English (1 speaker) | 9.3% (6.9–12.1) | 1.8 | 6.7% (4.6–9.3) | 1.7 | 3.7% (2.2–5.4) | 1.6 |
| US English | 5.3% (4.0–6.8) | 1.0 | 4.1% (2.7–5.8) | 1.0 | 2.3% (1.7–3.1) | 1.0 |

### Part 1: error types, whisper-tiny

| Accent | Substitutions | Deletions | Insertions | WER | Share that are substitutions |
|---|---|---|---|---|---|
| Vietnamese | 28.9% | 3.6% | 5.2% | 37.7% | 77% |
| Mandarin | 21.4% | 2.6% | 4.4% | 28.3% | 75% |
| Arabic | 18.3% | 2.3% | 3.5% | 24.2% | 76% |
| Spanish | 17.8% | 1.9% | 3.5% | 23.2% | 77% |
| Indian English (1 speaker) | 14.1% | 2.9% | 1.6% | 18.6% | 76% |
| Korean | 13.7% | 1.5% | 2.6% | 17.8% | 77% |
| Hindi | 11.2% | 1.7% | 1.4% | 14.3% | 79% |
| Canadian English (1 speaker) | 7.0% | 1.2% | 1.2% | 9.4% | 74% |
| Scottish English (1 speaker) | 6.3% | 1.9% | 1.1% | 9.3% | 67% |
| US English | 3.7% | 1.0% | 0.6% | 5.3% | 71% |

### Part 2: test speaker THV

| Model | THV WER | Change vs tiny | Substitutions / deletions / insertions |
|---|---|---|---|
| Untouched tiny | 41.4% | – | 274 / 40 / 54 |
| Fine-tuned: Full | 33.1% | -8.3 pts (-20%) | 224 / 22 / 48 |
| Fine-tuned: Encoder only | 35.5% | -5.8 pts (-14%) | 237 / 34 / 45 |
| Fine-tuned: Decoder only | 35.2% | -6.2 pts (-15%) | 232 / 27 / 54 |
| Fine-tuned: LoRA | 37.1% | -4.3 pts (-10%) | 244 / 27 / 59 |
| Untouched small (6× larger) | 26.7% | -14.7 pts (-36%) | 178 / 37 / 22 |

### Part 2: side effects on speakers not used in Part 2

| Model | 27 uninvolved speakers | US English | 5 other non-native groups | Speakers worse than tiny |
|---|---|---|---|---|
| Untouched tiny | 18.1% | 5.3% | 21.5% | – |
| Fine-tuned: Full | 17.0% | 5.9% | 20.2% | 6 of 27 |
| Fine-tuned: Encoder only | 19.1% | 7.3% | 22.2% | 18 of 27 |
| Fine-tuned: Decoder only | 17.4% | 5.4% | 21.0% | 8 of 27 |
| Fine-tuned: LoRA | 22.3% | 8.4% | 26.0% | 26 of 27 |
| Untouched small (6× larger) | 10.1% | 2.3% | 12.5% | – |

### Part 2: training (validation speaker TLV)

| Setup | Trainable weights | Learning rate | Best epoch | Validation WER, untouched → best |
|---|---|---|---|---|
| Full | 37.76M (100.0%) | 1e-05 | 3 | 46.9% → 32.1% |
| Encoder only | 8.21M (21.7%) | 1e-05 | 5 | 46.9% → 34.9% |
| Decoder only | 29.55M (78.3%) | 1e-05 | 3 | 46.9% → 37.8% |
| LoRA | 0.59M (1.6%) | 0.001 | 3 | 46.9% → 36.6% |

### Part 2: repetition loops

| Setup | Speaker (accent) | Clip | Inserted words | Group WER with / without clip | Output begins |
|---|---|---|---|---|---|
| Decoder only | SKA (Arabic) | arctic_b0306 | 116 | 27.1% / 23.8% | camour looked at his hand with a slight slight slight slight slight ... |
| LoRA | LXC (Mandarin) | arctic_b0051 | 56 | 32.2% / 30.4% | let us see if saint saint saint saint saint saint saint saint ... |
