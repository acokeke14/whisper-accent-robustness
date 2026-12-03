"""Part 2 training: one pass over the training data, validation WER, and the full run."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .finetune_data import IGNORE, Collator, WhisperClips, load_processor
from .setups import build_model, count_parameters
from .text import whisper_normaliser
from .wer import utterance_errors

import shutil
from huggingface_hub import hf_hub_download

DEFAULT_LR = {"full": 1e-5, "encoder": 1e-5, "decoder": 1e-5, "lora": 1e-3}

def train_one_epoch(model, loader, optimizer, scheduler, device):
    """One pass over the training data. Returns the average training loss."""
    model.train()
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        batch = {name: tensor.to(device) for name, tensor in batch.items()}
        loss = model(**batch).loss          # how wrong the predictions were
        loss.backward()                     # work out each trainable weight's adjustment
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # cap extreme adjustments
        optimizer.step()                    # apply the adjustments
        scheduler.step()                    # update the learning rate for the next step
        optimizer.zero_grad()               # clear adjustments before the next batch
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


@torch.no_grad()
def validate_wer(model, loader, processor, device, max_new_tokens=128):
    """Transcribe the validation clips; return pooled WER, measured as in Part 1."""
    model.eval()
    normalise = whisper_normaliser(processor.tokenizer)
    errors = words = 0
    for batch in loader:
        generated = model.generate(input_features=batch["input_features"].to(device),
                                   language="en", task="transcribe",
                                   max_new_tokens=max_new_tokens)
        hypotheses = processor.batch_decode(generated, skip_special_tokens=True)

        # Turn the label ids back into the reference text (padding -> a token that's skipped).
        labels = batch["labels"].clone()
        labels[labels == IGNORE] = processor.tokenizer.pad_token_id
        references = processor.batch_decode(labels, skip_special_tokens=True)

        for ref, hyp in zip(references, hypotheses):
            counts = utterance_errors(normalise(ref), normalise(hyp))
            errors += counts["errors"]
            words += counts["ref_words"]
    return errors / words   # pooled: total errors / total words


def set_seed(seed):
    """Make shuffling and LoRA's random start repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fine_tune(setup, train_df, val_df, data_dir, out_dir, epochs=5, patience=2, lr=None,
              batch_size=16, warmup_fraction=0.1, seed=42, model_name="openai/whisper-tiny"):
    """Train one setup, keep the epoch with the best validation WER, save it to out_dir."""
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = lr or DEFAULT_LR[setup]
    processor = load_processor(model_name)
    model = build_model(setup, model_name).to(device)
    trainable, total = count_parameters(model)
    print(f"{setup}: {trainable/1e6:.2f}M of {total/1e6:.2f}M weights trainable, lr {lr}, device {device}")

    collate = Collator(processor)
    train_loader = DataLoader(WhisperClips(train_df, data_dir, processor), batch_size=batch_size,
                              shuffle=True, collate_fn=collate, num_workers=2)
    val_loader = DataLoader(WhisperClips(val_df, data_dir, processor), batch_size=batch_size,
                            shuffle=False, collate_fn=collate, num_workers=2)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(warmup_fraction * total_steps),
                                                total_steps)

    def snapshot():  # a copy of every weight, kept in normal memory rather than on the GPU
        return {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}

    # Epoch 0 = the untouched model, so "did fine-tuning help at all?" is always answered.
    best_wer = validate_wer(model, val_loader, processor, device)
    best_epoch, best_state = 0, snapshot()
    history = [{"epoch": 0, "train_loss": None, "val_wer": best_wer}]
    print(f"epoch 0: val WER {best_wer:.4f} (untouched)")

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_wer = validate_wer(model, val_loader, processor, device)
        history.append({"epoch": epoch, "train_loss": loss, "val_wer": val_wer})
        print(f"epoch {epoch}: train loss {loss:.3f}, val WER {val_wer:.4f}")
        if val_wer < best_wer:
            best_wer, best_epoch, best_state = val_wer, epoch, snapshot()
        elif epoch - best_epoch >= patience:
            print(f"stopping early: no improvement for {patience} epochs")
            break

    # Restore the best epoch. For LoRA, fold the add-ons into the weights, so the saved
    # model is plain Whisper that the Part 1 evaluate command can load directly.
    model.load_state_dict(best_state)
    if setup == "lora":
        model = model.merge_and_unload()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)

    # This transformers version doesn't save Whisper's spelling table (normalizer.json);
    # copy it from the original model so text is normalised exactly as in Part 1.
    shutil.copy(hf_hub_download(model_name, "normalizer.json"), out / "normalizer.json")

    pd.DataFrame(history).assign(setup=setup, lr=lr, trainable_params=trainable).to_csv(
        out / "history.csv", index=False)
    print(f"best: epoch {best_epoch}, val WER {best_wer:.4f} -> saved to {out}")
    return {"setup": setup, "best_epoch": best_epoch, "best_val_wer": best_wer}