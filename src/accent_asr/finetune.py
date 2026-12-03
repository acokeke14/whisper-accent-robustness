"""Part 2 training: one pass over the training data, and validation WER."""
import torch

from .finetune_data import IGNORE
from .text import whisper_normaliser
from .wer import utterance_errors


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