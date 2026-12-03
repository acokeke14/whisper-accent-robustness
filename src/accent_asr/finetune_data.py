"""Turn manifest rows into training batches for Whisper fine-tuning."""
from dataclasses import dataclass

import soundfile as sf
import torch
from torch.utils.data import Dataset
from transformers import WhisperProcessor

from .data import audio_path

SAMPLE_RATE = 16_000
IGNORE = -100  # label value the loss function skips (PyTorch's default ignore_index)


def load_processor(model_name="openai/whisper-tiny"):
    """Whisper's feature extractor + tokenizer, set up for English transcription."""
    processor = WhisperProcessor.from_pretrained(model_name)
    # Every target starts with the same instruction tokens:
    # <|startoftranscript|><|en|><|transcribe|><|notimestamps|> ... text ... <|endoftext|>
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe",
                                          predict_timestamps=False)
    return processor


class WhisperClips(Dataset):
    """One item = one clip: its spectrogram (input) and its token ids (target)."""

    def __init__(self, df, data_dir, processor):
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        audio, sr = sf.read(audio_path(self.data_dir, row), dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError(f"{row['path']}: expected {SAMPLE_RATE} Hz, got {sr}")
        features = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features[0]                                   # shape (80, 3000)
        labels = self.processor.tokenizer(row["text"]).input_ids  # list of ints
        return {"input_features": features, "labels": labels}


@dataclass
class Collator:
    """Combine several items into one batch the model can take in one go."""
    processor: WhisperProcessor

    def __call__(self, items):
        # Spectrograms are all (80, 3000), so they stack straight into (batch, 80, 3000).
        features = torch.stack([item["input_features"] for item in items])

        # Transcripts differ in length: pad the short ones with IGNORE up to the longest.
        longest = max(len(item["labels"]) for item in items)
        labels = torch.full((len(items), longest), IGNORE, dtype=torch.long)
        for j, item in enumerate(items):
            labels[j, :len(item["labels"])] = torch.tensor(item["labels"])

        # The model adds <|startoftranscript|> itself when training, so remove ours
        # to avoid it appearing twice.
        start = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        if (labels[:, 0] == start).all():
            labels = labels[:, 1:]

        return {"input_features": features, "labels": labels}