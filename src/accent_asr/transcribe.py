"""Batched Whisper transcription with Hugging Face Transformers (PyTorch)."""
import time

import numpy as np

MODEL_IDS = {"tiny": "openai/whisper-tiny", "base": "openai/whisper-base",
             "small": "openai/whisper-small"}
SAMPLE_RATE = 16_000


def load_audio(path):
    import soundfile as sf
    audio, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path} is {rate} Hz; expected {SAMPLE_RATE} Hz")
    return audio if audio.ndim == 1 else audio.mean(axis=1)


class Transcriber:
    """Greedy English transcription with a pretrained or fine-tuned Whisper checkpoint."""

    def __init__(self, model="tiny", device=None, batch_size=16):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.model_id = MODEL_IDS.get(model, model)   # a size name, or a path to a fine-tuned model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(self.model_id)
        # Load in float32, then cast: works across transformers versions.
        self.model = (WhisperForConditionalGeneration.from_pretrained(self.model_id)
                      .to(device=self.device, dtype=self.dtype).eval())
        self.batch_size = batch_size

    def transcribe(self, paths, durations=None, progress_every=500):
        """Transcribe audio files; returns texts in the same order as `paths`.

        Files are batched shortest-first so each batch holds clips of similar
        length, which wastes less padding and runs faster.
        """
        order = np.argsort(durations) if durations is not None else np.arange(len(paths))
        texts = [None] * len(paths)
        start = time.time()
        for b in range(0, len(order), self.batch_size):
            batch = order[b:b + self.batch_size]
            audio = [load_audio(paths[i]) for i in batch]
            features = self.processor(audio, sampling_rate=SAMPLE_RATE,
                                      return_tensors="pt").input_features
            with self.torch.inference_mode():
                ids = self.model.generate(features.to(self.device, self.dtype),
                                          language="en", task="transcribe",
                                          num_beams=1, max_new_tokens=128)
            for i, text in zip(batch, self.processor.batch_decode(ids, skip_special_tokens=True)):
                texts[i] = text.strip()
            done = min(b + self.batch_size, len(order))
            if done % progress_every < self.batch_size or done == len(order):
                print(f"  {done}/{len(order)} clips, {time.time() - start:.0f}s")
        return texts
