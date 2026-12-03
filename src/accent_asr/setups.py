"""The four Part 2 fine-tuning setups: which of Whisper's weights may change."""
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration

SETUPS = ("full", "encoder", "decoder", "lora")


def build_model(setup, model_name="openai/whisper-tiny", lora_rank=32):
    """Load Whisper and set which weights are trainable for the given setup."""
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; choose from {SETUPS}")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    if setup == "full":
        return model  # every weight Whisper normally trains stays trainable

    if setup == "lora":
        config = LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank,
                            target_modules=["q_proj", "v_proj"],
                            lora_dropout=0.05, bias="none")
        return get_peft_model(model, config)  # freezes the original, adds trainable add-ons

    # encoder / decoder: keep trainable only the weights in that half.
    prefix = "model.encoder." if setup == "encoder" else "model.decoder."
    for name, param in model.named_parameters():
        param.requires_grad = param.requires_grad and name.startswith(prefix)
    return model


def count_parameters(model):
    """(trainable, total) number of weights: a quick check that a setup did what we meant."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total