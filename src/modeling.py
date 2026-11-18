"""The shared two-image prompt, answer-only collator, and Qwen/LoRA runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.common import IMAGE_ID

PROMPT = (
    "The first image is the reference garment. The second image is the candidate garment. "
    "Requested change: {request}\nDoes the candidate satisfy the requested change "
    "relative to the reference? Answer only Yes or No."
)


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def answer_token_ids(tokenizer) -> tuple[int, int]:
    ids = [tokenizer.encode(answer, add_special_tokens=False) for answer in ("Yes", "No")]
    if any(len(value) != 1 for value in ids) or ids[0] == ids[1]:
        raise ValueError("Expected distinct single-token Yes and No answers")
    return ids[0][0], ids[1][0]


def render_prompt(processor, request: str, max_text_tokens: int = 128) -> str:
    if max_text_tokens < 1:
        raise ValueError("max_text_tokens must be positive")
    if len(processor.tokenizer.encode(request, add_special_tokens=False)) > max_text_tokens:
        raise ValueError("Modification request exceeds max_text_tokens; do not silently truncate labels")
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "image"},
        {"type": "text", "text": PROMPT.format(request=request)},
    ]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def answer_only_sequences(prefix_ids, prefix_masks, answers, eos_token_id, pad_token_id):
    """Pure-Python construction, independent of image expansion and padding side.

    Prefix tokens include the expanded image placeholders and assistant header.
    Only the Yes/No answer and EOS are supervised; prompt and padding are -100.
    """
    if eos_token_id is None or pad_token_id is None:
        raise ValueError("Tokenizer must define EOS and padding token IDs")
    if not (len(prefix_ids) == len(prefix_masks) == len(answers)) or not answers:
        raise ValueError("Inconsistent or empty batch")
    sequences, labels = [], []
    for token_ids, mask, answer in zip(prefix_ids, prefix_masks, answers):
        if len(token_ids) != len(mask) or not any(mask):
            raise ValueError("Invalid prompt attention mask")
        prefix = [token for token, attended in zip(token_ids, mask) if attended]
        if len(answer) != 1:
            raise ValueError("Each answer must be one Yes/No token")
        response = list(answer) + [eos_token_id]
        sequences.append(prefix + response)
        labels.append([-100] * len(prefix) + response)
    width = max(map(len, sequences))
    return {
        "input_ids": [s + [pad_token_id] * (width - len(s)) for s in sequences],
        "attention_mask": [[1] * len(s) + [0] * (width - len(s)) for s in sequences],
        "labels": [lab + [-100] * (width - len(lab)) for lab in labels],
    }


def _open_images(rows, image_dir):
    from PIL import Image

    images = []
    for row in rows:
        for key in ("ref", "candidate"):
            if not IMAGE_ID.fullmatch(row[key]):
                raise ValueError(f"Unsafe image ID: {row[key]}")
            with Image.open(Path(image_dir) / f"{row[key]}.jpg") as image:
                images.append(image.convert("RGB"))
    return images


class MatchingCollator:
    def __init__(self, processor, image_dir, max_text_tokens=128):
        self.processor = processor
        self.image_dir = Path(image_dir)
        self.max_text_tokens = max_text_tokens
        processor.tokenizer.padding_side = "right"
        self.yes, self.no = answer_token_ids(processor.tokenizer)

    def __call__(self, rows):
        import torch

        prompts = [render_prompt(self.processor, r["text"], self.max_text_tokens) for r in rows]
        # Flattened order is ref0,candidate0,ref1,candidate1,..., as expected by Qwen.
        images = _open_images(rows, self.image_dir)
        batch = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        answers = [[self.yes if r["label"] == "Yes" else self.no] for r in rows]
        sequences = answer_only_sequences(
            batch["input_ids"].tolist(), batch["attention_mask"].tolist(), answers,
            self.processor.tokenizer.eos_token_id, self.processor.tokenizer.pad_token_id,
        )
        for key, value in sequences.items():
            batch[key] = torch.tensor(value, dtype=torch.long)
        # Qwen computes its multimodal position IDs from the updated input IDs.
        if "token_type_ids" in batch:
            del batch["token_type_ids"]
        return batch


def _is_visual_name(name: str) -> bool:
    parts = name.lower().split(".")
    return any(part in {"visual", "vision_model", "vision_tower", "vision_encoder", "merger"}
               for part in parts)


def assert_trainable_parameters(model) -> dict:
    trainable, total, names = 0, 0, []
    for name, parameter in model.named_parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            if "lora_" not in name or _is_visual_name(name):
                raise ValueError(f"Unexpected trainable non-language-LoRA parameter: {name}")
            trainable += parameter.numel()
            names.append(name)
    if not trainable:
        raise ValueError("No trainable LoRA parameters were attached")
    return {"trainable_parameters": trainable, "total_parameters": total,
            "trainable_fraction": trainable / total, "trainable_parameter_names": names}


def load_runtime(config, adapter=None, training=False, device="cuda:0"):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; install CUDA PyTorch and run on a GPU")
        torch.cuda.set_device(device)
    if training and device.startswith("cuda") and config.get("train", {}).get("bf16", True):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is unsupported on this GPU; use the same supported dtype for B and C")
    revision = config.get("model_revision")
    if not revision:
        raise ValueError("model_revision must be pinned before a measured run")
    model_id = config["model"]
    processor = AutoProcessor.from_pretrained(
        model_id, revision=config.get("processor_revision") or revision,
        use_fast=config.get("processor_use_fast", True),
        max_pixels=int(config.get("image", {}).get("max_pixels", 200704)),
    )
    actual_fast = type(processor.image_processor).__name__.endswith("Fast")
    if actual_fast != bool(config.get("processor_use_fast", True)):
        raise RuntimeError(
            "The actual image processor does not match processor_use_fast. "
            "Install torchvision matching your torch/CUDA build; silent slow/fast "
            "fallback would invalidate cross-run score and threshold comparisons."
        )
    answer_token_ids(processor.tokenizer)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    use_bf16 = config.get("train", {}).get("bf16", True) and device.startswith("cuda")
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    kwargs = dict(
        revision=revision, torch_dtype=dtype, device_map={"": device},
        attn_implementation="sdpa", use_safetensors=True,
    )
    quantized = bool(config.get("train", {}).get("load_in_4bit", False))
    if quantized:
        if not device.startswith("cuda"):
            raise ValueError("4-bit bitsandbytes loading requires CUDA")
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.config.use_cache = False
    if training:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

        lora = config.get("lora", {})
        if not lora.get("freeze_vision_encoder", True) or not lora.get("freeze_visual_merger", True):
            raise ValueError("The paired B/C experiment requires a frozen visual encoder and merger")
        for parameter in model.parameters():
            parameter.requires_grad = False
        if quantized:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=config.get("train", {}).get("gradient_checkpointing", True),
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        suffixes = set(lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]))
        targets = [name for name, module in model.named_modules()
                   if name.rsplit(".", 1)[-1] in suffixes and not _is_visual_name(name)]
        if not targets:
            raise ValueError("No language attention modules match the configured LoRA targets")
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=int(lora.get("r", 16)),
            lora_alpha=int(lora.get("alpha", 32)), lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=targets, bias="none",
        ))
        if config.get("train", {}).get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        assert_trainable_parameters(model)
        model.train()
    elif adapter:
        from peft import PeftModel

        adapter_path = Path(adapter)
        adapter_config = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
        declared_model = adapter_config.get("base_model_name_or_path")
        declared_revision = adapter_config.get("revision")
        if declared_model and declared_model != model_id:
            raise ValueError("Adapter base model differs from config.model")
        if declared_revision and declared_revision != revision:
            raise ValueError("Adapter revision differs from pinned model_revision")
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
        model.eval()
    else:
        model.eval()
    return model, processor


def score_examples(model, processor, rows, image_dir, score_mode="raw", max_text_tokens=128):
    import torch

    if score_mode not in {"raw", "yes-no"}:
        raise ValueError("score_mode must be raw or yes-no")
    yes, no = answer_token_ids(processor.tokenizer)
    model.eval()
    device = model.device
    scored = []
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            prompt = render_prompt(processor, row["text"], max_text_tokens)
            images = _open_images([row], image_dir)
            inputs = processor(text=[prompt], images=images, return_tensors="pt").to(device)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            probabilities = logits.softmax(dim=-1)
            p_yes, p_no = (float(p) for p in probabilities[[yes, no]].tolist())
            conditional = float(logits[[yes, no]].softmax(dim=-1)[0].item())
            scored.append({**row, "p_yes": p_yes, "p_no": p_no,
                           "p_yes_given_yes_no": conditional,
                           "score": p_yes if score_mode == "raw" else conditional})
            if index <= 3 or index % 10 == 0 or index == len(rows):
                print(f"[{index}/{len(rows)}] {row['example_id']}: {scored[-1]['score']:.6f}", flush=True)
    return scored
