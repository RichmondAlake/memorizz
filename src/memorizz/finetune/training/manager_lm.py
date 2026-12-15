"""Train a memory manager: a small LM that writes memory operations.

Supervised fine-tuning on prompt/completion pairs. The prompt is the chat
the manager reads at run time (the system prompt of its task, then today's
date, the memories and the turn); the completion is the JSON it should
reply with. Reasoning is switched off in the chat template, and the loss is
taken on the completion only. LoRA adapters are trained and then merged, so
the saved model loads like any other.

Before and after training the held-out examples are answered by generation
and scored the way the manager is used: is the reply JSON, does it obey the
schema, are the operations the right ones (``ops_exact``, the headline),
how close is each content (``content_f1``) and does each event's date come
out the same once code resolves the user's time words (``date_exact``),
overall, per task and per scenario.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ... import memory_manager as mm
from ..models import utcnow
from .common import Reporter, pick_device, steps_for, synchronize, train_dtype

# The notebook's settings (LFM3-1.7B, rank 16): 2 epochs at 2e-4, batches of
# 4 accumulated 4 times, cosine decay after a 3% warm-up.
DEFAULTS: Dict[str, Any] = {
    "epochs": 2,
    "batch_size": 4,
    "grad_accumulation": 4,
    "learning_rate": 2e-4,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "warmup_ratio": 0.03,
    "max_length": 2048,
    "seed": 3407,
    "precision": "auto",
    "device": "auto",
    # "auto": on for an Apple GPU or a CPU, off for an NVIDIA GPU.
    "gradient_checkpointing": "auto",
    "eval_batch_size": 8,
    # How many held-out examples are answered before and after (0: all),
    # and how many validation examples after each epoch.
    "eval_limit": 0,
    "validation_limit": 40,
}
#: LFM3's attention projections, convolution projections and feed-forward
#: layers. Other bases train every linear layer.
LFM3_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
)


def defaults_for(device: Optional[str]) -> Dict[str, Any]:
    """The settings a run starts from on ``device``.

    LFM3 1.7B has 24 layers and a 128,000-token vocabulary: one training
    step on a 700-token example holds about 14 GB with every layer's
    activations kept, and 7 GB with gradient checkpointing (measured on an
    Apple GPU). A laptop shares its memory with everything else, so there
    the batch is 2, accumulated 8 times: the same 16 examples per update."""
    if device == "cuda":
        return {**DEFAULTS, "gradient_checkpointing": False}
    return {
        **DEFAULTS,
        "batch_size": 2,
        "grad_accumulation": 8,
        "gradient_checkpointing": True,
    }


def completion_loss(
    model: Any, input_ids: Any, attention_mask: Any, labels: Any
) -> Any:
    """The loss on the reply's tokens, with the vocabulary-sized output
    computed only at those positions. A prompt is ten times longer than its
    reply, and each position's output is one number per vocabulary entry:
    computing it for the prompt, to be masked out, is most of a step's
    memory on a small machine."""
    import torch.nn.functional as F

    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    body = getattr(lm, getattr(lm, "base_model_prefix", ""), None)
    head = lm.get_output_embeddings()
    hidden = body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    targets = labels[:, 1:]
    keep = targets != -100
    logits = head(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), targets[keep])


def pick_loss(model: Any, input_ids: Any, attention_mask: Any, labels: Any):
    """``completion_loss`` when it gives this model's own loss (checked on
    one batch: a model that does more than apply its output layer to the
    body's last hidden state would differ), else the model's own."""
    import torch

    def plain(model, input_ids, attention_mask, labels):
        return model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        ).loss

    try:
        with torch.no_grad():
            own = float(plain(model, input_ids, attention_mask, labels))
            fast = float(completion_loss(model, input_ids, attention_mask, labels))
    except Exception:
        return plain, "the model's own loss"
    if abs(own - fast) <= 0.02 * max(1.0, abs(own)):
        return completion_loss, "loss on the reply's positions only"
    return plain, "the model's own loss"


def release(device: str) -> None:
    """Hand cached GPU memory back. Apple's GPU keeps a block for every
    tensor shape it has seen, and batches of text come in many shapes: left
    alone, a run that needs 6 GB holds 20 and stops."""
    if device not in ("mps", "cuda"):
        return
    import torch

    if device == "mps":
        torch.mps.empty_cache()
    else:
        torch.cuda.empty_cache()


def memory_gb(device: str) -> Optional[float]:
    """GPU memory this process holds now, in GB (None on the CPU)."""
    import torch

    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 1e9, 1)
    if device == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return None


def length_batches(
    rows: Sequence[Tuple[List[int], List[int]]], batch_size: int, rng: random.Random
) -> List[List[Tuple[List[int], List[int]]]]:
    """Shuffled batches of similar length: little padding, few shapes."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    window = batch_size * 16
    batches = []
    for start in range(0, len(order), window):
        chunk = sorted(order[start : start + window], key=lambda i: len(rows[i][0]))
        batches.extend(
            [rows[i] for i in chunk[at : at + batch_size]]
            for at in range(0, len(chunk), batch_size)
        )
    rng.shuffle(batches)
    return batches


def example_of(row: Dict[str, Any]) -> Dict[str, Any]:
    """A dataset row as the example the manager is asked and scored on."""
    given = row.get("input") or {}
    return {
        "task": given.get("task") or mm.TURN,
        "today": given.get("today"),
        "memories": given.get("memories") or [],
        "user": given.get("user") or "",
        "assistant": given.get("assistant") or "",
        "operations": (row.get("label") or {}).get("operations") or [],
        "scenario": row.get("case_type") or given.get("scenario") or "other",
        "example_id": row.get("example_id"),
    }


def lora_targets(model: Any, family: str, wanted: Any = None) -> Any:
    """The module names LoRA is attached to: the base family's own list when
    the model has those layers, else every linear layer."""
    names = (
        [n.strip() for n in wanted.split(",") if n.strip()]
        if isinstance(wanted, str) and wanted not in ("", "auto", "all-linear")
        else list(wanted)
        if isinstance(wanted, (list, tuple))
        else list(LFM3_TARGETS)
        if family == "lfm3" and wanted in (None, "", "auto")
        else []
    )
    if not names:
        return "all-linear"
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    found = [name for name in names if name in present]
    return found or "all-linear"


def load(base_model: str, device: str, precision: str = "auto") -> Tuple[Any, Any]:
    from transformers import AutoTokenizer

    from ..bases import load_causal_lm, load_problem

    problem = load_problem(base_model)
    if problem:
        raise RuntimeError(problem)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.padding_side = "left"  # generation continues from the last token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(base_model, dtype=train_dtype(device, precision))
    return tokenizer, model.to(device)


def pair_text(
    tokenizer: Any, example: Dict[str, Any], manifest: Any
) -> Tuple[str, str]:
    """``(prompt, completion)`` as text: the chat up to where the reply
    starts, and the reply with the template's own end-of-turn."""
    messages = mm.messages_for(example, manifest)
    prompt = mm.chat_text(tokenizer, messages, False)
    answer = mm.completion_for(example["operations"])
    kwargs = {"tokenize": False, "add_generation_prompt": False}
    full_messages = [*messages, {"role": "assistant", "content": answer}]
    try:
        full = tokenizer.apply_chat_template(
            full_messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        full = tokenizer.apply_chat_template(full_messages, **kwargs)
    if full.startswith(prompt) and answer in full[len(prompt) :]:
        return prompt, full[len(prompt) :]
    return prompt, answer + (tokenizer.eos_token or "")


def encode(
    tokenizer: Any, pairs: Sequence[Tuple[str, str]], max_length: int
) -> List[Tuple[List[int], List[int]]]:
    """Token ids and labels per pair; the prompt's labels are masked. A pair
    longer than ``max_length`` is left out (cutting it would cut the reply)."""
    out = []
    for prompt, completion in pairs:
        head = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        tail = tokenizer(completion, add_special_tokens=False)["input_ids"]
        if not tail or len(head) + len(tail) > max_length:
            continue
        out.append((head + tail, [-100] * len(head) + tail))
    return out


def answer_all(
    tokenizer: Any,
    model: Any,
    device: str,
    examples: Sequence[Dict[str, Any]],
    manifest: Any,
    *,
    batch_size: int,
    max_length: int,
    report: Optional[Reporter] = None,
    label: str = "",
) -> List[str]:
    """The model's reply to every example, longest prompts first so a batch
    pads little."""
    order = sorted(
        range(len(examples)),
        key=lambda i: -len(str(examples[i].get("memories")) + examples[i]["user"]),
    )
    replies: List[str] = [""] * len(examples)
    for start in range(0, len(order), batch_size):
        if report is not None:
            report.check()
            if label:
                report.status(f"{label}: {start} of {len(order)} answered")
        chunk = order[start : start + batch_size]
        texts = mm.generate_batch(
            tokenizer,
            model,
            device,
            [mm.messages_for(examples[i], manifest) for i in chunk],
            manifest.generation,
            max_length=max_length,
        )
        for index, text in zip(chunk, texts):
            replies[index] = text
        release(device)
    synchronize(device)
    return replies


def evaluate_examples(
    tokenizer: Any,
    model: Any,
    device: str,
    examples: Sequence[Dict[str, Any]],
    manifest: Any,
    *,
    batch_size: int = 8,
    max_length: int = 2048,
    report: Optional[Reporter] = None,
    label: str = "",
) -> Dict[str, Any]:
    if not examples:
        return {"count": 0}
    replies = answer_all(
        tokenizer,
        model,
        device,
        examples,
        manifest,
        batch_size=batch_size,
        max_length=max_length,
        report=report,
        label=label,
    )
    return mm.report(examples, replies)


def _sample(rows: List[Dict[str, Any]], limit: int, seed: int) -> List[Dict[str, Any]]:
    """Up to ``limit`` rows, a share of every scenario."""
    if not limit or len(rows) <= limit:
        return rows
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row.get("case_type") or ""), []).append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    picked: List[Dict[str, Any]] = []
    while len(picked) < limit and any(groups.values()):
        for name in sorted(groups):
            if groups[name] and len(picked) < limit:
                picked.append(groups[name].pop())
    return picked


def cosine(total: int, warmup_ratio: float):
    warmup = max(1, int(round(total * warmup_ratio)))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return factor


def train(
    config: Dict[str, Any],
    data: Dict[str, List[Dict[str, Any]]],
    out_dir: Path,
    report: Reporter,
) -> Dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model

    given = dict(config.get("params") or {})
    device = pick_device(given.get("device"))
    params = {**defaults_for(device), **given}
    if params["gradient_checkpointing"] == "auto":
        params["gradient_checkpointing"] = device != "cuda"
    seed = int(params["seed"])
    torch.manual_seed(seed)
    max_length = int(params["max_length"])
    eval_batch = int(params["eval_batch_size"])
    report.status(f"Loading {config['base_model']} on {device}", device=device)
    tokenizer, model = load(config["base_model"], device, str(params["precision"]))
    model.eval()
    # A model continued from an earlier version keeps that version's contract.
    manifest = mm.ManagerManifest.load(config["base_model"])
    held_out = _sample(
        data.get("test") or data.get("validation") or [],
        int(params["eval_limit"] or 0),
        seed,
    )
    held_out_examples = [example_of(row) for row in held_out]
    validation = [
        example_of(row)
        for row in _sample(
            data.get("validation") or [], int(params["validation_limit"] or 0), seed
        )
    ]

    before = evaluate_examples(
        tokenizer,
        model,
        device,
        held_out_examples,
        manifest,
        batch_size=eval_batch,
        max_length=max_length,
        report=report,
        label="Scoring the starting model on held-out examples",
    )
    report.evaluation("before", before)

    if params["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    targets = lora_targets(
        model, str(config.get("family") or ""), params.get("target_modules")
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(params["lora_r"]),
            lora_alpha=int(params["lora_alpha"]),
            lora_dropout=float(params["lora_dropout"]),
            target_modules=targets,
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    report.status(
        f"Training {sum(p.numel() for p in trainable) / 1e6:.1f}M of "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters "
        f"(LoRA on {targets if isinstance(targets, str) else ', '.join(targets)})"
    )
    pairs = [pair_text(tokenizer, example_of(row), manifest) for row in data["train"]]
    rows = encode(tokenizer, pairs, max_length)
    if len(rows) < len(pairs):
        report.status(
            f"{len(pairs) - len(rows)} examples are longer than {max_length} "
            "tokens and were left out"
        )
    if not rows:
        raise ValueError("No training example fits in max_length tokens")
    batch_size = int(params["batch_size"])
    accumulate = max(1, int(params["grad_accumulation"]))
    epochs = float(params["epochs"])
    micro_total = steps_for(len(rows), batch_size, epochs)
    total = max(1, math.ceil(micro_total / accumulate))
    optimizer = torch.optim.AdamW(
        trainable, lr=float(params["learning_rate"]), weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine(total, float(params["warmup_ratio"]))
    )
    pad = tokenizer.pad_token_id
    rng = random.Random(seed)
    loss_of = None
    step = micro = 0
    running: List[float] = []
    history: List[Dict[str, Any]] = []
    per_epoch = math.ceil(len(rows) / batch_size)
    peak = 0.0
    for epoch in range(int(-(-epochs // 1))):
        model.train()
        for batch in length_batches(rows, batch_size, rng):
            if micro >= micro_total:
                break
            report.check()
            width = max(len(ids) for ids, _ in batch)
            # Right padding: the masked prompt comes first, the reply last.
            input_ids = torch.tensor(
                [ids + [pad] * (width - len(ids)) for ids, _ in batch], device=device
            )
            labels = torch.tensor(
                [lab + [-100] * (width - len(lab)) for _, lab in batch], device=device
            )
            attention = torch.tensor(
                [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch],
                device=device,
            )
            if loss_of is None:
                loss_of, how = pick_loss(model, input_ids, attention, labels)
                report.status(f"Training with {how}")
            loss = loss_of(model, input_ids, attention, labels)
            (loss / accumulate).backward()
            running.append(float(loss.item()))
            micro += 1
            del loss, input_ids, labels, attention
            peak = max(peak, memory_gb(device) or 0.0)
            release(device)
            if micro % accumulate and micro < micro_total:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            report.step(
                step,
                total,
                epoch=micro / per_epoch,
                loss=sum(running) / len(running),
                learning_rate=scheduler.get_last_lr()[0],
                **({"memory_gb": peak} if peak else {}),
            )
            running = []
        synchronize(device)
        model.eval()
        if validation:
            metrics = evaluate_examples(
                tokenizer,
                model,
                device,
                validation,
                manifest,
                batch_size=eval_batch,
                max_length=max_length,
                report=report,
            )
            history.append(
                {
                    "epoch": epoch + 1,
                    **{k: metrics.get(k) for k in ("ops_exact", "content_f1")},
                }
            )
            report.evaluation("validation", metrics, epoch=epoch + 1, step=step)

    model.eval()
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    release(device)
    # Merge first: the "after" score is then that of the model as saved.
    merged = model.merge_and_unload()
    merged.eval()
    after = evaluate_examples(
        tokenizer,
        merged,
        device,
        held_out_examples,
        manifest,
        batch_size=eval_batch,
        max_length=max_length,
        report=report,
        label="Scoring the trained model on held-out examples",
    )
    report.evaluation("after", after)

    report.status("Saving the model")
    model_dir = out_dir / "model"
    merged.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    saved = mm.ManagerManifest.from_dict(
        {
            **manifest.to_dict(),
            "base_model": config.get("original_base_model") or config["base_model"],
            "run_id": str(config.get("run_id") or ""),
            "trained_at": utcnow(),
            "metrics": {
                key: after.get(key)
                for key in ("count", *mm.METRICS)
                if after.get(key) is not None
            },
        }
    )
    saved.save(model_dir)
    return {
        "metrics_before": before,
        "metrics_after": after,
        "model_dir": str(model_dir),
        "history": history,
        "device": device,
        "lora_targets": targets,
        "peak_memory_gb": peak or None,
    }


__all__ = [
    "DEFAULTS",
    "LFM3_TARGETS",
    "answer_all",
    "completion_loss",
    "defaults_for",
    "evaluate_examples",
    "example_of",
    "load",
    "lora_targets",
    "pair_text",
    "train",
]
