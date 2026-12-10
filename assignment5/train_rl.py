import os
import re
import json
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(min(8, os.cpu_count() or 1))

checkpoint = "../checkpoints/gpt2-squad"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint)
tokenizer.pad_token = tokenizer.eos_token
model.eval()

dataset = load_dataset("rajpurkar/squad")

def build_prompt(row):
    return (
        f"Context: {row['context']}\n"
        f"Question: {row['question']}\nAnswer:"
    )

def valid_prompt(row):
    return len(tokenizer.encode(build_prompt(row))) <= 350

train_data = dataset["train"].shuffle(seed=42).select(range(200, 500))
train_data = [row for row in train_data if valid_prompt(row)]

eval_data = dataset["validation"].shuffle(seed=42).select(range(40))
eval_data = [row for row in eval_data if valid_prompt(row)][:24]

def normalize(text):
    return re.findall(r"\w+", text.lower())

def answer_f1(prediction, reference):
    pred = normalize(prediction)
    gold = normalize(reference)

    if not pred or not gold:
        return 0.0

    overlap = sum((Counter(pred) & Counter(gold)).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred)
    recall = overlap / len(gold)

    return 2 * precision * recall / (precision + recall)

def reward_function(answer, references):
    text = answer.strip()

    if not text or not any(c.isalnum() for c in text):
        return -2.0

    reward = 0.0

    if text[0].isupper() or text[0].isdigit():
        reward += 1.0

    if "\n" not in text:
        reward += 0.5

    if text.endswith("."):
        reward += 3.0

    reward += 2.0 * max(answer_f1(text, ref) for ref in references)

    return reward

def format_correct(answer):
    text = answer.strip()
    return bool(
        text
        and (text[0].isupper() or text[0].isdigit())
        and "\n" not in text
        and text.endswith(".")
    )

@torch.no_grad()
def evaluate():
    model.eval()
    results = []

    for row in tqdm(eval_data, desc="Evaluation"):
        inputs = tokenizer(build_prompt(row), return_tensors="pt")

        output = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

        answer = tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        refs = row["answers"]["text"]

        results.append({
            "question": row["question"],
            "reference": refs[0],
            "answer": answer,
            "reward": reward_function(answer, refs),
            "format_correct": format_correct(answer),
            "f1": max(answer_f1(answer, ref) for ref in refs)
        })

    n = len(results)

    return {
        "samples": n,
        "average_reward": sum(r["reward"] for r in results) / n,
        "format_accuracy": sum(r["format_correct"] for r in results) / n,
        "average_f1": sum(r["f1"] for r in results) / n,
        "examples": results
    }

print("Evaluating the model before RL...")
before = evaluate()

for param in model.parameters():
    param.requires_grad = False

for block in model.transformer.h[-2:]:
    for param in block.parameters():
        param.requires_grad = True

for param in model.transformer.ln_f.parameters():
    param.requires_grad = True

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=1e-4)

history = []
num_steps = 100
samples_per_prompt = 4
eos = tokenizer.eos_token_id

progress = tqdm(range(num_steps), desc="REINFORCE")

for step in progress:
    row = random.choice(train_data)

    prompt_ids = tokenizer(
        build_prompt(row), return_tensors="pt"
    )["input_ids"]

    prompt_length = prompt_ids.shape[1]
    prompts = prompt_ids.repeat(samples_per_prompt, 1)

    with torch.no_grad():
        sequences = model.generate(
            prompts,
            attention_mask=torch.ones_like(prompts),
            max_new_tokens=16,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=eos,
            eos_token_id=eos
        )

    actions = sequences[:, prompt_length:]

    answers = tokenizer.batch_decode(
        actions, skip_special_tokens=True
    )

    rewards = torch.tensor([
        reward_function(answer, row["answers"]["text"])
        for answer in answers
    ], dtype=torch.float32)

    advantages = rewards - rewards.mean()

    hidden = model.transformer(
        input_ids=sequences,
        use_cache=False
    ).last_hidden_state

    logits = model.lm_head(
        hidden[:, prompt_length - 1:-1, :]
    )

    log_probs = -F.cross_entropy(
        logits.transpose(1, 2),
        actions,
        reduction="none"
    )

    eos_count = (actions == eos).long().cumsum(dim=1)
    mask = (eos_count - (actions == eos).long() == 0).float()

    sequence_log_probs = (log_probs * mask).sum(dim=1)

    loss = -(sequence_log_probs * advantages).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()

    history.append({
        "step": step + 1,
        "loss": loss.item(),
        "mean_reward": rewards.mean().item()
    })

    progress.set_postfix(
        reward=round(sum(h["mean_reward"] for h in history[-10:]) / len(history[-10:]), 3)
    )

print("Evaluating the model after RL...")
after = evaluate()

save_path = "../checkpoints/gpt2-squad-rl"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

results = {
    "target_format": "Single line, starting with a capital letter or digit, ending with a period.",
    "algorithm": "REINFORCE with reward baseline",
    "training_steps": num_steps,
    "samples_per_prompt": samples_per_prompt,
    "before_rl": before,
    "after_rl": after,
    "training_history": history
}

Path("assignment5/rl_results.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nBefore RL:")
print("Average reward:", round(before["average_reward"], 4))
print("Format accuracy:", round(before["format_accuracy"] * 100, 2), "%")
print("Average F1:", round(before["average_f1"], 4))

print("\nAfter RL:")
print("Average reward:", round(after["average_reward"], 4))
print("Format accuracy:", round(after["format_accuracy"] * 100, 2), "%")
print("Average F1:", round(after["average_f1"], 4))

print("\nResults saved to assignment5/rl_results.json")
