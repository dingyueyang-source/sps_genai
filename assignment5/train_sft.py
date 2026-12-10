import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from tqdm import tqdm

torch.manual_seed(42)
torch.set_num_threads(min(8, os.cpu_count() or 1))

model_id = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(model_id)
model.config.use_cache = False

dataset = load_dataset("rajpurkar/squad", split="train")
dataset = dataset.shuffle(seed=42).select(range(200))

examples = []

for row in dataset:
    prompt = f"Context: {row['context']}\nQuestion: {row['question']}\nAnswer:"
    answer = " " + row["answers"]["text"][0]

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    answer_ids.append(tokenizer.eos_token_id)

    if len(prompt_ids) + len(answer_ids) > 384:
        continue

    examples.append({
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids
    })

def collate(batch):
    length = max(len(x["input_ids"]) for x in batch)

    return {
        "input_ids": torch.tensor([
            x["input_ids"] + [tokenizer.pad_token_id] * (length - len(x["input_ids"]))
            for x in batch
        ]),
        "attention_mask": torch.tensor([
            [1] * len(x["input_ids"]) + [0] * (length - len(x["input_ids"]))
            for x in batch
        ]),
        "labels": torch.tensor([
            x["labels"] + [-100] * (length - len(x["labels"]))
            for x in batch
        ])
    }

loader = DataLoader(examples, batch_size=4, shuffle=True, collate_fn=collate)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.0)
scheduler = get_linear_schedule_with_warmup(
    optimizer, int(0.05 * len(loader)), len(loader)
)

model.train()
losses = []

print(f"Training examples: {len(examples)}")

for batch in tqdm(loader, desc="Module 9 Fine-tuning"):
    optimizer.zero_grad()
    loss = model(**batch).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    losses.append(loss.item())

model.config.use_cache = True
model.eval()

save_path = "../checkpoints/gpt2-squad"
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print(f"Average training loss: {sum(losses) / len(losses):.4f}")
print(f"Model saved to: {save_path}")
