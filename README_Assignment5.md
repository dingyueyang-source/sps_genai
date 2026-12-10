# Assignment 5: From Generation to Reasoning

## Method

GPT-2 was first fine-tuned on 199 SQuAD training examples following the Module 9 quick-run approach.

The fine-tuned model was then post-trained using REINFORCE with a reward baseline. The target format is a single-line answer beginning with a capital letter or digit and ending with a period.

The reward also includes answer-level token F1 to encourage answer correctness. The last two transformer blocks and final layer normalization were updated over 100 training steps, with four sampled responses per step.

## Results

Evaluation was conducted on the same 24 held-out SQuAD validation examples before and after reinforcement learning.

| Metric | Before RL | After RL |
|---|---:|---:|
| Average reward | 2.3542 | 4.8045 |
| Format accuracy | 4.17% | 62.50% |
| Average token F1 | 0.5521 | 0.4648 |

Format compliance improved substantially, although answer F1 decreased.

## Reproduction

From the repository root:

```bash
uv pip install torch "transformers>=4.50,<5" "datasets>=3,<5" tqdm
uv run --no-sync python assignment5/train_sft.py
uv run --no-sync python assignment5/train_rl.py
```

Model checkpoints are stored outside the repository. Evaluation results and reward history are available in `assignment5/rl_results.json`.
