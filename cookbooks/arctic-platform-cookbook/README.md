**Arctic Platform** is a modular framework for LLM post-training that unifies RL training and inference engines behind a composable Python client. It provides a high-throughput RL backend with automatic prompt deduplication (ZoRRo Train), forest cascade attention for efficient sampling (ZoRRo Inference), and seamless weight synchronization across distributed training, log-prob, and sampling engines.

This cookbook demonstrates core Arctic Platform workflows: spinning up an inference server, generating completions, syncing model weights during RL training, and running concurrent rollout + trainer loops. Every recipe uses real Arctic Platform APIs and is ready to copy-paste into your environment.

## How to start an Arctic inference server and generate completions

You need to load a language model onto a GPU-backed inference server and generate text from prompts. This is the first step for serving models or running rollouts in an RL pipeline.

**Prerequisites**
- arctic_platform installed: pip install arctic_platform
- arctic_inference installed with server extras: pip install arctic_inference[server]
- GPU node accessible (or localhost for testing)

```python
#!/usr/bin/env python3
"""Start an Arctic inference server, load a model, and generate completions."""

import logging
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig, InferenceServerConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# 1. Create the client pointing to your inference server
#    (Start the server first: arctic_inference_server --host 0.0.0.0 --port 8000)
config = ArcticRLClientConfig(
    inference=InferenceServerConfig(host="localhost", port=8000)
)
client = ArcticRLClient(config)

# 2. Load a model on the server
log.info("Loading model...")
init_response = client.init_model({
    "model": "Qwen/Qwen3-0.6B",
    "tensor_parallel_size": 1,
    "quantization": "fp8",
    "max_model_len": 2048,
})
model_id = init_response["model_id"]
log.info(f"Model loaded: {model_id}")

# 3. Generate text from prompts
prompts = [
    "Explain quantum entanglement in one sentence.",
    "Write a Python function to reverse a string.",
]
results = client.generate(
    prompts=prompts,
    sampling_params={
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 128,
    },
)

for i, r in enumerate(results):
    text = r.get("text", r.get("outputs", [{}])[0].get("text", ""))
    log.info(f"Prompt {i} response:\n{text}\n")

# 4. Check server status
status = client.status()
log.info(f"Server status: {status}")

# 5. Shut down the model when done
client.shutdown_model(model_id)
log.info("Model shut down.")
```

**Step 1**: We construct an `ArcticRLClient` with an `InferenceServerConfig` pointing to the host and port where your Arctic inference server is running. Start the server first with `arctic_inference_server --host 0.0.0.0 --port 8000` (requires `arctic_inference[server]` installed).

**Step 2**: `client.init_model()` tells the server to load a HuggingFace model (here `Qwen/Qwen3-0.6B`) with the specified tensor parallelism, quantization, and max sequence length. The server returns a `model_id` that you use for subsequent operations.

**Step 3**: `client.generate()` sends a batch of prompts to the loaded model and returns completions. The `sampling_params` dict controls temperature, top-p, and token budget — all standard vLLM sampling knobs.

**Step 4**: `client.status()` queries the server's health and loaded models.

**Step 5**: `client.shutdown_model()` releases GPU memory when you're done. Always clean up to avoid resource leaks in long-running workflows.

**Expected output**

```
INFO Model loaded: <uuid>
INFO Prompt 0 response:
Quantum entanglement is a phenomenon where two particles become correlated such that the state of one instantaneously influences the state of the other, regardless of distance.

INFO Prompt 1 response:
```python
def reverse_string(s):
    return s[::-1]
```

INFO Server status: {'status': 'ready', 'models': ['<uuid>']}
INFO Model shut down.
```

**Gotchas**
- The inference server must be started separately before running this script — it does not auto-start.
- If you see 'connection refused', verify the server is running and reachable at the specified host:port.
- Quantization options (fp8, int8, etc.) depend on your GPU's compute capability; consult vLLM docs for compatibility.

## How to sync updated model weights from trainer to sampler in an RL loop

During RL training you update the model's weights via gradient descent, and you need the sampling engine to generate completions with the new policy. Weight syncing pushes the trained weights to the sampler so rollouts reflect the latest model.

**Prerequisites**
- arctic_platform installed: pip install arctic_platform
- Multi-GPU node or multiple nodes (or use backend='local' for single-GPU testing)
- transformers installed for tokenizer access

```python
#!/usr/bin/env python3
"""Train a model for multiple steps, sync weights to the sampler, and verify updated generations."""

import logging
from transformers import AutoTokenizer
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def make_overfit_batch(tokenizer_name, target="ARCTIC ARCTIC ARCTIC", n=4):
    """Build a batch that trains the model to always output a repeated phrase."""
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    prefixes = ["The meaning of life is", "Once upon a time", "The capital of France is", "Tell me about"]
    texts = [f"{p} {target}" for p in prefixes[:n]]
    encoded = tokenizer(texts, return_tensors="pt", padding=True)
    encoded["labels"] = encoded["input_ids"].clone()
    encoded["labels"][encoded["input_ids"] == tokenizer.pad_token_id] = -100
    return dict(encoded)

# 1. Create client with local backend (launches in-process training + sampling engines)
config = ArcticRLClientConfig(
    model_name="Qwen/Qwen3-0.6B",
    training_gpus=1,
    sampling_gpus=1,
    log_prob_gpus=1,
)
client = ArcticRLClient(config)
log.info("Client ready.")

prompts = ["The meaning of life is", "Once upon a time"]
sampling_params = {"max_tokens": 32, "temperature": 0.0}

# 2. Generate with the initial policy
log.info("Generating with initial policy...")
initial_results = client.generate(prompts, sampling_params=sampling_params)
for i, r in enumerate(initial_results):
    log.info(f"Initial prompt {i}: {r['text'][:80]}")

# 3. Train the model to overfit on a specific target phrase
batch = make_overfit_batch("Qwen/Qwen3-0.6B", n=2)
log.info("Training for 10 steps...")
for step in range(10):
    fwd = client.fwd_bwd(batch)
    client.step()
    if step % 5 == 0:
        log.info(f"Step {step}: loss={fwd['avg_loss']:.4f}")

# 4. Sync the updated weights to the sampling engine
log.info("Syncing weights to sampler...")
client.sync_weights()
log.info("Weights synced.")

# 5. Generate again with the updated policy
log.info("Generating with updated policy...")
updated_results = client.generate(prompts, sampling_params=sampling_params)
for i, r in enumerate(updated_results):
    log.info(f"Updated prompt {i}: {r['text'][:80]}")

client.shutdown()
log.info("Done.")
```

**Step 1**: We create an `ArcticRLClient` with `backend='local'` (the default), which launches a DeepSpeed training engine and a vLLM sampling engine on separate GPUs (or fractional resources if `colocate=True`). The client manages both engines under the hood.

**Step 2**: We call `client.generate()` to sample completions from the initial (untrained) policy. This establishes a baseline.

**Step 3**: We run a training loop that calls `client.fwd_bwd(batch)` to compute loss and gradients, then `client.step()` to update the model weights. The `make_overfit_batch` helper builds a batch that forces the model to always output "ARCTIC ARCTIC ARCTIC", so the loss should drop quickly.

**Step 4**: After training, we call `client.sync_weights()`. This transfers the updated model parameters from the training engine to the sampling engine via NCCL or CUDA-IPC (depending on colocation). The sampler now holds the new policy.

**Step 5**: We generate again with the same prompts. If the sync worked, the outputs should now reflect the trained behavior (repeating "ARCTIC").

**Why this matters**: In RL training (PPO/GRPO), the sampler must use the latest policy to generate on-policy rollouts. Without syncing, the sampler would keep using stale weights, breaking the RL algorithm.

**Expected output**

```
INFO Client ready.
INFO Generating with initial policy...
INFO Initial prompt 0: The meaning of life is a question that has puzzled philosophers...
INFO Initial prompt 1: Once upon a time, in a small village nestled between...
INFO Training for 10 steps...
INFO Step 0: loss=3.4521
INFO Step 5: loss=0.1234
INFO Syncing weights to sampler...
INFO Weights synced.
INFO Generating with updated policy...
INFO Updated prompt 0: ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC
INFO Updated prompt 1: ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC
INFO Done.
```

**Gotchas**
- If you see no change in outputs after sync_weights, check that the training loss actually decreased — if the batch is invalid or the learning rate is zero, weights won't update.
- sync_weights is a blocking call; it can take a few seconds on large models.
- The local backend auto-detects available GPUs; if you have fewer GPUs than training_gpus + sampling_gpus, reduce the counts or enable colocation.

## How to run concurrent rollout and training workers with Arctic RL

In asynchronous RL (like async PPO), you want one thread generating rollouts (prompts → completions → log-probs) while another thread trains on those rollouts. Both hit the same Arctic RL client concurrently. This recipe shows the thread-safe pattern.

**Prerequisites**
- arctic_platform installed
- transformers installed
- Multi-GPU setup (or reduce gpu counts for single-GPU testing)

```python
#!/usr/bin/env python3
"""Concurrent rollout and training workers sharing one ArcticRLClient."""

import logging
import queue
import threading
import torch
from transformers import AutoTokenizer
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(threadName)s] %(message)s")
log = logging.getLogger(__name__)

def rollout_worker(client, prompts, sampling_params, rollout_queue, stop):
    """Generate completions + log-probs and push to queue."""
    gen_id = 0
    while not stop.is_set():
        log.info("Generating rollout...")
        results = client.generate(prompts, sampling_params=sampling_params)
        completions = [r["text"] for r in results]
        lp = client.log_probs(prompts, completions=completions)["results"]
        gen_id += 1
        rollout_queue.put({"id": gen_id, "prompts": prompts, "completions": completions, "log_probs": lp})
        log.info(f"Produced rollout #{gen_id}")

def trainer_worker(client, tokenizer, rollout_queue, stop, train_steps):
    """Consume rollouts, train, and sync weights periodically."""
    for step in range(1, train_steps + 1):
        if stop.is_set():
            break
        try:
            rollout = rollout_queue.get(timeout=5.0)
        except queue.Empty:
            continue
        texts = [p + c for p, c in zip(rollout["prompts"], rollout["completions"])]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        b, s = ids.shape
        old_lp = rollout["log_probs"].float()
        if old_lp.shape[1] == s - 1:
            old_lp = torch.cat([old_lp, old_lp.new_zeros(b, 1)], dim=1)
        loss_mask = mask.bool()
        loss_mask[:, -1] = False
        adv = torch.randn(b, s) * loss_mask.float() * 0.01
        batch = {
            "args": (),
            "kwargs": {"input_ids": ids, "attention_mask": mask},
            "context": {"input_ids": ids, "old_log_probs_shifted": old_lp, "advantages": adv, "loss_mask": loss_mask},
            "processing": {"post": ["compute_logprobs"], "loss_fn": "grpo", "config": {"eps_clip": 0.2}},
        }
        fwd = client.fwd_bwd(batch)
        client.step()
        log.info(f"Consumed rollout #{rollout['id']}, trained step {step}/{train_steps}, loss={fwd['avg_loss']:.4f}")
        if step % 5 == 0:
            log.info("Syncing weights...")
            client.sync_weights()

# Main
config = ArcticRLClientConfig(
    model_name="Qwen/Qwen3-0.6B",
    training_gpus=1,
    sampling_gpus=1,
    log_prob_gpus=1,
)
client = ArcticRLClient(config)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = ["The meaning of life is", "Once upon a time"]
sampling_params = {"max_tokens": 64, "temperature": 0.7}
rollout_queue = queue.Queue(maxsize=2)
stop = threading.Event()

rollout_thread = threading.Thread(target=rollout_worker, args=(client, prompts, sampling_params, rollout_queue, stop), name="Rollout")
trainer_thread = threading.Thread(target=trainer_worker, args=(client, tokenizer, rollout_queue, stop, 10), name="Trainer")

rollout_thread.start()
trainer_thread.start()
trainer_thread.join()
stop.set()
rollout_thread.join()

client.shutdown()
log.info("Done.")
```

**rollout_worker**: Runs in a loop, calling `client.generate()` to sample completions and `client.log_probs()` to compute old policy log-probs. Each rollout is pushed to a thread-safe queue.

**trainer_worker**: Pulls rollouts from the queue, constructs a training batch (with fake advantages for this demo), calls `client.fwd_bwd()` + `client.step()` to update weights, and syncs every 5 steps.

**Thread safety**: `ArcticRLClient` is thread-safe — generate, fwd_bwd, and sync_weights can be called concurrently from different threads. The underlying Ray or HTTP transport serializes requests.

**Why this pattern**: Async RL keeps the sampler busy generating new rollouts while the trainer processes old ones, maximizing GPU utilization. The queue acts as a buffer so neither worker blocks the other.

**Batch format**: The trainer builds a dict with `args`, `kwargs`, `context`, and `processing` keys. `kwargs` holds the model inputs (input_ids, attention_mask). `context` holds RL-specific tensors (old log-probs, advantages, loss mask). `processing` specifies the loss function (here "grpo" for GRPO-style training). This schema matches what Arctic RL expects for a forward/backward pass.

**Expected output**

```
[Rollout] Generating rollout...
[Rollout] Produced rollout #1
[Trainer] Consumed rollout #1, trained step 1/10, loss=2.3456
[Rollout] Generating rollout...
[Rollout] Produced rollout #2
[Trainer] Consumed rollout #2, trained step 2/10, loss=2.1234
...
[Trainer] Syncing weights...
[Trainer] Consumed rollout #5, trained step 5/10, loss=1.8765
...
[Trainer] Consumed rollout #10, trained step 10/10, loss=1.2345
Done.
```

**Gotchas**
- If the rollout thread fills the queue faster than the trainer consumes, generate calls will block once the queue is full (maxsize=2 here).
- If you see 'queue.Empty' timeouts, the rollout thread is slower than the trainer — reduce train_steps or increase rollout frequency.
- The fake advantages (torch.randn) in this demo are just to make the example runnable; in real RL you compute advantages from actual rewards.

## How to extract SQL from a model response and validate format

When fine-tuning a model for text-to-SQL tasks (like BIRD), the model's response often wraps the SQL in markdown code blocks or JSON. You need to extract the actual SQL query and validate that the response follows the expected format (e.g., <think>...</think> structure).

**Prerequisites**
- arctic_platform installed (the extraction logic lives in recipes/rl/verl/txt2sql/bird_reward.py)

```python
#!/usr/bin/env python3
"""Extract SQL from a model response and validate the response format."""

import re
import json

def extract_sql(response: str) -> str:
    """Extract SQL from model response, trying multiple extraction strategies."""
    # 1. Split on </think> to isolate the answer portion
    if "</think>" in response:
        answer_part = response.split("</think>", 1)[1]
    else:
        answer_part = response

    # 2. Try ```sql ... ``` blocks (last valid block)
    pattern = r"```sql\s*(.*?)\s*```"
    sql_blocks = re.findall(pattern, answer_part, re.DOTALL)
    for block in reversed(sql_blocks):
        if len(block.strip()) > 6:
            return block.strip()

    # 3. Try generic ``` ... ``` blocks containing SELECT
    blocks = re.findall(r"```\s*(.*?)\s*```", answer_part, re.DOTALL)
    for block in reversed(blocks):
        if "SELECT" in block.upper() and len(block.strip()) > 6:
            return block.strip()

    # 4. Try ```json { "sql": "..." } ``` blocks
    block = re.search(r"```\s*json(.*?)```", answer_part, re.DOTALL)
    if block is not None:
        json_str = block.group(1)
        idx_left = json_str.rfind("{")
        idx_right = json_str.find("}")
        if idx_left != -1 and idx_right != -1:
            json_str = json_str[idx_left : idx_right + 1]
            try:
                return json.loads(json_str.replace("\\n", "\n").replace("\\'", "'"), strict=False).get("sql", "")
            except Exception:
                pass

    # 5. Fallback: extract raw SELECT statement
    match = re.search(r"(SELECT\s+.+?)(?:\n\n|$)", answer_part, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return ""

def validate_response_format(response: str) -> bool:
    """Check that response has exactly one <think>...</think> pair, properly nested."""
    start_positions = [m.start() for m in re.finditer(r"<think>", response)]
    end_positions = [m.start() for m in re.finditer(r"</think>", response)]
    if len(start_positions) != 1 or len(end_positions) != 1:
        return False
    return start_positions[0] < end_positions[0]

# Example usage
response1 = """<think>The user wants the top 5 customers by revenue.</think>
```sql
SELECT customer_id, SUM(revenue) AS total
FROM sales
GROUP BY customer_id
ORDER BY total DESC
LIMIT 5;
```"""

response2 = """<think>Need to join orders and customers.</think>
SELECT * FROM orders WHERE status = 'shipped';
"""

response3 = """<think>Invalid format</think><think>duplicate tags</think>
SELECT 1;
"""

for i, resp in enumerate([response1, response2, response3], 1):
    sql = extract_sql(resp)
    valid = validate_response_format(resp)
    print(f"Response {i}:")
    print(f"  Valid format: {valid}")
    print(f"  Extracted SQL: {sql[:80] if sql else '(none)'}\n")
```

**extract_sql**: This function implements a multi-stage extraction pipeline (matching the BIRD RL reward logic in `recipes/rl/verl/txt2sql/bird_reward.py`):

1. Split on `</think>` to isolate the answer portion (reasoning is in the `<think>` block).
2. Search for SQL inside ` ```sql ... ``` ` markdown blocks (prefer the last valid block).
3. Fall back to generic ` ``` ... ``` ` blocks that contain SELECT.
4. Try ` ```json { "sql": "..." } ``` ` blocks (for JSON-formatted responses).
5. As a last resort, extract a raw SELECT statement from the text.

**validate_response_format**: Ensures the response has exactly one `<think>` and one `</think>` tag, with `<think>` appearing before `</think>`. This enforces the chain-of-thought format expected by many text-to-SQL prompts.

**Why this matters**: In RL training for text-to-SQL, the reward function needs to extract the predicted SQL query from the model's free-form response and compare it to the gold query. Robust extraction handles the variety of formats models produce (markdown, JSON, raw SQL). Format validation provides a "format bonus" reward signal — even if the SQL is wrong, a properly formatted response gets partial credit.

**Expected output**

```
Response 1:
  Valid format: True
  Extracted SQL: SELECT customer_id, SUM(revenue) AS total
FROM sales
GROUP BY customer_id
ORD

Response 2:
  Valid format: True
  Extracted SQL: SELECT * FROM orders WHERE status = 'shipped';

Response 3:
  Valid format: False
  Extracted SQL: SELECT 1;
```

**Gotchas**
- If the model outputs multiple code blocks, extract_sql picks the last valid one — make sure your prompt encourages a single final answer.
- The JSON extraction (step 4) uses strict=False to tolerate trailing commas and other JSON quirks; this can silently accept malformed JSON.
- validate_response_format only checks tag count and order, not the content inside <think>. If you need semantic validation, add custom checks.

## How to download and prepare GSM8K for RL training with verl

You want to train a model on GSM8K (grade-school math) using RL. The dataset needs to be converted to verl's parquet schema with prompt/ground-truth pairs before training.

**Prerequisites**
- datasets installed: pip install datasets
- Write access to output directory (default ~/data/gsm8k)

```python
#!/usr/bin/env python3
"""Download GSM8K from HuggingFace and save as verl-compatible parquets."""

import argparse
import os
import re
from datasets import load_dataset

DATA_SOURCE = "openai/gsm8k"
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'

def extract_solution(answer_raw: str) -> str:
    """Pull the gold numeric answer out of a GSM8K `#### <number>` answer field."""
    match = re.search(r"#### (\-?[0-9\.\,]+)", answer_raw)
    if match is None:
        raise ValueError(f"No '#### <answer>' found in: {answer_raw!r}")
    return match.group(0).split("#### ")[1].replace(",", "")

def make_row(example, idx, split):
    """Convert a GSM8K example to verl's schema."""
    question_raw = example["question"]
    answer_raw = example["answer"]
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": question_raw + " " + INSTRUCTION}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": extract_solution(answer_raw)},
        "extra_info": {
            "split": split,
            "index": idx,
            "answer": answer_raw,
            "question": question_raw,
        },
    }

def download_and_save(output_dir: str):
    output_dir = os.path.expanduser(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    dataset = load_dataset(DATA_SOURCE, "main")
    for split in ("train", "test"):
        ds = dataset[split].map(
            lambda ex, idx: make_row(ex, idx, split),
            with_indices=True,
            remove_columns=dataset[split].column_names,
        )
        out_path = os.path.join(output_dir, f"{split}.parquet")
        ds.to_parquet(out_path)
        print(f"Saved: {out_path} ({len(ds)} rows)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="~/data/gsm8k")
    args = parser.parse_args()
    download_and_save(args.output_dir)
```

**extract_solution**: GSM8K answers are formatted as a chain-of-thought explanation followed by `#### <number>`. We extract just the numeric answer (removing commas) to use as the ground truth for reward computation.

**make_row**: Transforms each GSM8K example into verl's standard schema:
- `data_source`: identifies the dataset (verl uses this to select the correct built-in reward function).
- `prompt`: a chat-formatted list with one user message (question + instruction).
- `ability`: a category tag ("math" here).
- `reward_model`: tells verl to use its rule-based GSM8K reward (exact match on the numeric answer).
- `extra_info`: stores metadata for debugging and analysis.

**download_and_save**: Loads the HuggingFace GSM8K dataset, maps each example through `make_row`, and writes train/test splits as parquet files. Verl's data loaders expect this parquet format.

**Why this matters**: Verl (and other RL frameworks) need a consistent data schema so they can load prompts, sample completions, and compute rewards in a unified pipeline. This script bridges the gap between HuggingFace's raw dataset format and verl's RL-ready schema.

**Expected output**

```
Saved: /home/user/data/gsm8k/train.parquet (7473 rows)
Saved: /home/user/data/gsm8k/test.parquet (1319 rows)
```

**Gotchas**
- If extract_solution raises an error, a GSM8K example is missing the '#### <answer>' marker — this should never happen with the official dataset, but custom splits might break the format.
- The instruction prompt ('Let's think step by step...') is critical for chain-of-thought reasoning; changing it can degrade model performance.
- Verl's built-in GSM8K reward looks for data_source='openai/gsm8k' — if you rename it, you'll need a custom reward function.

## FAQ

### What is the difference between the local backend and the dss-platform backend?

The local backend launches training, sampling, and log-prob engines in-process (or via Ray on localhost), ideal for single-node prototyping. The dss-platform backend connects to a remote DSS stack (a distributed server + device managers), allowing you to scale across multiple nodes. Use local for development and testing; use dss-platform for production multi-node RL training.

### When should I call sync_weights?

Call sync_weights after updating the model's parameters (via fwd_bwd + step) and before generating new rollouts. In PPO/GRPO, you typically sync every N training steps or at the end of each iteration. Syncing ensures the sampling engine uses the latest policy.

### How do I reduce memory usage when training on long contexts?

Enable ZoRRo Train via the RL config (zorro_train.enable=True). ZoRRo automatically deduplicates shared prompt tokens across samples, cutting memory and compute for long-context RL tasks like text-to-SQL or QA.

### Can I use Arctic Platform with frameworks other than verl or SkyRL?

Yes — Arctic Platform is framework-agnostic. Any Python-based RL framework can integrate by creating an ArcticRLClient and calling generate, fwd_bwd, step, and sync_weights. Integrations with TRL, Axolotl, and others are in progress.

### What happens if I call generate while sync_weights is in progress?

sync_weights is a blocking call; generate will queue and execute once the sync completes. If you need concurrent sampling during weight sync, consider a double-buffered sampler pattern (swap between two sampling engines).

## Key takeaways

- Arctic Platform unifies RL training and inference engines behind a single Python client, handling DeepSpeed, vLLM, and weight synchronization automatically.
- ZoRRo Train deduplicates shared prompt tokens during forward/backward passes, dramatically reducing memory and compute for long-context RL tasks.
- sync_weights transfers updated model parameters from the trainer to the sampler, ensuring on-policy rollouts in PPO/GRPO loops.
- The local backend is ideal for single-node prototyping; the dss-platform backend scales to multi-node clusters.
- Arctic Platform integrates into existing RL frameworks (verl, SkyRL, etc.) without replacing them — the framework owns the training loop, Arctic provides the compute engines.
- SQL extraction and format validation are critical for text-to-SQL RL: robust extraction handles markdown/JSON/raw SQL, and format validation provides partial credit for well-structured responses.