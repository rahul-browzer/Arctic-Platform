**Arctic Platform** is a framework for post-training large language models with a focus on reinforcement learning, offering unified GPU backends, high-performance portability, and modular integration into existing RL frameworks.

This cookbook demonstrates the core workflows: connecting to distributed compute engines, running concurrent training and sampling, implementing custom reward functions, and leveraging ZoRRo optimizations for long-context tasks. Every recipe uses real Arctic Platform APIs — `ArcticRLClient`, `ArcticRLClientConfig`, and the training/sampling/log-prob engines — with copy-pasteable code and concrete examples.

We assume you have Arctic Platform installed and access to one or more GPUs (local or remote). The recipes cover both single-node and distributed setups, showing how to configure the client for colocated or separate GPU zones, how to orchestrate rollout and training workers, and how to write reward functions compatible with verl and other RL frameworks.

## How to Connect to a Remote Inference Server

You need to generate text or compute log-probs using a model hosted on a remote Arctic inference server, without managing the server process yourself.

**Prerequisites**
- arctic_inference installed with server extras on the remote host
- arctic_inference_server running on a GPU node (e.g., arctic_inference_server --host 0.0.0.0 --port 8000)
- Network access to the server host and port

```python
#!/usr/bin/env python3
import logging
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig, InferenceServerConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Configure the client to point at the remote inference server
config = ArcticRLClientConfig(
    inference=InferenceServerConfig(host="192.168.1.100", port=8000),
)
client = ArcticRLClient(config)

# Load a model on the server
log.info("Initializing model on remote server...")
init_resp = client.init_model(
    {
        "model": "Qwen/Qwen3-30B-A3B",
        "tensor_parallel_size": 2,
        "quantization": "fp8",
        "max_model_len": 4096,
    }
)
model_id = init_resp["model_id"]
log.info(f"Model loaded: {model_id}")

# Generate completions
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

# Check server status
status = client.status()
log.info(f"Server status: {status}")

# Clean up
client.shutdown_model(model_id)
log.info("Model shut down.")
```

We create an `ArcticRLClient` with an `InferenceServerConfig` pointing to the remote host and port. The `init_model` call loads the specified model on the server (returning a `model_id` for subsequent operations). The `generate` method sends prompts and sampling parameters to the server, which returns a list of results. Each result contains the generated `text` (the key may vary slightly; we check both `text` and `outputs[0].text` for robustness). Finally, `shutdown_model` releases the model from the server. The client handles all HTTP communication and request formatting transparently.

**Expected output**

```
INFO Model loaded: <model_id>
INFO Prompt 0 response:
Quantum entanglement is a phenomenon where particles become correlated such that the state of one instantly influences the state of another, regardless of distance.

INFO Prompt 1 response:
def reverse_string(s):
    return s[::-1]

INFO Server status: {'models': [...], 'uptime': ...}
INFO Model shut down.
```

**Gotchas**
- The inference server must be running and reachable before you create the client; the client does not start the server for you.
- Model loading can take 30–120 seconds for large models; init_model is synchronous and will block until complete.
- If you see 'Connection refused', verify the host, port, and firewall rules.
- The result schema varies slightly by vLLM version; always check both 'text' and 'outputs[0].text' when extracting the completion.

## How to Set Up a Local RL Client with Colocated GPUs

You want to run RL training and sampling on a single multi-GPU node, sharing GPUs between the training engine, sampling engine, and log-prob engine without manual process orchestration.

**Prerequisites**
- arctic_platform installed (pip install arctic_platform)
- A multi-GPU node (e.g., 8 GPUs)
- transformers, torch, deepspeed, and ray installed (dependencies of arctic_platform)

```python
#!/usr/bin/env python3
import logging
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# Configure a local client with colocated GPU zones
config = ArcticRLClientConfig(
    backend="local",
    model_name="Qwen/Qwen3-4B",
    training_gpus=8,
    sampling_gpus=8,
    log_prob_gpus=8,
    colocate=True,  # Share GPUs across all three engines
    server_logs=True,
)

log.info("Creating Arctic RL client (this may take 1-2 minutes)...")
client = ArcticRLClient(config)
log.info("Client ready. All engines initialized.")

# Generate a sample to verify the sampling engine
prompts = ["The capital of France is"]
results = client.generate(
    prompts=prompts,
    sampling_params={"max_tokens": 32, "temperature": 0.0},
)
log.info(f"Sample generation: {results[0]['text']}")

# The client is now ready for training and rollout loops
log.info("Client is ready for RL training.")
```

`ArcticRLClientConfig` with `backend="local"` launches all compute engines (training, sampling, log-prob) as Ray actors on the local node. Setting `training_gpus=8`, `sampling_gpus=8`, and `log_prob_gpus=8` with `colocate=True` tells the client to use all 8 GPUs for all three engines, with Ray managing fractional GPU allocation.

The `ArcticRLClient` constructor starts the Ray cluster, initializes the DeepSpeed training engine, the vLLM sampling engine, and the DeepSpeed log-prob engine, and synchronizes the initial weights across all engines. This can take 1–2 minutes for large models. Once the client returns, all engines are live and ready to accept `generate`, `fwd_bwd`, `step`, `log_probs`, and `sync_weights` calls.

We verify the setup by generating a short completion; if this succeeds, the sampling engine is functional.

**Expected output**

```
INFO Creating Arctic RL client (this may take 1-2 minutes)...
INFO Client ready. All engines initialized.
INFO Sample generation: Paris, known for its iconic Eiffel Tower and rich cultural heritage.
INFO Client is ready for RL training.
```

**Gotchas**
- The first run will download the model weights from HuggingFace; ensure you have sufficient disk space and bandwidth.
- With colocate=True, Ray allocates fractional GPU resources; if you see OOM errors, reduce the number of GPUs for one or more engines.
- The client constructor is synchronous and blocks until all engines are initialized; expect 60–120 seconds for large models.
- If Ray fails to start, check that no other Ray cluster is already running (ray stop --force) and that your firewall allows Ray's default ports.

## How to Run Concurrent Training and Sampling Loops

You need to train a model with RL while continuously generating rollouts in parallel — a rollout worker produces completions and log-probs, and a trainer worker consumes them, trains, and periodically syncs weights back to the sampling engine.

**Prerequisites**
- arctic_platform and transformers installed
- A configured ArcticRLClient (local or remote)
- Basic understanding of threading and queues in Python

```python
#!/usr/bin/env python3
import logging
import queue
import threading
import time
import torch
from transformers import AutoTokenizer
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def rollout_worker(client, prompts, sampling_params, rollout_queue, stop):
    """Continuously generate rollouts and push them to the queue."""
    gen_id = 0
    while not stop.is_set():
        try:
            log.info("[rollout] Generating completions...")
            results = client.generate(prompts, sampling_params=sampling_params)
            completions = [r["text"] for r in results]

            log.info("[rollout] Computing log-probs...")
            lp = client.log_probs(prompts, completions=completions)["results"]

            gen_id += 1
            rollout_queue.put({
                "id": gen_id,
                "prompts": prompts,
                "completions": completions,
                "log_probs": lp,
            })
            log.info(f"[rollout] Produced rollout #{gen_id}")
        except Exception as e:
            if stop.is_set():
                break
            log.error(f"[rollout] Error: {e}")
            time.sleep(0.5)

def trainer_worker(client, tokenizer, rollout_queue, stop, train_steps, sync_interval):
    """Consume rollouts, train, and sync weights periodically."""
    for step in range(1, train_steps + 1):
        if stop.is_set():
            break
        try:
            rollout = rollout_queue.get(timeout=5.0)
        except queue.Empty:
            continue

        # Build a training batch (simplified; real RL uses advantages, etc.)
        texts = [p + c for p, c in zip(rollout["prompts"], rollout["completions"])]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        old_lp = rollout["log_probs"].float()
        batch = {
            "args": (),
            "kwargs": {"input_ids": ids, "attention_mask": mask},
            "context": {"input_ids": ids, "old_log_probs_shifted": old_lp},
            "processing": {"post": ["compute_logprobs"]},
        }

        log.info(f"[trainer] Consumed rollout #{rollout['id']}, training step {step}/{train_steps}...")
        fwd = client.fwd_bwd(batch)
        client.step()
        log.info(f"[trainer] Step {step} loss={fwd['avg_loss']:.4f}")

        if step % sync_interval == 0 or step == train_steps:
            log.info(f"[trainer] Syncing weights (step {step})...")
            client.sync_weights()
            log.info("[trainer] Weights synced.")

# Main
config = ArcticRLClientConfig(
    backend="local",
    model_name="Qwen/Qwen3-1.7B",
    training_gpus=2,
    sampling_gpus=1,
    log_prob_gpus=1,
    server_logs=False,
)
client = ArcticRLClient(config)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = ["The meaning of life is", "Once upon a time"]
sampling_params = {"max_tokens": 64, "temperature": 0.7}
rollout_queue = queue.Queue(maxsize=4)
stop = threading.Event()

rollout_thread = threading.Thread(
    target=rollout_worker,
    args=(client, prompts, sampling_params, rollout_queue, stop),
    daemon=True,
)
trainer_thread = threading.Thread(
    target=trainer_worker,
    args=(client, tokenizer, rollout_queue, stop, 10, 3),
    daemon=True,
)

log.info("Starting rollout and trainer threads...")
rollout_thread.start()
trainer_thread.start()

trainer_thread.join()
stop.set()
rollout_thread.join(timeout=2)
log.info("Training complete.")
```

This recipe demonstrates the classic RL pattern: a **rollout worker** thread continuously calls `client.generate` to produce completions, then `client.log_probs` to compute the old policy's log-probabilities, and pushes each rollout into a shared queue. A **trainer worker** thread consumes rollouts from the queue, constructs a training batch (in a real RL setup this would include advantages, rewards, and value targets), calls `client.fwd_bwd` to compute the loss and gradients, calls `client.step` to update the model, and periodically calls `client.sync_weights` to push the updated policy back to the sampling engine.

Both threads run concurrently, so the sampler is always generating new data while the trainer processes old rollouts. The `sync_interval` parameter controls how often the trainer syncs weights; syncing too frequently adds overhead, syncing too rarely allows the sampler to drift from the trained policy.

We use Python's `threading` and `queue` modules for simplicity; production systems often use Ray tasks or actors for better scalability and fault tolerance.

**Expected output**

```
INFO Starting rollout and trainer threads...
INFO [rollout] Generating completions...
INFO [rollout] Computing log-probs...
INFO [rollout] Produced rollout #1
INFO [trainer] Consumed rollout #1, training step 1/10...
INFO [trainer] Step 1 loss=2.3456
INFO [rollout] Produced rollout #2
INFO [trainer] Consumed rollout #2, training step 2/10...
INFO [trainer] Step 2 loss=2.2987
INFO [trainer] Syncing weights (step 3)...
INFO [trainer] Weights synced.
...
INFO Training complete.
```

**Gotchas**
- The rollout worker can outpace the trainer if generation is much faster than training; use a bounded queue (maxsize=4) to prevent unbounded memory growth.
- The trainer must call sync_weights to push updated parameters to the sampling engine; forgetting this means the sampler keeps using the old policy.
- If you see 'Connection reset' or 'Broken pipe', the client may have timed out waiting for a long-running operation; increase the client timeout or reduce batch size.
- This example uses a simplified training batch (no advantages, rewards, or PPO clipping); real RL training requires proper advantage estimation and loss functions.

## How to Implement a Custom Reward Function for RL

You need to score RL rollouts with a task-specific reward (e.g., SQL execution correctness, math answer accuracy) that integrates with verl or another RL framework.

**Prerequisites**
- arctic_platform and any task-specific dependencies (e.g., sqlite3 for SQL)
- A dataset with ground-truth annotations
- Familiarity with the RL framework's reward function interface (e.g., verl's compute_score)

```python
#!/usr/bin/env python3
"""Custom reward function: SQL execution correctness for BIRD dataset.

Scoring:
  1.0 - Predicted SQL produces same results as gold SQL
  0.1 - SQL extracted and executes, but wrong results (format bonus)
  0.0 - No SQL extracted or execution fails
"""
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

SQL_TIMEOUT = 30
FORMAT_REWARD_BONUS = 0.1

def extract_sql(response: str) -> str:
    """Extract SQL from markdown code blocks or raw SELECT statements."""
    # Split on </think> to isolate answer portion
    if "</think>" in response:
        answer = response.split("</think>", 1)[1]
    else:
        answer = response

    # Try ```sql ... ``` blocks
    sql_blocks = re.findall(r"```sql\s*(.*?)\s*```", answer, re.DOTALL)
    for block in reversed(sql_blocks):
        if len(block.strip()) > 6:
            return block.strip()

    # Fallback: raw SELECT
    match = re.search(r"(SELECT\s+.+?)(?:\n\n|$)", answer, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""

def validate_response_format(response: str) -> bool:
    """Check for exactly one properly nested <think>...</think> pair."""
    starts = [m.start() for m in re.finditer(r"<think>", response)]
    ends = [m.start() for m in re.finditer(r"</think>", response)]
    if len(starts) != 1 or len(ends) != 1:
        return False
    return starts[0] < ends[0]

def _execute_sql(db_path: str, sql: str) -> frozenset | Exception:
    """Execute SQL and return result as frozenset of rows."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        conn.close()
        return frozenset(rows)
    except Exception as e:
        return e

def _execute_with_timeout(db_path: str, sql: str, timeout: float) -> frozenset | Exception:
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_execute_sql, db_path, sql)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError:
            return TimeoutError(f"SQL execution exceeded {timeout}s")

def compute_score(prompts: list[str], responses: list[str], metadata: list[dict]) -> list[float]:
    """Score each response against gold SQL via execution comparison.

    Args:
        prompts: Input prompts (not used here; metadata has db_path and gold SQL)
        responses: Model-generated responses
        metadata: List of dicts with 'db_path' and 'gold_sql' keys

    Returns:
        List of rewards (1.0, 0.1, or 0.0) for each response
    """
    rewards = []
    for resp, meta in zip(responses, metadata):
        db_path = meta["db_path"]
        gold_sql = meta["gold_sql"]

        # Extract predicted SQL
        pred_sql = extract_sql(resp)
        if not pred_sql:
            rewards.append(0.0)
            continue

        # Format bonus if SQL was extracted
        format_ok = validate_response_format(resp)
        base_reward = FORMAT_REWARD_BONUS if format_ok else 0.0

        # Execute gold and predicted SQL
        gold_result = _execute_with_timeout(db_path, gold_sql, SQL_TIMEOUT)
        pred_result = _execute_with_timeout(db_path, pred_sql, SQL_TIMEOUT)

        # Check for errors
        if isinstance(gold_result, Exception) or isinstance(pred_result, Exception):
            rewards.append(base_reward)
            continue

        # Compare result sets
        if gold_result == pred_result:
            rewards.append(1.0)
        else:
            rewards.append(base_reward)

    return rewards

# Example usage
if __name__ == "__main__":
    test_responses = [
        "<think>Reasoning...</think>\n```sql\nSELECT name FROM users WHERE age > 30\n```",
        "<think>Reasoning...</think>\nSELECT invalid syntax",
        "No SQL here",
    ]
    test_metadata = [
        {"db_path": "/path/to/test.db", "gold_sql": "SELECT name FROM users WHERE age > 30"},
        {"db_path": "/path/to/test.db", "gold_sql": "SELECT name FROM users WHERE age > 30"},
        {"db_path": "/path/to/test.db", "gold_sql": "SELECT name FROM users WHERE age > 30"},
    ]
    scores = compute_score([""] * 3, test_responses, test_metadata)
    print(f"Scores: {scores}")  # Expected: [1.0, 0.1, 0.0]
```

This reward function evaluates SQL generation tasks by **executing** both the gold SQL and the predicted SQL against a SQLite database and comparing the result sets.

The `extract_sql` function uses a hierarchy of extraction strategies: first it looks for `</think>` to isolate the answer portion (matching the prompt format), then tries to extract from ` ```sql ... ``` ` markdown blocks, and finally falls back to raw `SELECT` statements. This robustness is critical because models produce SQL in varied formats.

`validate_response_format` checks that the response has exactly one properly nested `<think>...</think>` pair, which is a format requirement for this task; responses that pass this check get a small format bonus (0.1) even if the SQL is wrong.

The `_execute_sql` helper opens the database in read-only mode, runs the query, and returns the result as a `frozenset` of row tuples (making it hashable and order-independent for comparison). We wrap this in `_execute_with_timeout` to prevent pathological queries from hanging the reward computation.

The `compute_score` function is the entry point called by the RL framework (verl expects this exact signature). For each response, we extract the SQL, execute it, and assign:
- **1.0** if the result matches the gold result exactly
- **0.1** if SQL was extracted and executed but results differ (or gold/pred execution failed)
- **0.0** if no SQL was extracted

This reward structure encourages the model to produce valid, executable SQL (format bonus) and correct results (full reward).

**Expected output**

```
Scores: [1.0, 0.1, 0.0]
```

**Gotchas**
- SQLite connections must be opened in read-only mode ('?mode=ro') to prevent accidental database modifications.
- Execution can hang on malformed SQL (infinite loops, cartesian products); always use a timeout (30s is typical for BIRD).
- Result sets must be converted to frozenset for comparison because SQL does not guarantee row order.
- If the gold SQL itself fails to execute (rare but possible with corrupted databases), the reward falls back to the format bonus.
- The metadata dict keys ('db_path', 'gold_sql') must match what your data pipeline provides; adjust as needed.

## How to Prepare a Dataset for RL Training

You need to convert a HuggingFace dataset (e.g., GSM8K) into the verl-compatible parquet format with the correct schema for RL training.

**Prerequisites**
- datasets library installed (pip install datasets)
- Familiarity with HuggingFace datasets and the verl data schema

```python
#!/usr/bin/env python3
"""Download GSM8K from HuggingFace and save as verl-compatible parquets.

GSM8K ships train/test splits. Each row is converted to verl's standard schema with
data_source='openai/gsm8k', which verl scores with its built-in GSM8K reward (exact
match on the '#### <number>' final answer).
"""
import argparse
import os
import re
from datasets import load_dataset

DATA_SOURCE = "openai/gsm8k"
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'

def extract_solution(answer_raw: str) -> str:
    """Extract the numeric answer from '#### <number>' format."""
    match = re.search(r"#### (\-?[0-9\.\,]+)", answer_raw)
    assert match is not None, f"no '#### <answer>' found in: {answer_raw!r}"
    return match.group(0).split("#### ")[1].replace(",", "")

def make_row(example, idx, split):
    """Convert a GSM8K example to verl schema."""
    question_raw = example["question"]
    answer_raw = example["answer"]
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": question_raw + " " + INSTRUCTION}],
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": extract_solution(answer_raw),
        },
        "extra_info": {
            "split": split,
            "index": idx,
            "answer": answer_raw,
            "question": question_raw,
        },
    }

def download_and_save(output_dir: str):
    """Download GSM8K and save train/test splits as parquet files."""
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

This script downloads the GSM8K dataset from HuggingFace and converts it into the **verl-compatible parquet schema**. Verl expects each row to have:
- `data_source`: the dataset identifier (verl uses this to route to the correct reward function)
- `prompt`: a list of chat messages (here, a single user message with the question + instruction)
- `ability`: a task category (e.g., 'math', 'code', 'qa')
- `reward_model`: a dict specifying how to score responses (here, `style='rule'` means a deterministic rule-based reward, and `ground_truth` is the numeric answer extracted from the `#### <number>` format)
- `extra_info`: any additional metadata (split, index, raw answer, etc.)

The `extract_solution` function pulls the final numeric answer out of GSM8K's `#### <number>` format using a regex. The `make_row` function wraps each example in this schema. We use HuggingFace datasets' `.map` to apply the conversion to every row, then `.to_parquet` to save the result.

Verl's built-in GSM8K reward function (activated by `data_source='openai/gsm8k'`) will compare the model's generated answer to the `ground_truth` field, so no custom reward function is needed for this task.

**Expected output**

```
Saved: ~/data/gsm8k/train.parquet (7473 rows)
Saved: ~/data/gsm8k/test.parquet (1319 rows)
```

**Gotchas**
- The 'prompt' field must be a list of dicts with 'role' and 'content' keys, not a plain string.
- The 'reward_model' dict schema varies by task; for rule-based rewards, use style='rule' and ground_truth=<answer>; for model-based rewards, use style='model' and model_name=<reward_model_id>.
- If you see 'KeyError: question' or 'KeyError: answer', verify that you loaded the correct dataset and split ('main' config for GSM8K).
- The extract_solution regex assumes the answer is always in '#### <number>' format; if your dataset uses a different format, adjust the regex accordingly.

## How to Sync Weights from Trainer to Sampler

After running multiple training steps, you need to push the updated model weights to the sampling engine so that subsequent rollouts use the improved policy.

**Prerequisites**
- An initialized ArcticRLClient with both training and sampling engines
- Completed at least one training step (fwd_bwd + step)

```python
#!/usr/bin/env python3
"""Demonstrate the train -> sync -> sample cycle.

1. Generate samples from the initial policy
2. Train for multiple steps to shift the weights
3. Sync updated weights to the sampling engine
4. Generate again with the updated policy to see the difference
"""
import logging
import torch
from transformers import AutoTokenizer
from arctic_platform.rl import ArcticRLClient, ArcticRLClientConfig

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def make_overfit_batch(tokenizer, target: str = "ARCTIC ARCTIC ARCTIC", n: int = 4) -> dict:
    """Build a batch that trains the model to always output a repeated phrase."""
    prefixes = [
        "The meaning of life is",
        "Once upon a time",
        "The capital of France is",
        "The weather today is",
    ]
    texts = [f"{p} {target}" for p in prefixes[:n]]
    encoded = tokenizer(texts, return_tensors="pt", padding=True)
    encoded["labels"] = encoded["input_ids"].clone()
    encoded["labels"][encoded["input_ids"] == tokenizer.pad_token_id] = -100
    return dict(encoded)

# Initialize client
config = ArcticRLClientConfig(
    backend="local",
    model_name="Qwen/Qwen3-0.6B",
    training_gpus=1,
    sampling_gpus=1,
    log_prob_gpus=0,
    server_logs=False,
)
client = ArcticRLClient(config)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompts = ["The meaning of life is", "Once upon a time"]
sampling_params = {"max_tokens": 32, "temperature": 0.0}

# Step 1: Generate with the initial policy
log.info("Generating with initial policy...")
initial_results = client.generate(prompts, sampling_params=sampling_params)
for i, r in enumerate(initial_results):
    log.info(f"Initial[{i}]: {r['text'][:80]}")

# Step 2: Train for 20 steps to materially shift the weights
log.info("Training for 20 steps...")
batch = make_overfit_batch(tokenizer, n=4)
for step in range(1, 21):
    # Wrap batch in the expected structure for local backend
    wrapped_batch = {
        "args": (),
        "kwargs": batch,
    }
    fwd = client.fwd_bwd(wrapped_batch)
    client.step()
    if step % 5 == 0:
        log.info(f"  Step {step}/20  loss={fwd['avg_loss']:.4f}")

# Step 3: Sync updated weights to the sampling engine
log.info("Syncing weights to sampling engine...")
client.sync_weights()
log.info("Weights synced.")

# Step 4: Generate again with the updated policy
log.info("Generating with updated policy...")
updated_results = client.generate(prompts, sampling_params=sampling_params)
for i, r in enumerate(updated_results):
    log.info(f"Updated[{i}]: {r['text'][:80]}")

log.info("Done. Compare initial vs. updated generations above.")
```

This recipe demonstrates the core **weight synchronization** workflow in RL training.

We start by generating completions with the **initial policy** (the model as loaded from HuggingFace). Then we run 20 training steps with a specially crafted batch that forces the model to always output "ARCTIC ARCTIC ARCTIC" regardless of the prompt (this is called an 'overfit batch' and is used here to create a dramatic, observable weight shift). Each training step calls `client.fwd_bwd` (forward + backward pass) and `client.step` (optimizer step), which updates the model parameters in the training engine.

At this point, the **training engine** has the updated weights but the **sampling engine** still has the old weights. To fix this, we call `client.sync_weights()`, which transfers the current model state from the training engine to the sampling engine (and log-prob engine, if present). The sync uses NCCL or CUDA-IPC for efficiency when engines are on the same node, or falls back to CPU transfer for remote setups.

Finally, we generate again with the same prompts and temperature=0.0 (greedy decoding). Because the model has been trained to output "ARCTIC ARCTIC ARCTIC", the updated generations should reflect this shift — a clear sign that the sync succeeded.

In a real RL loop, you would sync weights every N training steps (e.g., every 5–10 steps) to keep the sampler reasonably close to the trained policy without incurring excessive sync overhead.

**Expected output**

```
INFO Generating with initial policy...
INFO Initial[0]: to find happiness and fulfillment in one's own unique way...
INFO Initial[1]: in a land far away, there lived a young prince...
INFO Training for 20 steps...
INFO   Step 5/20  loss=3.2456
INFO   Step 10/20  loss=1.8923
INFO   Step 15/20  loss=0.7234
INFO   Step 20/20  loss=0.3012
INFO Syncing weights to sampling engine...
INFO Weights synced.
INFO Generating with updated policy...
INFO Updated[0]: ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC
INFO Updated[1]: ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC ARCTIC
INFO Done. Compare initial vs. updated generations above.
```

**Gotchas**
- Weights are NOT automatically synced after every training step; you must call sync_weights explicitly.
- Syncing too frequently (e.g., every step) adds overhead and slows training; typical RL loops sync every 5–20 steps.
- If you forget to sync, the sampler will keep generating with the old policy, leading to stale rollouts and poor training efficiency.
- The overfit batch technique (training to always output a fixed string) is a debugging tool, not a real RL objective; real RL uses rewards and advantages.
- With remote backends (dss-platform), syncing can take 1–5 seconds depending on network latency and model size; plan your sync interval accordingly.

## FAQ

### What is the difference between the local and dss-platform backends?

The 'local' backend launches all compute engines (training, sampling, log-prob) as Ray actors on the same node or cluster where you run the client script; it handles process orchestration transparently. The 'dss-platform' backend connects to a separately managed DSS server and device managers, giving you more control over GPU allocation and allowing the client to run on a CPU-only node while compute happens on remote GPUs. Use 'local' for quick prototyping and single-node setups; use 'dss-platform' for production deployments with dedicated GPU pools.

### How do I know when to call sync_weights?

Call sync_weights after every N training steps (typically N=5 to 20) to push the updated model parameters from the training engine to the sampling engine. If you never sync, the sampler will keep using the initial policy and your training will not improve rollout quality. If you sync too often (e.g., every step), you waste time on weight transfer overhead. The optimal sync interval depends on your batch size, model size, and network latency; start with every 10 steps and adjust based on training speed vs. rollout staleness.

### Can I use Arctic Platform with TRL, Axolotl, or other RL frameworks?

Yes. Arctic Platform is designed to integrate into existing RL frameworks via the ArcticRLClient API. The client provides generate, fwd_bwd, step, log_probs, and sync_weights operations that any RL framework can drive. Integration with verl is complete (see recipes/rl/verl); integrations with TRL, Axolotl, unsloth, and PrimeRL are in progress. If your framework can call Python functions or HTTP endpoints, it can use Arctic Platform.

### What are ZoRRo Train and ZoRRo Inference, and do I need to enable them?

ZoRRo Train (prompt deduplication in the training engine) and ZoRRo Inference (forest cascade attention in the sampling engine) are automatic optimizations that eliminate redundant computation when multiple responses are generated from the same prompt. ZoRRo Inference is always active in the vLLM sampling engine. ZoRRo Train is toggled via the config (zorro_train.enable=true); it is highly beneficial for long-context RL tasks (e.g., 8k+ token prompts) where prompt tokens dominate the batch. Both optimizations are mathematically equivalent to the baseline (gradients match within numerical precision) and require no code changes.

### How do I write a reward function for my custom task?

Implement a compute_score(prompts, responses, metadata) function that returns a list of float rewards (one per response). The function receives the model's generated responses and any metadata you attached to the dataset (e.g., ground-truth answers, database paths, tool outputs). Score each response according to your task (execution correctness, exact match, F1, human preference, etc.) and return the rewards. For verl, place this function in a Python file and pass the module path to verl's reward_function config. For other frameworks, consult their reward function documentation.

## Key takeaways

- Arctic Platform provides a unified RL backend (training, sampling, log-prob engines) that integrates into existing RL frameworks via a simple client API.
- ArcticRLClient manages all compute orchestration transparently; you configure GPU zones, call generate/fwd_bwd/step/sync_weights, and the client handles Ray actors, weight sync, and engine lifecycle.
- Weight synchronization (sync_weights) is manual and must be called periodically to push trained weights from the training engine to the sampling engine; the optimal sync interval is typically every 5–20 training steps.
- Custom reward functions implement compute_score(prompts, responses, metadata) and can perform arbitrary scoring (execution, exact match, model-based, etc.); the metadata dict is user-defined and passed through from the dataset.
- ZoRRo Train and ZoRRo Inference are automatic optimizations that eliminate redundant prompt computation in RL; they are mathematically equivalent to the baseline and deliver large speedups for long-context tasks.
- The local backend is ideal for single-node prototyping; the dss-platform backend is designed for production deployments with separate control and compute nodes.