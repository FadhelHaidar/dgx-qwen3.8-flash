# Two-Node DGX Spark Deployment Guide: `nvidia/Qwen3.8-Flash-Next-FP4-Local`

Deployment runbook for serving `nvidia/Qwen3.8-Flash-Next-FP4-Local` across a two-node NVIDIA DGX Spark cluster using Docker Compose, Ray, vLLM (`TP=2`), and the B12X execution backend over ConnectX-7 RoCEv2.

## Cluster Topology & Repository Files

* **Pinned Container Image:** `eugr/spark-vllm-b12x:nightly-20261015`
* **Model Checkpoint:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` (~102 GiB on disk)
* **Served Model Name:** `qwen3.8-flash-next`
* **Parallelism:** Tensor Parallelism `TP=2` (`1` GPU per node)

| Node | Role | Management Host | ConnectX-7 Subnet 1 (`enp1s0f1np1`) | ConnectX-7 Subnet 2 (`enP2p1s0f1np1`) | Active RDMA HCAs |
| --- | --- | --- | --- | --- | --- |
| `dgx-1` | Ray Head + vLLM API (`:8000`) | `dgx-1` | `HEAD_IP` (in `.env`) | `dgx-1` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |
| `dgx-2` | Ray Worker (`TP` Rank 1) | `dgx-2` | `WORKER_IP` (in `.env`) | `dgx-2` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |

| File | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Template for cluster IPs, ports, and optional `HF_TOKEN` (copy to `.env`) |
| [`qwen38.sh`](qwen38.sh) | Single script to start, stop, restart, and check both nodes (reads `.env` and syncs it to remote nodes) |
| [`head/docker-compose.yml`](head/docker-compose.yml) | Head service (`vllm-qwen38-head`) for `dgx-1` |
| [`worker/docker-compose.yml`](worker/docker-compose.yml) | Worker service (`vllm-qwen38-worker`), synced automatically to `dgx-2:~/qwen38-flash-cluster/docker-compose.yml` on `start` |

---

## 1. One-Time Cluster Setup

Run all commands below from **`dgx-1`**.

### 1.1 Set Up Passwordless SSH to `dgx-2`

[`qwen38.sh`](qwen38.sh) runs SSH with `BatchMode=yes`, so key-based SSH from `dgx-1` to `dgx-2` is required:

```bash
ssh-copy-id dgx-2
ssh -o BatchMode=yes dgx-2 true
```

### 1.2 Verify RDMA Links, Jumbo Frames (`MTU 9000`), Docker Compose, Disk, and Memory

Confirm at least ~115 GB free disk space per node, `mtu 9000` on both ConnectX-7 interfaces, and `state ACTIVE` on both RDMA ports:

```bash
rdma link && ip -o link show | grep -E "enp1s0f1np1|enP2p1s0f1np1"
ping -c 2 <WORKER_IP> && ping -c 2 <DGX2_RDMA_IP_2>
docker compose version && df -h ~ && free -h
ssh dgx-2 "rdma link && ip -o link show | grep -E 'enp1s0f1np1|enP2p1s0f1np1' && docker compose version && df -h ~ && free -h"
```

### 1.3 Pull the Pinned Image on Both Nodes

Always pin the exact tag on both nodes to avoid version skew between Ray head and worker:

```bash
docker pull eugr/spark-vllm-b12x:nightly-20261015
ssh dgx-2 "docker pull eugr/spark-vllm-b12x:nightly-20261015"
```

### 1.4 Download & Sync Model Weights

Ensure Hugging Face CLI (`hf`) is authenticated on `dgx-1` with access to the gated checkpoint, download the weights locally, and sync them to `dgx-2` (or use `dgx-2`'s ConnectX-7 `WORKER_IP` for maximum transfer speed):

```bash
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local

ssh dgx-2 "mkdir -p ~/.cache/huggingface/hub"
rsync -a --info=progress2 \
  ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local \
  dgx-2:~/.cache/huggingface/hub/
```

### 1.5 Clone This Repo, Configure `.env` & Create B12X Cache Directories

Clone this repo on `dgx-1` (only `dgx-1` needs the repo), create `.env` from [`.env.example`](.env.example) with your `HEAD_IP` and `WORKER_IP`, and create `~/.cache/b12x` on both nodes so compiled/autotuned kernels persist across restarts:

```bash
git clone https://github.com/FadhelHaidar/dgx-qwen3.8-flash.git ~/qwen38-flash-cluster
cd ~/qwen38-flash-cluster
cp .env.example .env
# Edit .env and set HEAD_IP / WORKER_IP to your ConnectX-7 RDMA IPs
mkdir -p ~/.cache/b12x
ssh dgx-2 "mkdir -p ~/.cache/b12x"
```

*(If you run from your laptop via `ProxyJump` instead of cloning on `dgx-1`, create `~/.cache/b12x` on both nodes and clone the repo on your laptop.)*

---

## 2. Start, Stop & Verify

### 2.1 Manage the Cluster with `qwen38.sh`

[`qwen38.sh`](qwen38.sh) reads `.env`, validates [`head/docker-compose.yml`](head/docker-compose.yml) and [`worker/docker-compose.yml`](worker/docker-compose.yml), tears down both nodes first, syncs Compose files and `.env` to remote nodes, starts head, waits briefly for Ray head (printing the last 40 log lines if it fails), starts worker in detached mode (`up -d`), and returns immediately.

**Option A: Run inside `dgx-1` (recommended, one SSH session)**

```bash
cd ~/qwen38-flash-cluster
bash qwen38.sh start     # tear down both, sync worker, start head -> worker in background
bash qwen38.sh status    # compose ps on both nodes, Ray status, and API health
bash qwen38.sh restart   # same as start
bash qwen38.sh stop      # stop worker then head
```

**Option B: Run from your laptop via `ProxyJump` (no Git clone needed on `dgx-1`)**

Add to `~/.ssh/config` on your laptop (requires `AllowTcpForwarding yes` in `sshd_config` on `dgx-1`):

```sshconfig
Host dgx-1
  HostName <DGX1_HOST>

Host dgx-2
  ProxyJump dgx-1
```

Then run from your local repo clone:

```bash
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh start
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh status
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh stop
```

Optional overrides: `HEAD_HOST` (empty = local), `WORKER_HOST` (`dgx-2`), `REMOTE_DIR` (`~/qwen38-flash-cluster`) via environment; `API_HOST` (`0.0.0.0`), `API_PORT` (`8000`), `RAY_PORT` (`6379`), `HF_TOKEN` via `.env` or environment.

<details>
<summary>Manual Docker Compose commands (without qwen38.sh)</summary>

Run from `~/qwen38-flash-cluster` on `dgx-1` after copying `worker/docker-compose.yml` to `dgx-2:~/qwen38-flash-cluster/docker-compose.yml` and `.env` to `dgx-2:~/qwen38-flash-cluster/.env`:

```bash
# Start (head first, then worker)
docker compose --env-file .env -p qwen38-flash-cluster -f head/docker-compose.yml up -d
ssh dgx-2 "docker compose --env-file ~/qwen38-flash-cluster/.env -p qwen38-flash-cluster -f ~/qwen38-flash-cluster/docker-compose.yml up -d"

# Stop (worker first, then head)
ssh dgx-2 "docker compose --env-file ~/qwen38-flash-cluster/.env -p qwen38-flash-cluster -f ~/qwen38-flash-cluster/docker-compose.yml down"
docker compose --env-file .env -p qwen38-flash-cluster -f head/docker-compose.yml down
```

</details>

### 2.2 Monitor Startup Logs

`bash qwen38.sh start` returns right after launching both containers in the background. Cold start still takes several minutes for weight loading, B12X kernel autotuning, and CUDA graph capture (subsequent starts reuse `~/.cache/b12x`). Watch logs or poll `status` until ready:

```bash
docker logs -f --tail 30 vllm-qwen38-head
```

### 2.3 Verify Ray Cluster & RoCEnante Collectives

```bash
docker exec vllm-qwen38-head ray status
docker logs vllm-qwen38-head 2>&1 | grep -v "loggers.py" | grep -E "all-reduce backends|RoCEnante|Available KV cache"
```

Expected:
* `2` active Ray nodes with `2.0/2.0 GPU` allocated.
* `Using ['B12X_ROCENANTE', 'PYNCCL'] all-reduce backends` on group `tp:0`, with both `RoCEnante all-gather is live` and `RoCEnante all-reduce is live`.
* ~`23.9–25.1 GiB` available KV cache memory per node.

### 2.4 Smoke Test the OpenAI-Compatible API

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Reply with OK if two-node TP=2 inference is working."}],
    "max_tokens": 64
  }' | python3 -m json.tool
```

---

## 3. Benchmarking & Verified Baseline

Use the following `.env` file on your client machine for GuideLLM (`dgx-1:8000` exposes the OpenAI-compatible API and coordinates both nodes internally):

```env
LLM_BASE_URL=http://dgx-1:8000
LLM_MODEL=qwen3.8-flash-next
LLM_API_KEY=sk-xxxx
LLM_TOKENIZER=Qwen/Qwen3.8-Flash-Next
```

> `Qwen/Qwen3.8-Flash-Next` shares the exact tokenizer of `nvidia/Qwen3.8-Flash-Next-FP4-Local` without requiring gated Hugging Face credentials on the client machine.

### Verified Baseline (`TP=2`, `MTP=4`, `B12X_ROCENANTE`, `MTU 9000`)

| Concurrency | Aggregate Generation Throughput | Notes |
| --- | --- | --- |
| `C=1` | ~50 tok/s (prose) / ~60 tok/s (coding) | Bandwidth-bound single-stream ceiling on 2× GB10 |
| `C=2` | ~70–86 tok/s | ~35–43 tok/s per user |
| `C=4` | ~118–126 tok/s | ~30–31.5 tok/s per user; ~9% KV cache usage; ~26 GiB host RAM available |

*Testing `num_speculative_tokens: 3` showed no gain over `4` on this `TP=2` setup because verifying the 4th draft token is hidden inside the same memory-bandwidth-bound forward pass.*

---

## 4. Day-2 Operations

### Modifying Configuration (Always Restart Both Nodes Together)

Edit [`head/docker-compose.yml`](head/docker-compose.yml) and/or [`worker/docker-compose.yml`](worker/docker-compose.yml), then run:

```bash
bash qwen38.sh restart
```

`restart` destroys both containers, syncs the updated Compose file(s), and brings both nodes back up together (head first, then worker).

> **Important: Never run `docker compose up -d --force-recreate` on `dgx-1` alone.**
> Recreating only the head container wipes its unmounted container-local JIT caches (`/root/.cache/vllm`, `/root/.cache/flashinfer`, `/root/.triton`), while `dgx-2` retains its warm caches. During startup warmup, `dgx-2` skips compilation and hits the RoCEnante collective barrier early, timing out (`runtime is poisoned`) while `dgx-1` is still compiling from scratch. Tearing down both nodes also prevents stale Ray actor handles across sessions.

### Optional: Persist All JIT Caches Across Rebuilds

To avoid cold JIT recompilation on future restarts and prevent cache skew between nodes, create these directories on both nodes, add them under `volumes:` in both [`head/docker-compose.yml`](head/docker-compose.yml) and [`worker/docker-compose.yml`](worker/docker-compose.yml), and run `bash qwen38.sh restart`:

```bash
mkdir -p ~/.cache/vllm ~/.cache/flashinfer ~/.triton
ssh dgx-2 "mkdir -p ~/.cache/vllm ~/.cache/flashinfer ~/.triton"
```

```yaml
    volumes:
      - ${HOME}/.cache/huggingface:/root/.cache/huggingface
      - ${HOME}/.cache/b12x:/root/.cache/b12x
      - ${HOME}/.cache/vllm:/root/.cache/vllm
      - ${HOME}/.cache/flashinfer:/root/.cache/flashinfer
      - ${HOME}/.triton:/root/.triton
```

### Stop the Cluster

```bash
bash qwen38.sh stop
```

### Inspect Worker Logs

```bash
ssh dgx-2 "docker logs --tail 50 vllm-qwen38-worker"
```

---

## 5. Troubleshooting & Solved Gotchas

| Error / Symptom | Root Cause | Required Fix |
| --- | --- | --- |
| `ValueError: Unsupported model when in features size is not multiple of 16` | Sharding `Qwen3_VisionMLP` (`4304` features) across `TP=2` yields `2152` features per rank, breaking ModelOpt's multiple-of-16 alignment check. | Pass `--mm-encoder-tp-mode data` to replicate the vision encoder while sharding the language model at `TP=2` (or `--language-model-only` if vision is unneeded). |
| `NotImplementedError: PLE format 'nvfp4' requires the b12x execution backend` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` stores PLE embedding tables in NVFP4, which default `auto` backends cannot load. | Set `--load-format b12x`, `--linear-backend b12x`, `--moe-backend b12x`, `--gdn-decode-kernel b12x`, and the matching `B12X_*` / `VLLM_*` environment variables on both nodes. |
| `RuntimeError: io_uring bounce initialization failed: Operation not permitted` | FlashInfer's B12X checkpoint loader relies on `io_uring` syscalls blocked by Docker's default seccomp profile. | Add `security_opt: ["seccomp:unconfined"]` to both head and worker Compose services. |
| `RuntimeError: RoCE collective on rank 1 timed out waiting for rank 0 ... the runtime is poisoned` | Container-local JIT cache skew caused by recreating only one node (`--force-recreate` on `dgx-1` only): the warm node reaches the RoCE warmup barrier while the cold node is still compiling. | Always `down` **both** containers before editing and restarting them together (head first, then worker), or mount `/root/.cache/vllm`, `/root/.cache/flashinfer`, and `/root/.triton` on both nodes. |
| `ray.exceptions.ActorHandleNotFoundError: Failed to kill actor rank=0/1` | Secondary cleanup error in `ray_executor_v2.py` triggered during shutdown after an earlier startup crash, not the root cause. | Inspect the real error immediately above it with: `docker logs vllm-qwen38-head 2>&1 \| grep -B 50 "Failed to kill actor rank=0" \| tail -n 55` |
| Engine startup timeout during cold boot | Initial weight load, B12X kernel autotuning, and CUDA graph capture can exceed vLLM's default 600 s engine readiness timeout. | Set `VLLM_ENGINE_READY_TIMEOUT_S=3600` and mount `~/.cache/b12x` on both nodes. |
| Unified memory pressure / OOM during graph capture | DGX Spark shares 121 GiB unified memory between GPU allocations, Ray object store, and the host OS. | Cap `--gpu-memory-utilization 0.70` and `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.82` on both nodes. |
