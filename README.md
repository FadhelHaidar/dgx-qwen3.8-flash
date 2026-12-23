# Two-Node DGX Spark Setup: Qwen3.8-Flash-Next-FP4

This repository deploys `nvidia/Qwen3.8-Flash-Next-FP4-Local` on two NVIDIA DGX Spark nodes. It uses Docker Compose, Ray, vLLM (`TP=2`), and the B12X backend over ConnectX-7 RoCEv2.

## Overview

* **Image:** `eugr/spark-vllm-b12x:nightly-20261015`
* **Model:** `nvidia/Qwen3.8-Flash-Next-FP4-Local` (~102 GiB)
* **Served Name:** `qwen3.8-flash-next`
* **Parallelism:** `TP=2` (1 GPU on each node)

NVIDIA Sync assigns the node names `dgx-1` and `dgx-2` during cluster setup.

| Node | Role | Host | ConnectX-7 Subnet 1 (`enp1s0f1np1`) | ConnectX-7 Subnet 2 (`enP2p1s0f1np1`) | RDMA HCAs |
| --- | --- | --- | --- | --- | --- |
| `dgx-1` | Ray head and vLLM API (`:8000`) | `dgx-1` | `HEAD_IP` (in `.env`) | `dgx-1` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |
| `dgx-2` | Ray worker (`TP` rank 1) | `dgx-2` | `WORKER_IP` (in `.env`) | `dgx-2` RDMA link 2 | `rocep1s0f1`, `roceP2p1s0f1` |

| File | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Template for cluster IPs, ports, and optional `HF_TOKEN` |
| [`qwen38.sh`](qwen38.sh) | Start, stop, restart, and check both nodes |
| [`head/docker-compose.yml`](head/docker-compose.yml) | Head service (`vllm-qwen38-head`) for `dgx-1` |
| [`worker/docker-compose.yml`](worker/docker-compose.yml) | Worker service (`vllm-qwen38-worker`), copied to `dgx-2` on start |

---

## 1. One-Time Setup

Run all commands in this section on **`dgx-1`**. Only `dgx-1` needs this repository.

### 1.1 Stage the Repository and Create `.env`

Clone the repository on `dgx-1`, or upload it with SFTP or `rsync`. Then create `.env` from [`.env.example`](.env.example).

```bash
git clone https://github.com/FadhelHaidar/dgx-qwen3.8-flash.git ~/qwen38-flash-cluster
cd ~/qwen38-flash-cluster
cp .env.example .env
```

Edit `.env` and set `HEAD_IP` and `WORKER_IP` to the ConnectX-7 Subnet 1 IPs of `dgx-1` and `dgx-2`.

### 1.2 Set Up Passwordless SSH to `dgx-2`

[`qwen38.sh`](qwen38.sh) runs SSH with `BatchMode=yes`. Configure key-based SSH from `dgx-1` to `dgx-2`.

```bash
ssh-copy-id dgx-2
ssh -o BatchMode=yes dgx-2 true
```

### 1.3 Check RDMA Links, Docker Compose, Disk, and Memory

Make sure each node has at least 115 GB of free disk space, `mtu 9000` on both ConnectX-7 interfaces, and `state ACTIVE` on both RDMA ports.

```bash
rdma link && ip -o link show | grep -E "enp1s0f1np1|enP2p1s0f1np1"
ping -c 2 <WORKER_IP> && ping -c 2 <DGX2_RDMA_IP_2>
docker compose version && df -h ~ && free -h
ssh dgx-2 "rdma link && ip -o link show | grep -E 'enp1s0f1np1|enP2p1s0f1np1' && docker compose version && df -h ~ && free -h"
```

### 1.4 Pull the Image on Both Nodes

Pull the same image tag on both nodes to avoid version mismatch.

```bash
docker pull eugr/spark-vllm-b12x:nightly-20261015
ssh dgx-2 "docker pull eugr/spark-vllm-b12x:nightly-20261015"
```

### 1.5 Download and Sync Model Weights

Authenticate the Hugging Face CLI (`hf`) on `dgx-1`. Download the weights and copy them to `dgx-2`.

```bash
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local

ssh dgx-2 "mkdir -p ~/.cache/huggingface/hub"
rsync -a --info=progress2 \
  ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local \
  dgx-2:~/.cache/huggingface/hub/
```

*(Replace `dgx-2:` with `<WORKER_IP>:` to transfer over ConnectX-7.)*

---

## 2. Start, Stop, and Check

### 2.1 Manage the Cluster with `qwen38.sh`

[`qwen38.sh`](qwen38.sh) checks `.env` and both Compose files, stops both nodes, and creates `~/.cache/huggingface` and `~/.cache/b12x`. It copies `worker/docker-compose.yml` and `.env` to `dgx-2`, starts the head node, waits for Ray head, and starts the worker node.

**Option A: Run on `dgx-1` (recommended)**

```bash
cd ~/qwen38-flash-cluster
bash qwen38.sh start
bash qwen38.sh status
bash qwen38.sh restart
bash qwen38.sh stop
```

**Option B: Run from a laptop with `ProxyJump`**

Enable `AllowTcpForwarding yes` in `sshd_config` on `dgx-1`. Add these entries to `~/.ssh/config` on your laptop:

```sshconfig
Host dgx-1
  HostName <DGX1_HOST>

Host dgx-2
  ProxyJump dgx-1
```

Run from your local repository copy:

```bash
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh start
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh status
HEAD_HOST=dgx-1 WORKER_HOST=dgx-2 bash qwen38.sh stop
```

Optional overrides: `HEAD_HOST` (empty for local), `WORKER_HOST` (`dgx-2`), and `REMOTE_DIR` (`~/qwen38-flash-cluster`) in the environment; `API_HOST` (`0.0.0.0`), `API_PORT` (`8000`), `RAY_PORT` (`6379`), and `HF_TOKEN` in `.env` or the environment.

<details>
<summary>Manual Docker Compose commands</summary>

Copy `worker/docker-compose.yml` and `.env` to `dgx-2:~/qwen38-flash-cluster/`, then run on `dgx-1`:

```bash
# Start (head first, then worker)
docker compose --env-file .env -p qwen38-flash-cluster -f head/docker-compose.yml up -d
ssh dgx-2 "docker compose --env-file ~/qwen38-flash-cluster/.env -p qwen38-flash-cluster -f ~/qwen38-flash-cluster/docker-compose.yml up -d"

# Stop (worker first, then head)
ssh dgx-2 "docker compose --env-file ~/qwen38-flash-cluster/.env -p qwen38-flash-cluster -f ~/qwen38-flash-cluster/docker-compose.yml down"
docker compose --env-file .env -p qwen38-flash-cluster -f head/docker-compose.yml down
```

</details>

### 2.2 Check Startup, Ray, and API

First startup takes several minutes for weight load, B12X kernel tuning, and CUDA graph capture. Later starts reuse `~/.cache/b12x`.

```bash
docker logs -f --tail 30 vllm-qwen38-head
docker exec vllm-qwen38-head ray status
docker logs vllm-qwen38-head 2>&1 | grep -v "loggers.py" | grep -E "all-reduce backends|RoCEnante|Available KV cache"
```

Expected output:
* `2` active Ray nodes with `2.0/2.0 GPU` assigned.
* `Using ['B12X_ROCENANTE', 'PYNCCL'] all-reduce backends` with `RoCEnante all-gather is live` and `RoCEnante all-reduce is live`.
* About `23.9–25.1 GiB` of available KV cache on each node.

Run a quick API test:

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

## 3. Benchmarks

Client `.env` for GuideLLM (`Qwen/Qwen3.8-Flash-Next` shares the same tokenizer without gated access):

```env
LLM_BASE_URL=http://dgx-1:8000
LLM_MODEL=qwen3.8-flash-next
LLM_API_KEY=sk-xxxx
LLM_TOKENIZER=Qwen/Qwen3.8-Flash-Next
```

### Measured Baseline (`TP=2`, `MTP=4`, `B12X_ROCENANTE`, `MTU 9000`)

| Concurrency | Aggregate Throughput | Notes |
| --- | --- | --- |
| `C=1` | ~50 tok/s (prose) / ~60 tok/s (coding) | Single-stream memory-bandwidth limit on 2× GB10 |
| `C=2` | ~70–86 tok/s | ~35–43 tok/s per user |
| `C=4` | ~118–126 tok/s | ~30–31.5 tok/s per user; ~9% KV cache used; ~26 GiB RAM free |

---

## 4. Day-2 Operations

* **Change configuration:** Edit [`head/docker-compose.yml`](head/docker-compose.yml) or [`worker/docker-compose.yml`](worker/docker-compose.yml), then run `bash qwen38.sh restart`.
* **Do not recreate only `dgx-1`:** Running `docker compose up -d --force-recreate` on `dgx-1` alone clears local JIT caches and causes a RoCEnante timeout against the warm worker.
* **Read worker logs:** `ssh dgx-2 "docker logs --tail 50 vllm-qwen38-worker"`
* **Optional JIT cache mounts:** To keep all JIT caches across rebuilds, create `~/.cache/vllm`, `~/.cache/flashinfer`, and `~/.triton` on both nodes and mount them to `/root/.cache/vllm`, `/root/.cache/flashinfer`, and `/root/.triton` in both Compose files.

---

## 5. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ValueError: Unsupported model when in features size is not multiple of 16` | Sharding `Qwen3_VisionMLP` (`4304`) across `TP=2` gives `2152`, which breaks alignment. | Keep `--mm-encoder-tp-mode data` (or use `--language-model-only`). |
| `NotImplementedError: PLE format 'nvfp4' requires the b12x execution backend` | Default backends cannot load NVFP4 PLE tables. | Keep `--load-format b12x`, `--linear-backend b12x`, `--moe-backend b12x`, `--gdn-decode-kernel b12x`, and the `B12X_*` variables on both nodes. |
| `RuntimeError: io_uring bounce initialization failed: Operation not permitted` | Default Docker seccomp profile blocks `io_uring`. | Keep `security_opt: ["seccomp:unconfined"]` on both services. |
| `RuntimeError: RoCE collective on rank 1 timed out ... runtime is poisoned` | One node rebuilt with cold JIT caches while the other stayed warm. | Always stop and start both nodes together with `bash qwen38.sh restart`. |
| `ActorHandleNotFoundError: Failed to kill actor rank=0/1` | Shutdown error after an earlier startup failure. | Check logs above it: `docker logs vllm-qwen38-head 2>&1 \| grep -B 50 "Failed to kill actor rank=0" \| tail -n 55` |
| Startup timeout during cold boot | First load and kernel compile can take more than 600 s. | Keep `VLLM_ENGINE_READY_TIMEOUT_S=3600` and mount `~/.cache/b12x`. |
| OOM during graph capture | DGX Spark shares 121 GiB of unified memory across GPU, Ray, and host OS. | Keep `--gpu-memory-utilization 0.70` and `PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.82`. |
