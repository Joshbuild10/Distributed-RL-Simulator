# RunPod runbook

Every command for the campaign, in order. Blocks marked **laptop (PowerShell)** run in the repo root on your
laptop; blocks marked **pod** run in the pod's terminal over SSH. Things in `<angle brackets>` you replace.
The original plan is in `PLAN.md`; results and their interpretation are in `RESULTS.md`.

```
experiments/runpod/
  PLAN.md            the original plan: what and why
  README.md          this runbook
  RESULTS.md         results, session by session, and what they mean for the model
  runs.py            the run registry (edit runs here, nowhere else)
  analyse.py         laptop: plan / predict / compare / decode / latency / split / stages / moebench /
                     moewidth / summary / archive
  chain_measured.py  laptop: the version-chain step time against the archived run timers
  chain_replay.py    laptop: the same formula against a simulated schedule (~20 s)
  pod/               copied to the pod
    RL runs:         bootstrap, run_rl, nemo_cfg, queue, overnight, night_k, progress, pack, gpu_log,
                     export_tb, extract_lengths, stop_pod, terminate_self
    cluster:         ray_cluster, cluster_night, cluster_agent, cluster_progress, nccl_bw
    decode:          decode_sweep, decode_all, prefill_sweep, latency(.py), latency_sweep, math_prompts.json
    MoE layer bench: moe_layer_bench.py, moe_bench, moe_width
  predictions/       pre-registered predictions (written by analyse.py predict)
  data/              tracked compact archive of finished runs (analyse.py archive)
  runs/              pod results, copied back (local only, one folder per run)
```

---

## 0. On the laptop, before buying anything

**Laptop (PowerShell):** check the plan and pre-register every prediction (do this before each session; it
refuses to overwrite an existing prediction).
```powershell
python experiments/runpod/analyse.py plan
```
```powershell
python experiments/runpod/analyse.py predict
```

---

## 1. One-time account setup (~20 min)

1. **RunPod** (runpod.io): add credit. Billing → set a low-balance email alert. Leave auto top-up off.
2. **Hugging Face**: huggingface.co → Settings → Access Tokens → New token (Read). **Weights & Biases**
   (optional, nice live dashboards): wandb.ai → User settings → API key.
3. **SSH key.** Laptop (PowerShell); press Enter at every prompt:
   ```powershell
   ssh-keygen -t ed25519
   ```
   ```powershell
   Get-Content $HOME\.ssh\id_ed25519.pub
   ```
   Copy the whole printed line → RunPod → Settings → SSH Public Keys → paste → Save.
4. **Secrets** (keeps tokens out of commands and files): RunPod → Secrets → Create Secret.
   Name `HF_TOKEN`, value your HF token. If using W&B: name `WANDB_API_KEY`, value your W&B key.
5. **Network volume** (persistent disk, survives pods): first open Pods → Deploy, filter for **H100 SXM**,
   and note a datacenter that shows 8× availability (also H200 if you'll do session D). Then Storage → New
   Network Volume: that datacenter, name `drl`, **300–500 GB** (models ~185 GB; 300 GB is enough). (~$35/month; delete it when the campaign ends.)
6. **Template**: Pods → My Templates → New Template.
   - Name: `nemo-rl`
   - Container image: `nvcr.io/nvidia/nemo-rl:<tag>`. Get the tag from the NGC catalog page for "NeMo RL"
     (catalog.ngc.nvidia.com → search "nemo-rl" → Tags). Prefer a **v0.8.0** tag: the published numbers and
     recipes we compare against are v0.8.0. If the pod later fails to pull with an auth error, make an NGC
     API key (ngc.nvidia.com → Setup) and add Container Registry Credentials in RunPod: registry `nvcr.io`,
     username `$oauthtoken`, password the key.
   - Container disk: 100 GB. Volume mount path: `/workspace`.
   - Expose TCP ports: `22`.
   - Environment variables:

     | key | value |
     |---|---|
     | `HF_TOKEN` | `{{ RUNPOD_SECRET_HF_TOKEN }}` |
     | `WANDB_API_KEY` | `{{ RUNPOD_SECRET_WANDB_API_KEY }}` (omit if no W&B) |
     | `HF_HOME` | `/workspace/hf` |

     **Do not set `UV_CACHE_DIR`** (or any other `UV_*` variable). The image's NeMo-RL worker environments are
     prebuilt against its own uv cache; moving the cache makes NeMo rebuild them from source at launch
     (compiling `deep_ep`), which fails after ~20 min. `bootstrap.sh` warns and unsets it if present.

   - Container start command (NGC images have no SSH server; this installs one with your key):
     ```bash
     bash -c "apt-get update && apt-get install -y openssh-server tmux rsync iproute2 && mkdir -p ~/.ssh && echo \"$PUBLIC_KEY\" >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys && service ssh start && sleep infinity"
     ```

---

## 2. Session A: smoke tests, downloads, decode sweep (~6 h; actual ~$105 incl. a first 1-GPU attempt)

Two pods, one after the other, on the same volume:
- **A1, 1× H100 SXM:** bootstrap, model downloads (network-bound, so on the cheapest pod), key check, `e0a`.
- **A2, 2× H100 SXM:** `e0b` (needs 1 generation + 1 training GPU) and the decode sweep (two 1-GPU sweeps side
  by side, then 32B across both). Everything downloaded in A1 is already on the volume.

**Deploy:** Pods → Deploy → select the `drl` volume (this filters to its datacenter) → H100 SXM → GPU count 1
(A1) or 2 (A2) → template `nemo-rl` → Deploy. Wait for "Running" (first pull of the image takes several minutes).
**Connect** → copy the "SSH over exposed TCP" command. It looks like this; run it in **PowerShell**:
```powershell
ssh root@<ip> -p <port> -i $HOME\.ssh\id_ed25519
```
**Pod**, first thing every time you connect: turn on mouse scrolling in tmux (saved to `~/.tmux.conf`, so it
also applies to later sessions on this pod; `bootstrap.sh` sets it too), then start a tmux session (it survives
disconnects and your laptop sleeping):
```bash
grep -qs "mouse on" ~/.tmux.conf || echo "set -g mouse on" >> ~/.tmux.conf; tmux new -s main
```
Inside a session that is already running, turn it on with `tmux set -g mouse on` (or `Ctrl-b :` then
`set -g mouse on`).

tmux quick reference:

| | |
|---|---|
| scroll back | mouse wheel (needs mouse on); without it, `Ctrl-b [` then arrows/PgUp, `q` to leave |
| copy text with the mouse | hold **Shift** while dragging (mouse mode otherwise captures the selection), then right-click / `Ctrl-Shift-C` in Windows Terminal |
| new window / next / previous | `Ctrl-b c` / `Ctrl-b n` / `Ctrl-b p` |
| detach (leave it running) | `Ctrl-b d` |
| reattach after reconnecting | `tmux attach -t main` |

**Laptop (PowerShell)**, in a second window: copy the scripts (only `pod/` and `runs.py`, not past results) to the
volume; repeat after editing them locally.
```powershell
ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "mkdir -p /workspace/runpod"; scp -P <port> -i $HOME\.ssh\id_ed25519 -r experiments\runpod\pod experiments\runpod\runs.py root@<ip>:/workspace/runpod/
```
**Pod:** strip Windows line endings (copies from Windows can add `\r`, which bash can't parse; repeat after
every re-copy), then bootstrap:
```bash
sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && bash /workspace/runpod/pod/bootstrap.sh
```
Read the output: GPUs must say SXM, `/workspace` must be a mounted volume, `NEMO_DIR` must be found. Then
load the environment it wrote (do this in every new shell/tmux window):
```bash
source /workspace/runpod.env
```
**Pod:** download every model now, on the cheap pod (~185 GB, 10–30 min):
```bash
cd $NEMO_DIR && for m in Qwen/Qwen2.5-1.5B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-30B-A3B Qwen/Qwen3-32B; do uv run hf download $m > /dev/null && echo "got $m"; done
```
(If `hf` is not found, use `huggingface-cli download` instead.)

**Pod:** check the recipe keys resolve in this container's NeMo-RL (prints the overrides; fails loudly if a key moved):
```bash
cd $NEMO_DIR && uv run python /workspace/runpod/pod/nemo_cfg.py emit --run d8b --log-dir /tmp/x
```
**Pod:** E0a, the quickstart as shipped (1 GPU, colocated; ~10 min):
```bash
bash /workspace/runpod/pod/run_rl.sh e0a
```
**Pod:** E0b, non-colocated async on 2 GPUs (the code path every later run uses):
```bash
bash /workspace/runpod/pod/run_rl.sh e0b
```
**Pod:** look at the logged metric names; they decide how `analyse.py` reads every later run:
```bash
cat /workspace/runs/e0b/tags.txt
```
**Laptop:** copy results back and check the tags are recognised (send me `tags.txt` if any of step,
generation, train, refit or E[R] shows as missing, and I'll fix the tag map before session B):
```powershell
ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
```

**Pod:** E1a decode sweep, unattended (~5–5.5 h for the full 32-config grid). One command runs Qwen3-8B → 14B on
GPU 0 and Qwen3-30B-A3B on GPU 1 in parallel, then Qwen3-32B on both GPUs once *both* have finished, then (with
`AUTO_STOP=1`) bundles the results and stops the pod. Set up auto-stop first (§ "Unattended runs" below), then
start it in tmux and detach (`Ctrl-b d`):
```bash
AUTO_STOP=1 bash /workspace/runpod/pod/decode_all.sh
```
Progress bars per model, the config each sweep is on, and live GPU load (another tmux window, `Ctrl-b c`):
```bash
watch -n 60 bash /workspace/runpod/pod/progress.sh
```
Logs: `/workspace/runs/decode/sweep_{gpu0,gpu1,32b}.log`. Configs with a result file are skipped, so the sweep
can be restarted after an interruption and only redoes the config that was running. Model-predicted times per
model (8 configs: 1k/4k × 64/256/1024 prompts, 16k × 64/256): 8B ~85 min, 14B ~115, 30B-A3B ~160, 32B ~125;
the two 16k configs are ~2/3 of it. Shorter (~2.8 h): drop `16384:256` with
`GRID="1024:64 1024:256 1024:1024 4096:64 4096:256 4096:1024 16384:64"` in front of the command.

If sweeps are **already running by hand** (`decode_sweep.sh` in tmux windows), don't restart them; queue 32B
behind them instead (waits until no `decode_sweep.sh` is running):
```bash
source /workspace/runpod.env && while pgrep -f decode_sweep.sh > /dev/null; do sleep 60; done; MODELS="Qwen/Qwen3-32B:2" bash /workspace/runpod/pod/decode_sweep.sh; bash /workspace/runpod/pod/pack.sh; bash /workspace/runpod/pod/stop_pod.sh
```

**Laptop:** copy back, then score:
```powershell
ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
```
```powershell
python experiments/runpod/analyse.py decode
```
**Terminate the pod** (Pods → ⋮ → Terminate). The volume keeps everything.

---

## 3. Session B: single node (8× H100 SXM, ~11 h of runs; actual 13.3 h, ~$470)

Deploy as in session A but GPU count **8**. A network volume only attaches to pods in its own datacenter: if
8× H100 SXM isn't available where the session A volume lives, create a new volume (~200 GB) in a datacenter that
has it, deploy from that volume, upload the scripts again and download the session B models (Qwen3-4B/8B/14B).
Connect, `tmux new -s main`, then:
```bash
bash /workspace/runpod/pod/bootstrap.sh && source /workspace/runpod.env
```
**Pod:** first `d8b` alone (~1 h) as the go/no-go:
```bash
bash /workspace/runpod/pod/run_rl.sh d8b
```
**Laptop:** copy back and compare with the pre-registered prediction:
```powershell
ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
```
```powershell
python experiments/runpod/analyse.py compare d8b
```
Go on if the step time is within ~2× of the prediction and nothing ran out of memory. **Pod:** queue the rest
(unattended; `AUTO_STOP=1` bundles the results and stops the pod when the queue ends, see "Unattended runs"):
```bash
AUTO_STOP=1 bash /workspace/runpod/pod/queue.sh d4b d14b s4b-g2 s4b-g6 s4b-g7 l8b
```
Detach with `Ctrl-b d` and close the laptop if you like; check later with `tmux attach -t main`, or
`tail -f /workspace/runs/<id>/stdout.log`.

**Laptop**, when it's done:
```powershell
ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
```
```powershell
foreach ($i in "d4b","d8b","d14b","s4b-g2","s4b-g6","s4b-g7","l8b") { python experiments/runpod/analyse.py compare $i }
```
```powershell
python experiments/runpod/analyse.py split
```
```powershell
python experiments/runpod/analyse.py summary
```
Terminate the pod.

---

## 3b. Session K: second 2-GPU night (2× H100 SXM, ~8-10 h unattended, ~$90-100)

Four questions (RESULTS.md, options A and C, item 3, plus small-batch decode):
- **Rollout pipelining** (`ks1/2/4/8`, `kb1/4`): does a deeper off-policy age speed the step when the generator has
  spare concurrency (8 rollouts/step), and not when it is full (256)? It also tests whether NeMo's age 1 already
  overlaps two batches.
- **FP8 rollout in the loop** (`ks1-fp8`, `kb1-fp8`): NeMo-RL's FP8 path in both regimes. The model predicts
  1.64x with 8 rollouts per step and 1.14x with 256. `ks1-r` repeats `ks1` at the end of the queue to measure
  run-to-run noise.
- **Small-batch decode latency** (`latency_sweep.sh`): ms/token at batch 1–8 for 8B/32B, TP1 vs TP2 (TP4 on a
  4-GPU pod), bf16 vs FP8, and speculative decoding (n-gram, EAGLE-3) on real math prompts at temperature 1.
- **KV sizing at natural lengths** (also `latency_sweep.sh`): 32 prompts x 8 samples on 4B and 8B at 16k and
  32k caps, lengths left free (`NAT_GENS`; 32 samples would outrun the 120-min per-config limit). Where paged KV sits between peak and expected sizing when few samples hit the cap.

Predictions are pre-registered (`predictions/k*.json`). The RL runs use session B's trainer path (Megatron, whole
4B trainer on one GPU with checkpointing, as `s4b-g7`) at a 4k cap. Volume: ≥150 GB (the 32B model is 65 GB).
A 4-GPU pod also works: `night_k.sh` then runs the TP1/TP2 latency configs alongside the RL runs, and adds TP4.

**Laptop:** upload `pod/` and `runs.py` as in session A (the upload line), then on the **pod** strip line
endings, bootstrap and download:
```bash
sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && bash /workspace/runpod/pod/bootstrap.sh && source /workspace/runpod.env
```
```bash
cd $NEMO_DIR && for m in Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-32B RedHatAI/Qwen3-8B-speculator.eagle3 RedHatAI/Qwen3-32B-speculator.eagle3; do uv run hf download $m > /dev/null && echo "got $m"; done
```
**Smoke tests before leaving it (~30 min, watch each).** None of these paths has run before.
1. Trainer path on 2 GPUs; wait for 3–4 `Step` timing blocks, then let it finish or Ctrl-C. A run stopped
   early is re-run by the night queue.
   ```bash
   RUN_TIMEOUT_MIN=15 bash /workspace/runpod/pod/run_rl.sh ks1
   ```
2. FP8 rollout start-up (it failed in session A on a missing cache folder; now created); one step is enough:
   ```bash
   RUN_TIMEOUT_MIN=12 bash /workspace/runpod/pod/run_rl.sh ks1-fp8
   ```
3. Latency script and the EAGLE-3 config on this vLLM version (~5 min):
   ```bash
   P=$(dirname $VLLM_BIN)/python; L=/workspace/runpod/pod/latency.py; CUDA_VISIBLE_DEVICES=0 $P $L --model Qwen/Qwen3-8B --batches 1 --iters 1 --out /tmp/l1.json && CUDA_VISIBLE_DEVICES=0 $P $L --model Qwen/Qwen3-8B --mode real --batches 1 --real-prompts 1 --real-max-tokens 256 --spec eagle3:RedHatAI/Qwen3-8B-speculator.eagle3 --out /tmp/l2.json
   ```
   If `$P` doesn't exist, use `P=python3`. If only the EAGLE-3 part fails, the night still runs: that config is logged as FAILED and skipped.
4. Natural-length mode (never run before; ~2 min):
   ```bash
   CUDA_VISIBLE_DEVICES=0 $P $L --model Qwen/Qwen3-4B --mode natural --cap 2048 --gens 2 --out /tmp/l3.json
   ```
5. For auto-terminate only: `/workspace` must be a network volume, and the pod must be able to remove itself:
   ```bash
   findmnt /workspace; bash /workspace/runpod/pod/terminate_self.sh check
   ```

**Pod:** start the queue in tmux, check the first line of its log, detach (`Ctrl-b d`).
```bash
END=terminate NETWORK_VOLUME=1 bash /workspace/runpod/pod/night_k.sh
```
When the queue ends it packs `/workspace/results.tgz` and terminates the pod; the network volume keeps the
results. Without `END=terminate NETWORK_VOLUME=1` (or if termination fails) it stops the pod instead.
Progress: `tail -f /workspace/runs/night_k.log` (per-run logs `night_k.log.<id>`, latency `night_k.log.latency`).

**Laptop, next morning:** deploy any cheap pod on the same network volume (or restart the pod if it was only
stopped), download `/workspace/results.tgz` as in session B, terminate that pod, then:
```powershell
foreach ($r in "ks1","ks2","ks4","ks8","ks1-fp8","kb1","kb4","kb1-fp8","ks1-r") { python experiments/runpod/analyse.py compare $r }
```
```powershell
python experiments/runpod/analyse.py latency
```

---

## 3c. MoE layer benchmark (1× H100 SXM, ~20 min of runs; with 3d, actual ~2.6 h, ~$12)

Why NeMo's Qwen3-30B-A3B trainer ran at ~0.13 of peak (RESULTS.md §C1, §C3). Four of the model's 48 layers at full
width, built with NeMo-RL's own Megatron-Core and Transformer Engine, random weights (no download), against a dense
stack with the same active FLOPs. Splits the time into attention, router, expert GEMMs and the rest of the MoE
layer, and the step into kernel classes plus GPU idle time. Grid: MoE vs dense at 1, 4 and 8 sequences of 4k per
micro-batch. Batch 8 gives the expert GEMMs the token counts of the real EP8 trainer.

1. Deploy 1× H100 **SXM** with the `nemo-rl` template (same image as before). Any volume ≥10 GB.
2. **Laptop:** upload the scripts (the session A upload line: `pod/` and `runs.py`).
3. **Pod:** strip line endings, then a 2-minute smoke test of one config:
   ```bash
   sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && GRID="moe:1" bash /workspace/runpod/pod/moe_bench.sh
   ```
   It prints the python it found, versions, then forward / fwd+bwd times, MFU, a per-module split and kernel
   classes. If it fails, send the tail of `/workspace/runs/moe_bench/moe_b1.log`.
4. **Pod:** the rest of the grid (~35 min, 17 configs; finished configs are skipped, `FORCE=1` reruns them). Besides
   MoE vs dense at 1-8 sequences, it runs the token-count floor (`moe16`/`dense` at 512-2,048 tokens: the fixed
   cost per micro-batch) and the sync-free variant (`_cap1.0`: expert capacity factor 1.0 with padding, so no
   device-to-host sync). Every config also records a CPU-side profile (time blocked on the GPU, syncs and launches
   per layer) and activation memory per token per layer.
   ```bash
   bash /workspace/runpod/pod/moe_bench.sh
   ```
   The grid ends with six CUDA-graph configs (`_gfwd`, `_gtrain`: the same block replayed as a CUDA graph, which
   removes the host-side Python and launches; MoE uses capacity-padded routing for static shapes). Each records the
   eager time first, so a failed capture still leaves a result; the error is in the JSON and the log.
5. **Laptop:** copy the results back, then terminate the pod:
   ```powershell
   scp -P <port> -i $HOME\.ssh\id_ed25519 -r root@<ip>:/workspace/runs/moe_bench experiments\runpod\runs\
   ```
   ```powershell
   python experiments/runpod/analyse.py moebench
   ```

---

## 3d. MoE efficiency vs model width (1× H100 SXM, ~60 min, ~$5 plus setup)

Does the host-bound MoE loss (§C4: ~4 ms of CPU per layer, fixed) shrink for the paper's large MoE models, whose
layers carry 4-9x more GPU work per token? The same benchmark on one expert-parallel rank's layer slice (16 local
experts, ~T/2 tokens each) of Qwen3-30B-A3B, Qwen3-235B-A22B and DeepSeek-V3 (its MLA approximated by GQA), all
three on the same pod. Per model: dropless eager at NeMo's 4k-token micro-batch, sync-free + CUDA graphs (forward
and training, each checked numerically against eager), the 16k GPU-bound reference, dense control at 4k and 16k.
Random weights, no download.

1. Deploy 1× H100 **SXM** with the `nemo-rl` template; any volume ≥10 GB.
2. **Laptop:** upload the scripts (`pod/` and `runs.py`, the session A upload line).
3. **Pod:** strip line endings, then smoke-test the largest config (DeepSeek-V3 slice, training graph, ~3 min). It
   prints eager and graph times, MFU, and `graph vs eager` relative errors, which should be ~1e-3 or less:
   ```bash
   sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && OUT=/workspace/runs/moe_width GRID="dsv3/moe16:1:4096:1.0:train" bash /workspace/runpod/pod/moe_bench.sh
   ```
   Out of memory: rerun with `EXTRA="--layers 2"` (results are per layer). Other failures: send the tail of
   `/workspace/runs/moe_width/dsv3_moe16_b1_cap1.0_gtrain.log`.
4. **Pod:** the full run in tmux (18 configs, ~60 min; the smoke-tested config is skipped):
   ```bash
   bash /workspace/runpod/pod/moe_width.sh
   ```
5. **Laptop:** copy the results back, terminate the pod, then:
   ```powershell
   scp -P <port> -i $HOME\.ssh\id_ed25519 -r root@<ip>:/workspace/runs/moe_width experiments\runpod\runs\
   ```
   ```powershell
   python experiments/runpod/analyse.py moewidth
   ```

---

## 3e. Session Q: full quantisation (2x H100 SXM, ~4.5 h unattended)

What the paper's FP8 lever assumes, measured in the loop: FP8 rollout weights, FP8 KV cache and FP8 training
(`runs.py` phase Q, `kb1`'s setup: Qwen3-4B, 256 rollouts/step, 4k cap, 1 gen : 1 train GPU). FP8 training is
NeMo's H100 recipe (e4m3, blockwise scaling, bf16 master weights). NeMo-RL v0.8.0 refuses an FP8 KV cache with
async rollouts, so `qb-*` (async: bf16, weights, trainer, both) leave the KV cache in bf16, and `qs-*`
(synchronous, generate then train: bf16, weights + trainer, all three) carry the KV factor. The model predicts
207 -> 102 s for `qs-bf16` -> `qs-all8` (generation 2.07x, training 2x). Each factor shows in its own stage's
timing. The KV factor alone and with FP8 weights is also measured in vLLM directly at the same batch shape
(`natural:4096` configs in `latency_sweep.sh`). After the RL runs, two 1-GPU jobs run side by side: FP8 training vs layer width
(`fp8_width.sh`: 4B to a 405B TP8 rank, and the DeepSeek-V3 / Qwen3-30B-A3B MoE slices) on GPU 0, and the
natural-length KV rerun on GPU 1. Predictions are pre-registered (`predictions/q*.json`).

1. Deploy 2x H100 SXM, `nemo-rl` template, on the session K volume (Qwen3-4B and 8B already cached).
2. **Laptop:** upload `pod/` and `runs.py` (the session A upload line).
3. **Pod:** strip line endings and bootstrap:
   ```bash
   sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && bash /workspace/runpod/pod/bootstrap.sh && source /workspace/runpod.env
   ```
4. **Smoke tests (~25 min).** None of these paths has run before.
   - All three FP8 paths in one run; wait for 2 `Step` timing blocks (each ~1-2 min after start-up):
     ```bash
     RUN_TIMEOUT_MIN=15 bash /workspace/runpod/pod/run_rl.sh qs-all8
     ```
     If it fails, run `qb-t8` (FP8 trainer, async) the same way to see whether the trainer or the KV cache breaks.
   - FP8 layer benchmark at 405B width (~2 min); prints a speed-up, and no "WARNING ... no FP8-named kernels":
     ```bash
     export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1; OUT=/workspace/runs/fp8_width GRID="l405tp8/dense:1 l405tp8/dense:1:4096:0:none:blockwise" bash /workspace/runpod/pod/moe_bench.sh
     ```
   - Natural-length fix (~3 min):
     ```bash
     P=$(dirname $VLLM_BIN)/python; CUDA_VISIBLE_DEVICES=0 $P /workspace/runpod/pod/latency.py --model Qwen/Qwen3-4B --mode natural --cap 2048 --gens 2 --out /tmp/n.json
     ```
5. **Pod:** the queue in tmux; it stops the pod at the end:
   ```bash
   bash /workspace/runpod/pod/night_q.sh
   ```
6. **Laptop:** download as in session B, then:
   ```powershell
   foreach ($r in "qb-bf16","qb-w8","qb-t8","qb-w8t8","qs-bf16","qs-w8t8","qs-all8") { python experiments/runpod/analyse.py compare $r }
   ```
   ```powershell
   python experiments/runpod/analyse.py fp8width; python experiments/runpod/analyse.py latency
   ```

---

## 4. Session C: 4-node cluster (32× H100, unattended, ~4 h; actual ~6.3 h incl. setup, ~$970)

Runs unattended and terminates itself. Instant Clusters can't be stopped, only terminated, and termination deletes
each node's own disk, so **everything lives on one network volume shared by all four nodes** (mounted at
`/workspace` on each). The scripts check this before starting and refuse to terminate otherwise.

**Storage: one 400 GB network volume.** Models: Qwen3-30B-A3B 61 GB, Qwen3-32B 66 GB, Qwen3-8B 16 GB (RL runs),
Qwen2.5-72B-Instruct 145 GB and the Qwen3-32B EAGLE-3 draft (latency runs). Run outputs are a few GB.

**Run plan** (`pod/cluster_night.sh`; 8 steps per run, 6 steady, matching the window NeMo averages for its published
table; each run has a time limit, the night a hard 8 h deadline):

| phase | nodes | run | question | est. (limit) |
|---|---|---|---|---|
| 1 | 0–3, 32 GPUs | `m30-4n`: NeMo's Qwen3-30B-A3B recipe as published (16 gen : 16 train) | measured vs published 111 s/step vs model: the MoE validation gap | ~25 min (75) |
| 1 | 0–3 | `d32b-4n`: Qwen3-32B dense, recipe at half size (16 : 16) | dense multi-node check | ~55 min (150) |
| 1 | 0–3 | `m30-4n-tcp`: `m30-4n` with InfiniBand off, 6 steps (`SKIP_TCP=1` drops it) | cost of a slower network (refit, all-reduce) | ~25 min (60) |
| 2 | 0–2, 24 GPUs | `m30-3n`: same MoE recipe, half the generation GPUs (8 : 16) | the gen/train trade-off across nodes | ~35 min (90) |
| 2 | 0–2 | `d8b-2n`: session B's `d8b` on 2 nodes | 1 -> 2 node scaling | ~35 min (90) |
| 2 | 3, 8 GPUs, out of Ray | batch-1 decode latency: Qwen3-32B and Qwen2.5-72B at TP4/TP8, bf16/FP8; then TP1/TP2 and speculative decoding until phase 2 ends | per-token latency at the largest one-node TP (the term the paper's ceiling scales with) | free (overlaps phase 2) |

Then it packs `/workspace/results.tgz` and every node terminates itself. The nodes coordinate through files in
`/workspace/runpod/cluster/` (no SSH between nodes). Progress from any node: `pod/cluster_progress.sh`.

**Optional, saves ~15 min of cluster time:** download the models from a cheap pod on the same volume beforehand.

### Setup (once the cluster is up and you have SSH on all 4 nodes, each in `tmux new -s main`)

1. **Laptop, repo root:** upload the scripts once, to node 0 (the volume is shared):
   ```powershell
   ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<node0 ip> "mkdir -p /workspace/runpod"; scp -P <port> -i $HOME\.ssh\id_ed25519 -r experiments\runpod\pod experiments\runpod\runs.py root@<node0 ip>:/workspace/runpod/
   ```
2. **Node 0:** strip Windows line endings:
   ```bash
   sed -i 's/\r$//' /workspace/runpod/*.py /workspace/runpod/pod/*.sh /workspace/runpod/pod/*.py && ls /workspace/runpod/pod | wc -l
   ```
   Expect `25`. **Node 1:** `ls /workspace/runpod/pod/cluster_night.sh` must list the file (shared volume).
3. **Every node, one after another, node 0 first:** bootstrap, install `runpodctl`, check this node can terminate
   itself:
   ```bash
   bash /workspace/runpod/pod/bootstrap.sh && source /workspace/runpod.env && (command -v runpodctl || wget -qO- cli.runpod.net | bash) && bash /workspace/runpod/pod/terminate_self.sh check
   ```
   Check: 8× H100 SXM; `/workspace is a mounted volume`; `NEMO_DIR=` found; `ens1` has an IP and `NCCL_IB_HCA`
   is set; last line `[terminate] check ok`. Bootstrap rewrites `/workspace/runpod.env`, so finish this step on
   every node **before** step 6.
4. **Node 0, second tmux window (`Ctrl-b c`):** download the models once (~290 GB, 10–25 min; carry on with
   step 3 on the other nodes meanwhile):
   ```bash
   source /workspace/runpod.env && cd $NEMO_DIR && for m in Qwen/Qwen3-30B-A3B Qwen/Qwen3-32B Qwen/Qwen3-8B Qwen/Qwen2.5-72B-Instruct RedHatAI/Qwen3-32B-speculator.eagle3; do uv run hf download $m > /dev/null && echo "got $m" || echo "FAILED $m"; done; echo "HF_HOME=$HF_HOME"; du -sh $HF_HOME
   ```
   Expect five `got` lines and `HF_HOME=/workspace/hf`.
5. **Node 0:** pre-launch checks (seconds):
   ```bash
   source /workspace/runpod.env && cd $NEMO_DIR && grep -rn "env_vars" nemo_rl/distributed/virtual_cluster.py | head -5; grep -rnE "Step \{" nemo_rl/algorithms/grpo.py | head -3; $(dirname $VLLM_BIN)/python -c "import vllm; print('vllm', vllm.__version__)"; for r in m30-4n m30-3n d32b-4n d8b-2n m30-4n-tcp; do uv run python /workspace/runpod/pod/nemo_cfg.py emit --run $r --log-dir /tmp/x > /dev/null && echo "ok $r"; done
   ```
   - `env_vars`: whether NeMo passes the head's environment to workers on other nodes. If not, launch with
     `SKIP_TCP=1` (`m30-4n-tcp` would disable InfiniBand on node 0 only).
   - `Step {`: the per-step line the progress bar counts.
   - `vllm <version>`: node 3's latency sweep can run. If the python isn't there, `latency_sweep.sh` falls back to `python3`.
   - five `ok` lines: every run's overrides resolve against this NeMo-RL.
6. **Node 0:** start the Ray head (prints the head IP and the command for the others):
   ```bash
   bash /workspace/runpod/pod/ray_cluster.sh head
   ```
   **Nodes 1–3:**
   ```bash
   source /workspace/runpod.env && bash /workspace/runpod/pod/ray_cluster.sh worker <head ip>
   ```
7. **Nodes 1 and 2:**
   ```bash
   bash /workspace/runpod/pod/cluster_agent.sh
   ```
   **Node 3:**
   ```bash
   bash /workspace/runpod/pod/cluster_agent.sh latency
   ```
8. **Node 0:** launch (it checks RAY_ADDRESS, 32 GPUs, three agents and termination first; add `SKIP_TCP=1 ` in
   front if step 5 said so):
   ```bash
   source /workspace/runpod.env && bash /workspace/runpod/pod/cluster_night.sh
   ```
9. **Watch the first ~20 min** (the first multi-node run). Node 1, second tmux window:
   ```bash
   watch -n 30 bash /workspace/runpod/pod/cluster_progress.sh
   ```
   Wait for `m30-4n` to pass step 2, then on node 0 (second window):
   ```bash
   grep -m3 "NET/" /workspace/runs/m30-4n/stdout.log
   ```
   Must say `NET/IB`, not `NET/Socket`. Then detach (`Ctrl-b d`) everywhere and leave. If anything is wrong,
   Ctrl-C the queue on node 0: nothing terminates. Logs: `/workspace/runpod/cluster/night.log`, per run
   `night.log.<id>`, agents `agent_<host>.log`, latency `latency_<host>.log`.
10. **Next morning:** check the RunPod console that the cluster is gone (if not, terminate it by hand). Start any
    cheap pod on the volume, then download and analyse:
    ```powershell
    ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
    ```
    ```powershell
    foreach ($i in "m30-4n","m30-3n","d32b-4n","d8b-2n","m30-4n-tcp") { python experiments/runpod/analyse.py compare $i }
    ```
    ```powershell
    python experiments/runpod/analyse.py latency
    ```

---

## 5. Session D (optional): H200 (8× H200 SXM)

As session B, with GPU type H200, then:
```bash
bash /workspace/runpod/pod/run_rl.sh d8b-h200
```
```bash
source /workspace/runpod.env && GRID="4096:256 4096:1024" MODELS="Qwen/Qwen3-8B:1 Qwen/Qwen3-30B-A3B:1" bash /workspace/runpod/pod/decode_sweep.sh
```
(Decode results from H200 overwrite nothing: but `analyse.py decode` assumes H100, so move them to
`runs/decode-h200/` before scoring and tell me; I'll add the GPU switch.)

---

## 6. When the campaign is done

Terminate every pod and cluster, copy everything home, then Storage → delete the `drl` volume.

**Laptop:** after each session's download, refresh the tracked archive (`runs/` itself stays local):
```powershell
python experiments/runpod/analyse.py archive
```
It copies every finished, compared run into `data/` (metrics without the 1 Hz GPU series, lengths gzipped,
power summarised in `compare.json`) plus the decode results. Every `analyse.py` command reads `data/` when
`runs/` is absent, so a fresh clone reproduces the tables in `RESULTS.md`.

## Unattended runs: auto-stop, progress, and updating scripts mid-run

**Auto-stop** (so an overnight run doesn't bill idle GPUs). `stop_pod.sh` stops the pod (GPU billing ends; the
volume keeps everything) using RunPod's `runpodctl` and the pod's own API key. Set up once per pod:
```bash
command -v runpodctl || wget -qO- cli.runpod.net | bash
```
```bash
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | sed 's/^/export /')" && runpodctl get pod
```
If the second command lists your pod, `AUTO_STOP=1` works (`queue.sh`, `decode_all.sh`). If it errors, leave
`AUTO_STOP` off and terminate the pod yourself.

**After an auto-stop**, a stopped pod has no SSH. The results are already bundled in `/workspace/results.tgz` on
the volume: start the pod again (or any cheap pod on the same volume) and run the usual download line.

**Updating scripts while something runs:** never re-upload a script that is currently executing. scp overwrites
it in place and bash reads running scripts as it goes, so the run can break mid-way. Upload only the files you
changed, by name, e.g.:
```powershell
scp -P <port> -i $HOME\.ssh\id_ed25519 experiments\runpod\pod\stop_pod.sh experiments\runpod\pod\progress.sh root@<ip>:/workspace/runpod/pod/
```
then strip line endings on just those (`sed -i 's/\r$//' /workspace/runpod/pod/{stop_pod,progress}.sh`).

**Checking in:** `tmux attach -t main`; `Ctrl-b n` / `Ctrl-b p` to switch windows; `Ctrl-b d` to detach again.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `[nemo_cfg] knob X: key ... not in recipe` | The container's NeMo-RL renamed a key. Run `cd $NEMO_DIR && uv run python /workspace/runpod/pod/nemo_cfg.py keys --run <id> \| grep <word>` and fix `KNOBS` in `pod/nemo_cfg.py` (laptop copy too) |
| CUDA out of memory in the trainer | `d14b`: in `runs.py` set `train_tp=2, train_pp=2`; others: `act_ckpt=True`. Re-copy scripts, `FORCE=1 bash run_rl.sh <id>` |
| CUDA OOM in vLLM | lower `policy.generation.vllm_cfg.gpu_memory_utilization` (add it to `KNOBS`) |
| `ray status` shows 8 GPUs, not 32 | a worker didn't join: rerun `ray_cluster.sh worker <head ip>` on it; check it uses the `ens1` IP |
| NCCL timeout / `NET/Socket` on the cluster | `NCCL_SOCKET_IFNAME` must be `ens1` (ray_cluster.sh sets it); check `ip -4 addr` for the right name and rerun with `IFACE=<name>` |
| SSH "connection refused" just after deploy | the start command is still installing sshd: wait a minute. Use the web terminal (Connect) if it never comes up |
| `compare` says tags missing | send me `runs/<id>/tags.txt`; the tag map in `analyse.py` (`TAGS`) needs the release's names |
| A run already marked DONE | `FORCE=1 bash /workspace/runpod/pod/run_rl.sh <id>` |
