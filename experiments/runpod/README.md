# RunPod runbook

Every command for the campaign, in order. Blocks marked **laptop (PowerShell)** run in the repo root on your
laptop; blocks marked **pod** run in the pod's terminal over SSH. Things in `<angle brackets>` you replace.
The plan and the reasons behind the runs are in `PLAN.md`.

```
experiments/runpod/
  PLAN.md            what and why
  README.md          this runbook
  runs.py            the run registry (edit runs here, nowhere else)
  analyse.py         laptop: plan / predict / compare / decode / split / summary
  pod/               copied to the pod: bootstrap, run_rl, queue, decode_sweep, decode_all, progress, pack,
                     stop_pod, ray_cluster, gpu_log, nemo_cfg, export_tb, extract_lengths
  predictions/       pre-registered predictions (written by analyse.py predict)
  runs/              pod results, copied back (one folder per run)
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

## 2. Session A: smoke tests, downloads, decode sweep (~6 h, ~$35)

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

## 3. Session B: single node (8× H100 SXM, ~11 h of runs, ~$250)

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

## 4. Session C: 4-node cluster (32× H100, ~5.5 h, ~$450)

Clusters are billed for all 32 GPUs from the moment they start: have everything below ready, and get through the
setup checks fast.

1. RunPod → Instant Clusters → Create Cluster: H100 SXM, **4 nodes × 8**, template `nemo-rl`, the same
   datacenter. Attach the `drl` volume if the form offers it.
2. Each node has its own SSH command (Connect on each). Open 4 PowerShell windows, SSH into each, `tmux new -s main`.
3. **If the volume is not shared by the nodes**: from the laptop, copy the scripts to every node (repeat the
   upload line (the `mkdir` + `scp ... pod runs.py` one) for each node's ip/port), and on every node download
   the two models the cluster needs:
   ```bash
   cd $(dirname $(dirname $(find / -name run_grpo.py -path "*examples*" 2>/dev/null | head -1))) && uv run hf download Qwen/Qwen3-30B-A3B > /dev/null && uv run hf download Qwen/Qwen3-32B > /dev/null && uv run hf download Qwen/Qwen3-8B > /dev/null && echo done
   ```
4. **Every node:**
   ```bash
   bash /workspace/runpod/pod/bootstrap.sh && source /workspace/runpod.env
   ```
   Check the "Inter-node network" section shows `ens1` with an IP and `NCCL_IB_HCA` set.
5. **Node 0** (it prints the head IP and the exact command for the others):
   ```bash
   bash /workspace/runpod/pod/ray_cluster.sh head
   ```
   **Nodes 1–3:**
   ```bash
   bash /workspace/runpod/pod/ray_cluster.sh worker <head ip>
   ```
   **Node 0:** must list 32 GPUs:
   ```bash
   source /workspace/runpod.env && bash /workspace/runpod/pod/ray_cluster.sh status
   ```
6. **Nodes 1–3:** GPU logs for the runs (node 0's is started by run_rl.sh):
   ```bash
   for i in m30-4n m30-3n d32b-4n d8b-2n m30-4n-tcp; do bash /workspace/runpod/pod/gpu_log.sh start $i; done
   ```
   (These log to the same file names per host. Leave them running until the queue ends, then
   `for i in m30-4n m30-3n d32b-4n d8b-2n m30-4n-tcp; do bash /workspace/runpod/pod/gpu_log.sh stop $i; done`.)
7. **Node 0:** the anchor first, with network debug on the first collective:
   ```bash
   NCCL_DEBUG=INFO bash /workspace/runpod/pod/run_rl.sh m30-4n
   ```
   Check the inter-node transport: it must say `NET/IB`, not `NET/Socket`:
   ```bash
   grep -m3 "NET/" /workspace/runs/m30-4n/stdout.log
   ```
   Then the rest:
   ```bash
   bash /workspace/runpod/pod/queue.sh m30-3n d32b-4n d8b-2n m30-4n-tcp
   ```
8. Copy results home (node 0; if the volume isn't shared, also grab `gpu_*.csv` from each other node's
   `/workspace/runs/<id>/`), then **terminate the cluster**.
   ```powershell
   ssh -p <port> -i $HOME\.ssh\id_ed25519 root@<node0 ip> "bash /workspace/runpod/pod/pack.sh"; scp -P <port> -i $HOME\.ssh\id_ed25519 root@<node0 ip>:/workspace/results.tgz experiments\runpod\; tar -xzf experiments\runpod\results.tgz -C experiments\runpod
   ```
   ```powershell
   foreach ($i in "m30-4n","m30-3n","d32b-4n","d8b-2n","m30-4n-tcp") { python experiments/runpod/analyse.py compare $i }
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
