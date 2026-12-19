from dataclasses import dataclass, field
from typing import Optional, Dict, Any

# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

@dataclass
# Data about the Model being trained
class ModelSpec:
    is_moe: bool            # Uses mixture of experts (MoE) architecture or not
    p_total: float          # Total model parameters
    p_active: float  # Active params in decoder layers only (for compute)
    d_model: int            # Hidden dimension of the model
    n_layers: int           # Number of decoder layers in the transformer
    n_q_heads: int          # Number of heads for querying attention
    n_kv_heads: int         # Number of heads for KV values in attention
    head_dim: int           # Hidden dimension of the attention heads
    vocab: int              # Model vocabulary size
    name: str = ""                  # (optional) name of model being trained
    tied_embeddings: bool = False   # Tied embeddings mean a shared embedding/unembedding matrix. Reducing params
    attention: str = "mha"          # "mha": multi-head attention, GQA/MQA when n_kv_heads < n_q_heads, caching
                                    #   K and V per KV head. "mla": DeepSeek's multi-head latent attention.
    # MLA (DeepSeek-V2/V3) caches one compressed latent per token per layer, plus a decoupled RoPE key
    # shared across heads; per-head K and V are rebuilt from it. Decode runs it "absorbed" (scores and
    # values taken against the latent: less memory traffic, more FLOPs); prefill and training run it
    # "naive" (per-head K, V materialised: fewer FLOPs). Ignored unless attention == "mla".
    kv_lora_rank: int = 0           # r_kv: latent width cached per token per layer (DeepSeek-V3: 512)
    qk_rope_dim: int = 0            # D_r: decoupled RoPE key width, shared across heads (64)
    qk_nope_dim: int = 0            # D_k: per-head key width rebuilt from the latent (128)
    v_head_dim: int = 0             # D_v: per-head value width (128)
    # MoE routing, for the decode weight read (decode_read_params). A decode step over s sequences reads
    # every routed expert any of their tokens selects, not just one token's k. Left at 0, decode reads
    # p_active per step (exact for dense models; a lower bound for MoE).
    p_routed: float = 0.0           # N_exp: routed-expert params, all MoE layers (shared experts excluded)
    n_experts: int = 0              # E: routed experts per MoE layer
    experts_per_tok: int = 0        # k: routed experts each token selects (top-k)

    def __post_init__(self):
        assert self.attention in ("mha", "mla"), f"unknown attention {self.attention!r}"
        if self.attention == "mla":
            assert min(self.kv_lora_rank, self.qk_rope_dim, self.qk_nope_dim, self.v_head_dim) > 0, \
                "MLA needs kv_lora_rank, qk_rope_dim, qk_nope_dim and v_head_dim"
        if self.p_routed:
            assert self.is_moe and 0 < self.experts_per_tok <= self.n_experts, "routing needs 0 < k <= E on an MoE"
            assert self.p_routed * self.experts_per_tok / self.n_experts < self.p_active, "routed share exceeds p_active"

    def decode_read_params(self, s: float) -> float:
        """Weight params one serving group reads per decode step with s sequences in flight.

        Under uniform top-k routing each layer's routed experts are touched with probability
        f(s) = 1 - (1 - k/E)^s, so the read is the always-active params plus f(s) of the routed ones:
            (p_active - N_exp*k/E) + p_head + N_exp*f(s),   clamped at p_total.
        f(1) = k/E gives p_active + p_head (one token); f -> 1 as s grows (every expert). Uniform routing
        touches the most distinct experts, so for real (skewed) routing this is an upper bound."""
        read = self.p_active + self.p_head
        if self.p_routed and s > 1:
            k_E = self.experts_per_tok / self.n_experts
            read += self.p_routed * ((1.0 - (1.0 - k_E) ** s) - k_E)
        return min(read, self.p_total)

    @property
    def p_head(self) -> float:
        """Unembedding (LM head) params."""
        return self.d_model * self.vocab

    @property
    def p_embed(self) -> float:
        """Embedding table params (+ head if untied)."""
        n = 1 if self.tied_embeddings else 2
        return n * self.d_model * self.vocab

    @property
    def attn_dim(self) -> float:
        """Per-head score + value width in prefill and training: 2*head_dim, or D_k + D_r + D_v for
        (naive) MLA."""
        if self.attention == "mla":
            return self.qk_nope_dim + self.qk_rope_dim + self.v_head_dim
        return 2 * self.head_dim

    @property
    def attn_dim_decode(self) -> float:
        """The same in decode: absorbed MLA scores and weights values against the r_kv-wide latent,
        2*r_kv + D_r."""
        if self.attention == "mla":
            return 2 * self.kv_lora_rank + self.qk_rope_dim
        return 2 * self.head_dim

    @property
    def attn_coef(self) -> float:
        """L*H*attn_dim/2 (= N*H*L for MHA): the per-(query,key) attention FLOP coefficient for prefill
        and training, without the leading 2/4 coefficient."""
        return self.n_layers * self.n_q_heads * self.attn_dim / 2

    @property
    def attn_coef_decode(self) -> float:
        """L*H*attn_dim_decode/2: the decode counterpart of attn_coef."""
        return self.n_layers * self.n_q_heads * self.attn_dim_decode / 2

    @property
    def kv_elems_per_tok(self) -> float:
        """KV-cache elements per token, all layers: 2*n_kv_heads*head_dim per layer, or r_kv + D_r for MLA."""
        if self.attention == "mla":
            return self.n_layers * (self.kv_lora_rank + self.qk_rope_dim)
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim

    @property
    def kv_head_shards(self) -> int:
        """Ways tensor parallelism can split the KV cache by head. MLA's latent is shared by every head,
        so it can only be split by sequence."""
        return 1 if self.attention == "mla" else self.n_kv_heads


    def attn_significance_T(self, fraction: float = 0.20) -> float:
        """
        Context length where dot-product attention's FLOPs make up a significant `fraction` of the layer's
        FLOPs.
        Derived on the SAME basis the actual c_attn term uses (attn_coef = N*H*L, not D*L):
        per token, attn ~ causal_coef*T*attn_coef and layers ~ 2*p_active, so with the
        causal coefficient 2 the ratio is T*attn_coef/p_active  =>  T = frac*p_active/attn_coef.
        Note this is much SMALLER for MoE (small P_active) at the same N, H, L.
        """
        return fraction * self.p_active / self.attn_coef


@dataclass
# Data about the Reinforcement Learning (RL) run being performed
class RLSpec:
    prompts_per_batch: int
    responses_per_prompt: int           # group size G
    prompt_len: int                     # mean prefill length
    response_len_mean: float            # E[R]. Expected response length
    response_len_cv: float = 0.0        # coefficient of variation, for E[R^2]
    max_response_len: Optional[int] = None
    n_prompts_total: Optional[int] = None
    n_epochs: int = 1
    n_steps_override: Optional[int] = None
    prefix_caching: bool = True           # Share the prefill cache across the G responses
    # Oversampling 
    success_rate: Optional[float] = None        # probability of task success. If given, it's used to derive the oversampling ratio
    oversample_override: Optional[float] = 1    # Manual input for the oversampling ratio

    def __post_init__(self):
        # A batch of 0 rollouts is not a valid RL config (there's no data to train on), and
        # left unchecked it causes n_waves = ceil(0/x) = 0 a few layers down in model.py, which
        # turns into a 0/0 ZeroDivisionError deep inside rollout_terms() -- fail here instead,
        # at construction, with a message that actually points at the problem.
        if self.prompts_per_batch <= 0:
            raise ValueError(f"prompts_per_batch must be >= 1, got {self.prompts_per_batch}")
        if self.responses_per_prompt <= 0:
            raise ValueError(f"responses_per_prompt must be >= 1, got {self.responses_per_prompt}")

    @property
    def size_batch(self) -> int:
        return self.prompts_per_batch * self.responses_per_prompt

    @property
    def context_len(self) -> float:
        return self.prompt_len + self.response_len_mean

    @property
    def er2(self) -> float:
        """E[R^2] = Var + E[R]^2, needed by the quadratic (attention / KV) terms."""
        var = (self.response_len_cv * self.response_len_mean) ** 2
        return var + self.response_len_mean ** 2

    def oversample_ratio(self) -> float:
        """Oversampling ratio.
        When a success rate is given, it's derived from zero-advantage filtering.
        A group of G binary-reward samples is discarded iff all G agree,
        so the fraction of accepted samples is f = 1 - [p^G + (1-p)^G] and oversample_ratio = 1/f.

        PRECEDENCE IS DELIBERATE: `oversample_override` wins over `success_rate`, and it defaults
        to 1 -- so the derived path only runs when the override is explicitly set to None. Real
        per-dataset success rates are hard to obtain and vary a lot, so a measured/calibrated omega
        is preferred to a derived one. Caveat if you do use the derived path: f is strongly
        non-linear and real RL datasets are BIMODAL in difficulty, so evaluating f at a single mean
        p understates omega badly -- the correct quantity is omega = 1/E_p[f(p)] over the prompt
        difficulty distribution (measured: 1.5-4.7x vs ~1.0 from the single-p form)."""
        if self.oversample_override is not None:
            return self.oversample_override
        if self.success_rate is None:
            return 1.0
        p, G = self.success_rate, self.responses_per_prompt
        f = 1.0 - (p ** G + (1.0 - p) ** G)
        return 1.0 / max(f, 1e-4) # Max caps oversampling at 10000


@dataclass
# Specifications for the training run's algorithm settings
class AlgoSpec:
    # Precision, in bytes per element
    b_weights_train: float = 2.0        # BF16 params on trainer
    b_grads: float = 2.0                
    b_optimiser: float = 8.0            # Adam momentum+variance fp32. Muon is lighter (see presets)
    b_weights_inf: float = 2.0          # Inference weights precision
    b_kv: float = 2.0                   # KV cache precision
    
    # Throughput multipliers relative to a bf16 dense peak (when other computational precisions are used)
    tput_mult_train: float = 1.0
    tput_mult_inf: float = 1.0
    
    # recomputation
    recomp_act: int = 0                 # 1 = Full activation checkpointing
    recomp_old: int = 0                 # 1 = Recomputation of old-policy logprobs on the trainer
    
    # loop structure
    opt_steps: int = 1                      # optimizer (minibatch) steps per rollout batch
    seqs_per_micro_per_gpu: float = 1.0     # gradient-accumulation micro-batch: this sets activation memory
    act_site_parallel: bool = False         # True: activations sequence/tensor-parallel sharded across the site
                                            #   (per-node micro-batch, independent of node size). False (default):
                                            #   data-parallel, one micro-batch per GPU (validation-calibrated path).
    
    compression_ratio: float = 1.0      # Weight compression factor
    grad_compression: float = 1.0       # Gradient compression on the trainer all-reduce
    # Off-policy staleness, in training steps. Two mechanisms share one lag budget (see max_lag):
    k_broadcast: float = 1.0            # Weights reach the inference pool once every k_broadcast steps.
                                        #   0    ON-POLICY: rollout, update and broadcast run serially, t_step = sum(stages).
                                        #   1    One-step off-policy: update and broadcast overlap generation, t_step = max(stages).
                                        #   >=2  The per-step broadcast cost is 1/k_broadcast of a full sync.
    k_rollout: float = 1.0              # Rollout pipelining depth: k_rollout batches are in generation at once, each on the
                                        #   policy version it started with and finished k_rollout steps later. A batch still
                                        #   takes the full generation time, but one completes every 1/k_rollout of it, at the
                                        #   cost of k_rollout x the sequences in flight (KV memory, then inference nodes).
                                        #   Needs an off-policy step (k_broadcast >= 1).
    staleness: Optional[float] = None   # Maximum staleness k. None = 2 k_broadcast + k_rollout - 1, where every stage fully
                                        #   overlaps. Below that the version chain can set the step (see model.simulate).
    include_attention: bool = True      # Add the compute for dot-product attention terms
    causal_attention: bool = True      # Whether the LM uses causal self attention or not to reduce FLOPs
    #   "peak"     -- KV cache allocated for a max-context sequence (giving a conservative lower bound on concurrency)
    #   "expected" -- KV cache allocated for the mean in-flight footprint P + E[R]/2 (optimistic)
    kv_provisioning: str = "peak"

    def __post_init__(self):
        if self.k_rollout < 1:
            raise ValueError(f"k_rollout must be >= 1, got {self.k_rollout}")
        if self.k_broadcast < 1 and self.k_rollout != 1:
            raise ValueError("rollout pipelining (k_rollout > 1) needs an off-policy step (k_broadcast >= 1)")
        if self.staleness is not None and self.k_broadcast >= 1 and self.staleness < self.k_broadcast + self.k_rollout - 2:
            raise ValueError(f"staleness must be >= k_broadcast + k_rollout - 2, got {self.staleness}")

    @property
    def max_lag(self) -> float:
        """Largest policy lag of a trained token, in steps: the trainer's version minus the version its
        response started on (AReaL's staleness bound eta, prime-rl's max_staleness). 0 when on-policy.
        With every stage overlapped, a version takes k_broadcast steps to arrive, serves k_broadcast batches, and
        each batch spends k_rollout steps in generation and one in the update."""
        if self.k_broadcast < 1:
            return 0.0
        return 2 * self.k_broadcast + self.k_rollout - 1 if self.staleness is None else self.staleness

    @property
    def causal_coef(self) -> float:
        """Leading coefficient on self-attention FLOPs: 2 under causal masking
        (only ~half of query,key pairs are computed), 4 otherwise."""
        return 2.0 if self.causal_attention else 4.0


@dataclass
# Cluster hardware specifications, assumed homogeneity of hardware.
class HWSpec:
    label: str                          # Name of hardware cluster
    n_nodes: int                        # Number of nodes in network
    node_flops: float                   # BF16 FLOP/s per node
    node_hbm: float                     # bytes per node
    gpus_per_node: int = 8              # Number of GPUs per node
    node_bw: float = 0.0                # bytes/s HBM bandwidth per node
    mfu: float = 0.40                   # Baseline compute-bound utilisation
    bw_eff: float = 0.85                # Achievable fraction of peak reported bandwidth
    penalty_para: float = 1.0           # Throughput penalty under model sharding (<=1)
    inf_tp: int = 1                     # Inference nodes per tensor-parallel serving group (1 = none)
    n_shard: int = 1                    # ZeRO-3 sharding degree (for trainer nodes)
    capacity_mult: float = 1.0          # Scales down node FLOPs AND bandwidth to represent heterogeneous / weaker hardware

    @property
    def flops(self) -> float:
        return self.node_flops * self.capacity_mult

    @property
    def bw(self) -> float:
        return self.node_bw * self.capacity_mult


@dataclass
# Specifies the distributed network's upload/download bandwidth (and topology) 
class NetSpec:
    bandwidth: float                   # bytes/s for the weight broadcast
    latency: float = 0.0               # seconds of fixed overhead
    train_bandwidth: Optional[float] = None    # bytes/s per trainer node for the gradient all-reduce.
                                               #   None = co-located trainer: sync treated as free
    train_latency: float = 0.0


@dataclass
# Specifies detail about prompt and reward verification times
class VerifySpec:
    mode: str = "rule"                  # Choice between "rule" vs "model" based verification
    seconds_per_rollout: float = 0.0    # rule-based, per rollout
    n_verifier_workers: int = 1         

    p_verifier: float = 0.0            # model-based verifier params
    verifier_flops: float = 0.0
    verifier_mfu: float = 0.4
    t_env_per_rollout: float = 0.0     # Environment latency per rollout


@dataclass
# Rahman's distributed-training penalties (penalties.py). enabled=False is the penalty-free model.
class PenaltySpec:
    enabled: bool = False
    mode: str = "relay"                 # Trainer straggler/failure mitigation (penalties.MODES): sync tail + goodput
    inf_mode: str = "async"             # Inference waves + broadcast fan-out. Streaming generation never waits on a slow node
    scenario: str = "expected"          # Compression-quality uncertainty: optimistic | expected | conservative
    error_feedback: bool = True

    # Trainer replica sync. The link is net.train_bandwidth; a co-located trainer uses the fabric below
    nic_bw_per_gpu: float = 50e9        # 400 Gb/s InfiniBand per GPU (DGX H100)
    fabric_latency: float = 1e-5        # seconds
    h_inner: Optional[int] = 1          # Local steps between syncs. 1 = DDP, the only well-defined RL case;
                                        #   None = smallest H that hides the sync (Rahman's DiLoCo, for parity only)
    streaming: bool = True              # Overlap the sync with the next step's compute

    # Pipeline parallelism, when one replica doesn't fit a trainer node
    pp_bw: Optional[float] = None       # bytes/s between stages. None = co-located fabric
    pp_latency: float = 1e-5            # seconds per stage handoff
    micro_batches: int = 8
    pp_compression: float = 4.0         # Activation compression at stage boundaries

    # Hardware failures
    failure_rate: float = 2.0e-5        # Per GPU-hour
    recovery_s: float = 600.0


@dataclass
# Data stored for a scenario analysis
class Scenario:
    name: str
    model: ModelSpec
    rl: RLSpec
    algo: AlgoSpec
    train_hw: HWSpec
    inf_hw: HWSpec
    net: NetSpec
    verify: VerifySpec
    notes: str = ""
    published: Optional[Dict[str, Any]] = None
    penalty: PenaltySpec = field(default_factory=PenaltySpec)