from dataclasses import dataclass, field, fields
from logging import getLogger
from typing import Optional
from pathlib import Path
from typing import List, Dict
import math
import os
import json
import math

from xllm.configuration import Config
from xllm.distributed import (
    model_parallel_is_initialized,
    get_data_parallel_world_size,
    get_data_parallel_rank,
    get_context_parallel_rank,
    get_model_parallel_rank
)
from xllm.distributed.slurm import get_world_size
from xllm.utils import get_default_training_half


logger = getLogger()


@dataclass
class TokenizerConf(Config):
    # Config for processing different types of data
    type: str = 'llama2'  # Supports llama2/sentencepiece, llama3, or huggingface
    path: Optional[str] = None  # Path to the tokenizer folder
    use_bos: bool = False  # True adds the BOS token at beginning of each sequence
    num_reserved_special_tokens: int = 0  # Reserved tokens used by SentencePiece tokenizer, multiples of 256
    template_dict_json: Optional[str] = None  # Allows different chat templates to be used in runtime for HF tokenizer. The json str should have a template name to template file relative path mapping.

    @property
    def tokenizer_path(self) -> str:
        assert self.path is not None
        return self.path

    def __post_init__(self):
        if self.template_dict_json is not None:
            json.loads(self.template_dict_json)


@dataclass
class DataLoaderConfig(Config):
    buffer_size: int = 512  # The num of tokens in buffer is buffer_size * seq_len
    num_workers: int = 1  # Tokenizer worker threads during buffer refill
    packing_type: str = "simple"  # Sequence packing strategy: simple = concatenation, bestfit = find best sequence to pack into to reduce truncations
    skip_long_docs: bool = False  # True skips overlong non-text docs; otherwise they are split into seq_len chunks
    max_consecutive_skips: int = 10000  # Fail a source that repeatedly produces no tokenized sample
    drop_datasets: str = ""  # Comma-separated dataset paths, as written in the checkpoint's --data, to discard on resume


@dataclass
class SlurmConf(Config):
    is_slurm_job: bool = False
    global_rank: int = -1  # The rank of current process in entire distributed training job. 0 is the main process
    world_size: int = -1  # The total ranks of the entire distributed training job

    # Slurm parameters for async eval jobs
    partition: Optional[str] = None
    account: Optional[str] = None
    qos: Optional[str] = None
    mem_gb: Optional[int] = None
    time: int = 3 * 24 * 60  # 3 days for default
    timeout_min: int = 3 * 24 * 60  # 3 days for default
    gpus_per_node: int = 8
    cpus_per_task: int = 10
    additional_params: Optional[str] = None

    def set_values(self, is_slurm_job, global_rank, world_size):
        self.is_slurm_job = is_slurm_job
        self.global_rank = global_rank
        self.world_size = world_size

    @property
    def is_master(self) -> bool:
        return self.global_rank == 0

    def __post_init__(self):
        if self.additional_params is not None:
            json.loads(self.additional_params)


@dataclass
class AdamWRoleConf(Config):
    """One role's AdamW values. None: the configured optim.adamw.* one."""
    lr: Optional[float] = None  # In place of optim.adamw.lr
    epsilon: Optional[float] = None  # In place of optim.adamw.epsilon
    weight_decay: Optional[float] = None  # In place of optim.adamw.weight_decay; 0 turns it off


@dataclass
class AdamWConf(Config):
    # AdamW: every parameter with optimizer=adamw; with optimizer=muon, those Muon does not take (embedding, norms, head).
    lr: float = 1e-3  # learning rate after warmup
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon: float = 1e-8
    weight_decay: float = 0.1  # decoupled weight decay
    # Per-role values (optim.optimizer=muon or adamw). Modules tag their parameters with a role (register_role,
    # xllm/optim/roles.py); AdamW then steps one param group per role, each at the values above unless the role
    # replaces them. All unset: one AdamW group, as before. The matrices have no role: they take optim.muon's values
    # with Muon, the values above with standalone AdamW.
    # Scaling rules (muP, Complete(d)P) are the launcher's: it sets these, model.embed_multiplier and the init stds.
    embed: AdamWRoleConf = field(default_factory=AdamWRoleConf)
    affine_vector: AdamWRoleConf = field(default_factory=AdamWRoleConf)  # norm scales; no module registers it yet
    bias_vector: AdamWRoleConf = field(default_factory=AdamWRoleConf)  # additive biases; no module registers it yet
    hidden_vector: AdamWRoleConf = field(default_factory=AdamWRoleConf)  # norm gains, biases, gekko's conv kernels in the blocks
    final_norm: AdamWRoleConf = field(default_factory=AdamWRoleConf)
    readout: AdamWRoleConf = field(default_factory=AdamWRoleConf)
    router: AdamWRoleConf = field(default_factory=AdamWRoleConf)  # MoE and MoVA router weights

    def roles(self) -> Dict[str, "AdamWRoleConf"]:
        """role -> its values, for the roles AdamW steps."""
        return {f.name: getattr(self, f.name) for f in fields(self)
                if isinstance(getattr(self, f.name), AdamWRoleConf)}

    def roles_set(self) -> bool:
        """Whether any role replaces a value; if not, the optimizer keeps its two plain groups."""
        return any(role != AdamWRoleConf() for role in self.roles().values())

    def __post_init__(self):
        assert self.lr >= 0 and self.weight_decay >= 0 and self.epsilon > 0
        for name, role in self.roles().items():
            for value_name in ("lr", "weight_decay"):  # 0 is allowed: frozen / no decay
                value = getattr(role, value_name)
                if value is not None and not (math.isfinite(value) and value >= 0):
                    raise ValueError(f"optim.adamw.{name}.{value_name} must be finite and >= 0, got {value}")
            if role.epsilon is not None and not (math.isfinite(role.epsilon) and role.epsilon > 0):
                raise ValueError(f"optim.adamw.{name}.epsilon must be finite and > 0, got {role.epsilon}")


@dataclass
class MuonConf(Config):
    # Muon: the linear weights in the blocks (optimizer=muon). Defaults = the gekko4-0.9B recipe (lr 1e-3, wd 0.1,
    # Kimi rms_norm scale, no Nesterov): best of the 16.8M-token-batch lr x wd sweeps.
    lr: float = 1e-3  # learning rate after warmup
    momentum: float = 0.95
    nesterov: bool = False  # Nesterov momentum (Keller Jordan Muon, Moonlight)
    adjust_lr: str = "rms_norm"  # update scale: spectral_norm sqrt(fan_out / fan_in), rms_norm 0.2 sqrt(max(fan_out, fan_in)), or none (1)
    per_head: bool = True  # orthogonalize attention weights per head; false applies each spec's fan_out_override
    scale_shape: str = "block"  # shape whose fans give adjust_lr's scale: block (each Newton-Schulz block, e.g. one head) or whole (the whole weight)
    weight_decay: float = 0.1  # decoupled weight decay

    def __post_init__(self):
        assert self.adjust_lr in ["spectral_norm", "rms_norm", "none"]
        assert self.scale_shape in ["block", "whole"]
        assert self.lr >= 0 and self.weight_decay >= 0


@dataclass
class OptimConf(Config):
    optimizer: str = "adamw"  # adamw, or muon (Muon for linear weights in the blocks, AdamW for the rest)
    adamw: AdamWConf = field(default_factory=AdamWConf)
    muon: MuonConf = field(default_factory=MuonConf)
    warmup: int = 3000  # Num of steps for LR warmup. 0 means no warmup
    clip: float = 1.0  # Global gradient L2 norm clipping threshold, before applying loss scale.
    scheduler: str = "constant"  # LR scheduler: linear, cosine, constant, or wsd (warmup-stable-decay)
    lr_init_ratio: float = 1e-4  # The initial LR = lr_init_ratio * lr
    lr_end_ratio: float = 0.1  # The ending LR = lr_end_ratio * lr. Also the end value if using a cosine scheduler
    cycles: float = 1.0  # Cycles of half period of cosine scheduler. 1 means decaying from peak to lr_end_ratio
    wsd_decay_duration_steps: int = 0  # Number of steps in the WSD decay phase (wsd only; 0: no decay). Decay starts at total_steps - wsd_decay_duration_steps.
    wsd_decay_style: str = 'cosine'  # The curve type of decay phase in WSD scheduler: cosine or linear

    def __post_init__(self):
        assert self.optimizer in ['adamw', 'muon']
        assert self.scheduler in ['linear', 'cosine', 'constant', 'wsd']
        assert self.warmup >= 0
        if self.scheduler == 'wsd':
            assert self.wsd_decay_duration_steps >= 0, 'WSD decay duration must be >= 0 steps.'


@dataclass
class ModelConf(Config):
    arch: str = "transformer"  # Architecture: transformer or gekko
    ddp_backend: str = 'fsdp2'  # Distributed parameter sharding implementation: fsdp1 or fsdp2
    num_layers: int = 8
    model_dim: int = 1024  # Dimensions of token hidden state and residual stream
    efficient_attention_layer: Optional[str] = None  # efficient attention layer in hybrid models
    full_attn_layer_list: Optional[str] = None  # Comma separated list of full attention layer indices
    # Attention
    chunk_size: int = 2048  # Used for local attention, memory update in Gekko and prefilling.
    num_heads: int = 1  # Number of Query attention heads
    num_kv_heads: Optional[int] = None  # Number of Key/Value heads. None means = num_heads. Uses GQA when this is small.
    head_dim: Optional[int] = None  # Dimension of each Q/K head. None means = model_dim // num_heads
    v_head_dim: Optional[int] = None  # Dimension of each V head in Gekko. None means = head_dim
    qknorm: bool = False  # Whether to apply RMSNorm to Q/K heads in Transformer
    attn_act_func: str = 'softmax'  # softmax or softdelta
    apply_attn_gate: bool = False  # Whether to apply gating to attention output in Transformer
    attn_gate_func: str = 'softplus'  # silu or softplus
    causal_attn_backend: Optional[str] = None  # Attention operator backend: None = regular implementation, or choose between swift/flash/xattn
    sca_backend: str = 'xattn'  # Sliding Chunk Attention (SCA) operator backend (swift/flash/xattn).
    apply_bias_term: bool = False  # Whether the Gekko attention output gating projection W_r includes a bias term.
    ffn_hidden_dim: int = 2048  # Hidden dimension in dense FFN. MoE expert dimensions is set by expert_inter_dim.
    # Adaptive Working Memory (AWM)
    awm_orthogonal_update: bool = False  # Whether to apply orthogonal update when updating the memory in AWM
    apply_awm_gate: bool = False  # Whether to apply gating to AWM
    # MoE & MoVA
    mova_router_type: str = "topk"  # Router of the MoVA: topk or dynamic
    moe_router_type: str = "topk"  # Router of the MoE: topk or dynamic
    num_values: int = 0  # Num of value projections available for routing to in MoVA. 0 means MoVA off. Requires using MoE as well when using MoVA.
    num_activated_values: int = 0  # Num of activated value projections per token (top-k) in MoVA
    mova_router_scaling_factor: Optional[float] = None  # The scaling factor for outputs from selected values. None means no scaling
    mova_backend: str = 'torch'  # sequential, nested, torch, or te
    num_experts: int = 0  # Num of experts to be routed in each MoE layer (not counting shared experts). 0 means using dense FFN
    num_activated_experts: int = 0  # Num of activated experts per token (top-k)
    num_shared_experts: int = 0  # Num of shared experts for each token, in addition to routed experts
    num_dense_layers: Optional[int] = None  # Number of initial dense layers. If None, defaults to 0 when MoE is enabled, otherwise to all layers.
    expert_inter_dim: int = 0  # Hidden dimension of the FFN in a single expert.
    moe_latent_split: Optional[int] = None  # LatentMoE: routed experts run in a model_dim/split latent space, with split times the experts and top-k
    moe_router_score_func: str = 'sigmoid'  # sigmoid or softmax
    moe_router_bias_update: Optional[str] = None  # Router bias update methods.
    moe_router_bias_update_rate: Optional[float] = None  # Update rate for the router bias during backprop
    moe_router_bias_smebu_scaling_factor: Optional[float] = None  # SMEBU scaling factor
    moe_router_bias_smebu_momentum: Optional[float] = None  # SMEBU momentum
    moe_router_scaling_factor: Optional[float] = None  # The scaling factor for outputs from selected experts. None means no scaling
    moe_expert_backend: str = 'torch'  # sequential, nested, torch, or te
    moe_permutation_backend: str = 'triton'  # Token permutation and unpermutation backend: torch or triton
    # CEMA
    cema_ndim: int = 16
    cema_backend: str = 'seq'
    cema_residual: bool = False
    # Causal conv1d
    causal_conv_width: int = 4  # Width of Q/K/V causal convolution kernel in Gekko. Currently supports 1-4 tokens
    causal_conv_backend: str = 'triton'  # triton or fla
    causal_conv_weight_normalization: bool = True  # Whether to apply softmax normalization for causal convolution weights
    apply_conv_in_causal_attn: bool = False  # Whether to apply causal convs on qkv of MHA
    # Initialization
    init_mode: str = 'he'  # he, gaussian, xavier, or none (skipping init)
    init_std: Optional[float] = None  # Init std for gaussian; If None, deriving from input dimensions. he/xavier requires None
    init_embed_std: Optional[float] = None  # Std used to truncate normal init of embedding weights. If None, = 1 / sqrt(model_dim)
    init_logits_std: Optional[float] = None  # Std used to truncate normal init of output projection weights. If None, = 1 / sqrt(model_dim)
    init_router_std: Optional[float] = None  # Std used to truncate normal init of router projection weights. If None, = 1 / sqrt(model_dim)
    # Input & output
    vocab_size: int = -1  # Defined later by tokenizer
    # Normalization
    timenorm_num_groups: int = 32  # Num of groups of features used in timestep decay normalization in Gekko.
    timenorm_beta1: float = 0.999  # Used in timestep decay normalization.
    timenorm_beta2: float = 0.9999  # Used in timestep decay normalization.
    timenorm_sgc: Optional[float] = None  # surprise gain control in timestep decay normalization
    timenorm_backend: str = 'lookback'  # cub or lookback
    layernorm_num_groups: int = 1  # Num of groups of features in LayerNorm/RMSNorm.
    memory_efficient_norm: bool = False  # Whether to use norm output for backward to save activation memory. Unsupported by 'cub' timestep norm backend.
    norm_affine: bool = True  # Enable learnable scaling in attention/FFN input norms (plus bias for LayerNorm).
    timenorm_eps: float = 1e-5  # Used in timestep decay normalization.
    layernorm_eps: float = 1e-5
    rmsnorm_eps: float = 1e-6
    apply_rmsnorm: bool = False  # True = RMSNorm, False = LayerNorm
    residual_func: str = "base"  # Residual connection type: base/add means standard addition, ortho for orthogonal residuals.
    residual_heads: Optional[int] = None  # Num of feature groups for orthogonal residuals. Required when using residual_func='ortho'.
    residual_stream_width: int = 1  # stream width of residual connection
    # Rope base
    rope_base: float = 100000  # RoPE frequency base
    rope_head_dim: Optional[int] = None  # RoPE dimensions per Q/K head. None means full head_dim, 0 disables RoPE.
    apply_nope_in_causal_attn: bool = False  # Remove RoPE in causal attention if True.
    # Dropout rates
    dropout: float = 0.0  # Dropout rate for embeddings and for sublayer outputs before residual connections.
    hidden_dropout: float = 0.0  # Dropout rate for attention activations before output projection and for FFN intermediate activations.
    attention_dropout: float = 0.0  # Dropout rate for attention weights after softmax.

    swiglu: bool = False  # Whether to use SwiGLU in dense FFN. Otherwise uses SiLU.
    # Multiplier on the embedding output (the former scale_emb: sqrt(model_dim)). Norms that read the residual stream
    # automatically scale their eps by embed_multiplier^2 so this is an exact reparameterization of scaling every
    # branch output by 1 / embed_multiplier.
    embed_multiplier: float = 1.0
    layerwise_ckpt: bool = False  # Whether to enable activation checkpointing for each layer to save memory by recomputing forward during backprop.

    fused_block: bool = False  # Whether to use custom fused forward/backward implementations for training blocks; incompatible with layerwise_ckpt.
    # Recomputation switches
    recompute_q: bool = False  # Whether to recompute Q activations in fused block during backprop to save activation memory.
    recompute_v: bool = False  # Whether to recompute K/V activations in fused block.
    recompute_attention: bool = False  # Whether to recompute attention outputs in fused block. Applies to sliding chunk attention in Gekko.
    recompute_awk: bool = False  # Whether to recompute AWM outputs in fused block in Gekko.
    recompute_fc1_out: bool = False  # Whether to recompute fc1 outputs in dense FFNs or shared experts in fused block.
    recompute_fc3_out: bool = False  # Whether to recompute fc3 outputs in dense SwiGLU FFNs or shared experts in fused block.
    recompute_router: bool = False  # Whether to recompute router scores for MoE/MoVA in fused block.
    moe_prefetch_dispatch: bool = False  # At EP > TP, whether the backward of each fused MoE layer starts the first hop (to the expert group's other replicas) of the next layer's input dispatch, under its attention backward. Keeps the MoE input (T x D/TP per GPU) of each layer until then. No effect with moe_keep_dispatched.
    moe_keep_dispatched: bool = False  # Whether the fused block keeps each MoE layer's dispatched input (n x D per GPU, n its tokens) for backward, instead of sending it to the experts again.

    recompute_logits: bool = False  # Whether to recompute logits in output layer. Independent of fused_block. True = recompute logits and compute grad_X/grad_W during backward, False = precompute grad_X/grad_W during forward.

    @property
    def full_attention_layers(self) -> Optional[List[int]]:
        if self.full_attn_layer_list is None or len(self.full_attn_layer_list) == 0:
            return []

        layers = [int(layer_id) for layer_id in self.full_attn_layer_list.split(',')]
        return layers

    @property
    def stream_eps_scale(self) -> float:
        return self.embed_multiplier * self.embed_multiplier

    def __post_init__(self):
        assert self.arch in ['transformer', 'hybrid']
        assert self.ddp_backend in ['fsdp1', 'fsdp2']
        assert self.embed_multiplier > 0 and math.isfinite(self.stream_eps_scale), \
            f'model.embed_multiplier must be finite and > 0, got {self.embed_multiplier}'

        assert self.causal_attn_backend in [None, "swift", "flash", 'xattn']
        assert self.sca_backend in ["swift", "flash", 'xattn']
        assert self.mova_backend in ['sequential', 'nested', 'torch', 'te']
        assert self.moe_expert_backend in ['sequential', 'nested', 'torch', 'te']
        assert self.moe_permutation_backend in ['torch', 'triton']
        assert self.timenorm_backend in ['cub', 'lookback']
        assert self.causal_conv_backend in ['fla', 'triton']
        assert self.cema_backend in ['cub', 'seq']

        if self.fused_block:
            assert not self.layerwise_ckpt, 'disable layer-wise checkpointing when using fused block'

        if self.num_kv_heads is not None:
            assert self.num_heads % self.num_kv_heads == 0

        assert self.attn_act_func in ['softmax', 'softdelta']
        assert self.attn_gate_func in ['silu', 'softplus']
        assert self.residual_func in ['base', 'ortho', 'ihc']

        if self.num_values > 0:
            assert 0 < self.num_activated_values <= self.num_values
            assert self.num_experts > 0, "MoVA requires MoE."

        if self.num_experts > 0:
            assert 0 < self.num_activated_experts <= self.num_experts
            assert self.num_dense_layers is None or self.num_dense_layers <= self.num_layers
            assert self.expert_inter_dim > 0
            assert self.moe_router_type in ['topk', 'dynamic'], self.moe_router_type
            assert self.mova_router_type in ['topk', 'dynamic'], self.mova_router_type
            assert self.moe_router_score_func in ['softmax', 'sigmoid']
            if self.moe_router_type == 'dynamic' or self.mova_router_type == 'dynamic':
                assert self.moe_router_bias_update == 'qb', 'dynamic routing requires QB'
            if self.moe_router_bias_update is not None:
                assert self.moe_router_bias_update in ["sign", "sign_ctr", "smebu", "qb"]
                assert self.moe_router_bias_update_rate > 0.0, f"Invalid MoE router bias update rate: {self.moe_router_bias_update_rate}"
                if self.moe_router_bias_update == "smebu":
                    assert self.moe_router_bias_smebu_scaling_factor is not None
                    assert self.moe_router_bias_smebu_momentum is not None
        else:
            assert self.num_dense_layers is None

        if self.moe_latent_split is not None:
            assert self.num_experts > 0, "LatentMoE requires routed experts."
            assert isinstance(self.moe_latent_split, int) and self.moe_latent_split > 1
            assert self.model_dim % self.moe_latent_split == 0
            assert (self.model_dim // self.moe_latent_split) % self.layernorm_num_groups == 0

        assert self.timenorm_num_groups <= 256

        assert 0 <= self.dropout < 1
        assert 0 <= self.attention_dropout < 1
        assert 0 <= self.hidden_dropout < 1

        if self.apply_nope_in_causal_attn:
            assert self.arch == 'hybrid', 'NoPE requires hybrid architecture'

        if self.arch == 'hybrid':
            assert self.efficient_attention_layer in ['gekko', 'hare']

        if self.fused_block:
            assert self.causal_attn_backend is not None, 'requiring efficient attention when using fused block'


@dataclass
class ValidConf(Config):
    # Tasks to evaluate
    ppl_file_list: str = ""  # Comma separated list of files to eval PPL
    task_root: str = ""  # Root directory of tasks
    task_list: str = ""  # Comma separated list of tasks

    batch_size: int = 32  # Eval batch size per DP process.
    seq_len: int = 8192  # Input seq_len in tokens for PPL eval.
    n_batches: int = -1  # Max batches per PPL file per DP process used for PPL eval (<= 0 for full evaluation).

    # Decoding parameters
    use_sampling: bool = False  # Whether to sample during generations. False uses argmax greedy decoding.
    temperature: float = 1.0  # Divide logits by this value before sampling. Must be positive when sampling.
    top_k: int = 0  # Restrict sampling to the top-k tokens. 0 disables it.
    top_p: float = 0.0  # Cumulative prob threshold nucleus sampling. 0 disables it. >0 takes precedence over top_k.

    save_eval: bool = False  # Whether to save per-sample results to the eval output dir.

    @property
    def ppl_files(self) -> List[str]:
        paths = [path for path in self.ppl_file_list.split(",") if len(path) > 0]
        return paths

    @property
    def tasks(self) -> List[str]:
        tasks = [task for task in self.task_list.split(",") if len(task) > 0]
        assert len(tasks) == len(set(tasks))
        if "mmlu" in set(tasks):
            from xllm.eval.task.mmlu import MMLUTask
            tasks = [t for t in tasks if t != "mmlu"] + list(MMLUTask.mmlu_tasks.keys())
        
        if "arabic_mmlu" in set(tasks):
            from xllm.eval.task.arabic_mmlu import ArabicMMLUTask
            tasks = [t for t in tasks if t != "arabic_mmlu"] + list(ArabicMMLUTask.arabic_mmlu_tasks.keys())

        if "ruler" in set(tasks):
            from xllm.eval.task.ruler import RulerTask
            tasks = [t for t in tasks if t != "ruler"] + list(
                RulerTask.get_sub_tasks.keys()
            )
        return tasks

    def should_do_eval(self):
        return len(self.ppl_files) > 0 or len(self.tasks) > 0

    def __post_init__(self):
        # decoding params
        assert self.temperature >= 0
        assert self.top_k >= 0
        assert 0 <= self.top_p < 1

        # ppl files
        if len(self.ppl_files) > 0:
            assert len(self.ppl_files) == len(set(self.ppl_files))
            assert all(path.endswith(".jsonl") for path in self.ppl_files)
            assert all(Path(path).is_file() for path in self.ppl_files), self.ppl_files

        # tasks root dir
        if len(self.task_root) > 0:
            assert os.path.isdir(self.task_root), self.task_root

        # task dirs
        for task in self.tasks:
            task_dir = os.path.join(self.task_root, task)
            assert os.path.isdir(task_dir), task_dir


@dataclass
class HealthConf(Config):
    enabled: bool = False
    log_freq: int = 100
    query_key_stats: bool = False
    weight_norms: bool = False
    gradient_norms: bool = False
    logits_stats: bool = False
    gekko_stats: bool = False
    moe_stats: bool = False
    mova_stats: bool = False
    norm_gains: bool = False

    def check(self, model: ModelConf) -> None:
        families = (
            self.query_key_stats, self.weight_norms, self.gradient_norms, self.logits_stats,
            self.gekko_stats, self.moe_stats, self.mova_stats, self.norm_gains,
        )
        if not self.enabled:
            assert not any(families), "Health statistics require health.enabled=true"
            return
        assert self.log_freq > 0
        assert model.arch in ("transformer", "hybrid"), "Health metrics require Transformer or Hybrid"
        if model.arch == "hybrid":
            assert model.attn_act_func == "softmax", "Hybrid health metrics currently require softmax attention"
        assert not self.gekko_stats or model.arch == "hybrid", "Gekko statistics require model.arch=hybrid"
        assert not self.moe_stats or model.num_experts > 0, "MoE statistics require model.num_experts > 0"
        assert not self.mova_stats or model.num_values > 0, "MoVA statistics require model.num_values > 0"
        assert not (self.weight_norms or self.gradient_norms) or model.swiglu, "Matrix norms require SwiGLU"
        # The fused Gekko block does not apply the AWM forget gate, which then has no gradient to log.
        assert not (self.gradient_norms and model.arch == "hybrid" and model.fused_block and model.apply_awm_gate), (
            "Gradient norms require the AWM forget gate to be trained: model.fused_block does not apply it"
        )
        # FSDP1 keeps the gains inside flat parameters, where a per-channel minimum is not reachable.
        assert not self.norm_gains or model.ddp_backend == "fsdp2", "Norm gains require model.ddp_backend=fsdp2"


@dataclass
class TrainerConf(Config):
    slurm: Optional[SlurmConf]
    model: ModelConf
    optim: OptimConf
    valid: ValidConf
    tokenizer: TokenizerConf
    dataloader: DataLoaderConfig  # Configs for multi-source data loading.
    health: HealthConf  # Training health metrics, logged every health.log_freq steps.

    # Training data / iterator
    data: str = ""  # Comma seperated data mix. Each mix is formatted as path:weight:json_key:source_format. Weights need not sum to 1.

    # Output dir
    dump_dir: str = ""  # Root dir for training logs and checkpoints. Also searched for checkpoints to resume training.

    # Base model dir
    base_model_dir: Optional[str] = None  # Initializes training when dump_dir has no checkpoints to resume. Useful for a new training stage.
    reload_base_optim_state: bool = False  # Whether to also load optimizer state from the base model checkpoint.

    # Parallelism
    model_parallel_size: int = 1  # Num of model/tensor parallel.
    expert_parallel_size: Optional[int] = None  # Num of GPUs splitting the routed experts. If None, = model_parallel_size. A multiple of model_parallel_size dividing model.num_experts; EP / TP must divide DP. EP > TP needs fsdp2, and changing EP on resume needs dcp_for_optimizer (see README).
    context_parallel_size: int = 1  # Num of context parallel. Splits sequences along the token dimension.
    fully_sharded_size: Optional[int] = None  # Num of FSDP shard group. If None, = DP.

    # Logging
    disable_workers_print: bool = False  # Whether to disable logging from non-main training processes (workers).
    disable_logging: bool = False  # Whether to disable metric logging via MetricLogger, including JSONL, TensorBoard, and W&B.

    # Training hyperparameters
    batch_size: Optional[int] = None  # Num of sequences per DP rank per step. Set either this or global_batch_size.
    global_batch_size: Optional[int] = None  # Total batch size across DP ranks. Must be divisible by DP; batch_size is derived from this.
    seq_len: int = 8192  # Num of tokens in each sequence. Must be divisible by context_parallel_size * model.chunk_size.
    multi_segments: bool = True  # Whether to segment docs using BOS token. This will prevent attention across document boundaries.
    deterministic: bool = False  # Whether to request deterministic computations when supported.
    attn_stability_control: int = 0 # The high precision level for attention (only supported in xattn backend).

    steps: int = 100000  # Total number of training steps.
    dtype: str = get_default_training_half()  # Training compute dtype: bf16 (default), fp16, or fp32.
    loss_rescaling: bool = False  # Whether to enable dynamic loss scaling and overflow handling. Required for fp16.

    # MoE hyps
    moe_router_load_balancing_type: Optional[str] = None  # Router load balancing aux loss: dot or entropy. None disables it.
    moe_aux_loss_coeff: float = 0.0  # Coeff of router load balancing aux loss in the total training loss.
    moe_z_loss_coeff: float = 0.0  # Coeff for router z-loss.

    # FSDP parameters
    fp32_reduce_scatter: bool = True  # Whether to use fp32 for FSDP gradient reduction. Otherwise uses the training compute dtype.
    reshard_after_forward: bool = True  # Whether to release unsharded parameters after forward to save memory. Needs to gather them again for backward.
    forward_prefetch: bool = False  # Whether to prefetch parameters for better overlapping. Not supported by the current FSDP2 implementation.

    log_freq: int = 10  # Logs training metric summaries every N steps.
    dump_freq: int = 1000  # Saves checkpoint every N steps. Also save at the final step.
    eval_freq: int = 1000  # Evaluates every N steps. <= 0 disables it.
    gc_collect_freq: int = 1000  # Calls gc.collect() every N steps.
    sync_check_freq: int = 10000  # Interval for checking batch consistency within MP/CP groups before sequence splitting; <= 0 disables it.

    keep_n_last_checkpoints: int = 2  # Keeps the latest N checkpoints plus any retained eval checkpoints; -1 keeps all.
    keep_eval_checkpoints: bool = True  # Whether to additionally retain checkpoints used for evals.
    dcp_for_optimizer: bool = False  # Whether to use DCP optimizer state handling and loading. Also selects DCP for synchronous saves.
    async_checkpointing: bool = False  # Whether to save model and optimizer states async to reduce training stalls.
    async_eval_ngpus: int = -1  # Total GPUs for separate async eval jobs; <= 0 uses synchronous eval.

    # Wandb
    log_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_name: Optional[str] = None

    # Random seed
    seed: int = 1
    nccl_timeout: int = 3600  # NCCL timeout in seconds.

    cluster_check_level: int = 1  # Cluster check level at start. 0 will only log env. >=1 will run communication benchmarks in addition.

    @property
    def data_parallel_size(self) -> int:
        assert model_parallel_is_initialized()
        total_model_parallel_size = self.context_parallel_size * self.model_parallel_size
        assert self.slurm.world_size % total_model_parallel_size == 0
        size = self.slurm.world_size // total_model_parallel_size
        assert size == get_data_parallel_world_size()
        return size

    @property
    def data_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rank = self.slurm.global_rank // self.model_parallel_size // self.context_parallel_size
        assert rank == get_data_parallel_rank()
        return rank

    @property
    def context_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rid = (self.slurm.global_rank // self.model_parallel_size) % self.context_parallel_size
        assert rid == get_context_parallel_rank()
        return rid

    @property
    def model_parallel_rank(self) -> int:
        assert model_parallel_is_initialized()
        rid = self.slurm.global_rank % self.model_parallel_size
        assert rid == get_model_parallel_rank()
        return rid

    def check_expert_parallel_size(self):
        """expert_parallel_size (EP) splits the routed experts over TP x E_out GPUs: E_out = EP / TP consecutive
        data parallel replicas form an expert group, and each GPU owns num_experts / EP experts. The data parallel
        size is checked when the number of GPUs is known (a torchrun or Slurm launch)."""
        ep, tp, cp = self.expert_parallel_size, self.model_parallel_size, self.context_parallel_size
        n_experts = self.model.num_experts
        assert ep > 0, f"expert_parallel_size must be positive, got {ep}"
        assert ep % tp == 0, f"expert_parallel_size ({ep}) must be a multiple of model_parallel_size ({tp})"
        if ep != tp:
            assert n_experts > 0, (
                f"expert_parallel_size ({ep}) != model_parallel_size ({tp}) needs routed experts (model.num_experts > 0)"
            )
        if n_experts > 0:
            assert n_experts % ep == 0, f"model.num_experts ({n_experts}) must be divisible by expert_parallel_size ({ep})"
        world_size = self.slurm.world_size if self.slurm is not None and self.slurm.world_size > 0 else get_world_size()
        if world_size % (tp * cp) == 0:
            data_parallel_size = world_size // (tp * cp)
            assert data_parallel_size % (ep // tp) == 0, (
                f"expert_parallel_size / model_parallel_size ({ep} / {tp} = {ep // tp}) must divide the data parallel "
                f"size ({data_parallel_size} = {world_size} GPUs / (model_parallel_size {tp} x context_parallel_size {cp}))"
            )
        if ep != tp:
            # the routed experts are sharded on their own FSDP2 mesh
            assert self.model.ddp_backend == 'fsdp2', (
                f"expert_parallel_size ({ep}) > model_parallel_size ({tp}) needs model.ddp_backend fsdp2, "
                f"got {self.model.ddp_backend}"
            )
            assert self.model.moe_latent_split is None, (
                f"expert_parallel_size ({ep}) > model_parallel_size ({tp}) is not yet supported with moe_latent_split"
            )

    def __post_init__(self):
        # sanity check
        assert self.dtype in ["bf16", "fp16", "fp32"]
        if self.dtype == "fp16":
            assert self.loss_rescaling, "loss rescaling needed for fp16!"

        if self.optim.optimizer == "muon":
            assert self.model.ddp_backend == "fsdp2", "Muon requires FSDP2."
            assert self.dcp_for_optimizer, "Muon requires dcp_for_optimizer (sharded momentum)."
        if self.optim.adamw.roles_set():  # FSDP1 flattens the parameters, so the roles' tags no longer find them
            assert self.model.ddp_backend == "fsdp2", "per-role AdamW values (--optim.adamw.<role>.*) require FSDP2."

        # MoE
        if self.model.num_experts > 0:
            assert self.model.num_experts % self.model_parallel_size == 0, f"{self.model.num_experts}/{self.model_parallel_size}"
            # Shared-expert hidden activation is replicated across TP ranks, but train.py seeds CUDA RNG per global rank,
            # so each TP rank draws a different dropout mask before fc2's backward all-reduce (silently wrong gradients).
            assert not (
                self.model.num_shared_experts > 0 and self.model.hidden_dropout > 0 and self.model_parallel_size > 1
            ), "hidden_dropout > 0 with shared experts is not supported when model_parallel_size > 1"
        if self.expert_parallel_size is not None:
            self.check_expert_parallel_size()
        if self.moe_router_load_balancing_type is not None:
            assert self.moe_router_load_balancing_type in ['dot', 'entropy']
            assert self.moe_aux_loss_coeff >= 0.0
        # freq checks
        assert self.dump_freq % self.log_freq == 0
        assert self.eval_freq < 0 or (self.eval_freq % self.log_freq == 0)
        self.health.check(self.model)

        # async eval
        if self.async_eval_ngpus > 0:
            assert self.keep_eval_checkpoints
            assert self.async_eval_ngpus % self.model_parallel_size == 0, f"{self.async_eval_ngpus}/{self.model_parallel_size}"
            assert self.async_eval_ngpus % self.slurm.gpus_per_node == 0, f"{self.async_eval_ngpus}/{self.slurm.gpus_per_node}"
        if self.async_eval_ngpus > 0 or self.keep_eval_checkpoints:
            # be sure that we dump for each eval
            assert self.eval_freq < 0 or (self.eval_freq % self.dump_freq == 0)

        assert self.seq_len % self.model.chunk_size == 0, f"{self.seq_len}/{self.model.chunk_size}"
        assert self.valid.seq_len % self.model.chunk_size == 0, f"{self.valid.seq_len}/{self.model.chunk_size}"

        assert self.model.num_heads % self.model_parallel_size == 0, f"{self.model.num_heads}/{self.model_parallel_size}"
        assert self.model.layernorm_num_groups == 1 or self.model.layernorm_num_groups % self.model_parallel_size == 0, \
            f"{self.model.layernorm_num_groups}/{self.model_parallel_size}"
        if self.model.arch in ['hybrid'] or self.model.num_values > 0:
            assert self.model.layernorm_num_groups % self.model_parallel_size == 0, \
                f"{self.model.layernorm_num_groups}/{self.model_parallel_size}"
