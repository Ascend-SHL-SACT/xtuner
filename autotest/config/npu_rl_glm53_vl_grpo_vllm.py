import json
import os
from copy import deepcopy
from pathlib import Path

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.data_proto.rl_data import SampleParams
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLGlm53VLTokenizeFnConfig
from xtuner.v1.model.compose.glm53 import Glm53BaseConfig
from xtuner.v1.rl.advantage import GRPOAdvantageConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import (
    AgentLoopManagerConfig,
    SamplerConfig,
    SyncProduceStrategyConfig,
    TaskSpecConfig,
)
from xtuner.v1.rl.evaluator import EvaluatorConfig
from xtuner.v1.rl.judger import GEO3KJudgerConfig
from xtuner.v1.rl.loss import GRPOLossConfig
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.trainer import WorkerConfig
from xtuner.v1.rl.utils import AcceleratorResourcesConfig, CPUResourcesConfig
from xtuner.v1.train.rl_trainer import RLColocateTrainerConfig


work_dir = os.environ["WORK_DIR"]
model_path = os.environ["MODEL_PATH"]
data_path = os.environ["DATA_PATH"]
eval_data_path = os.environ["EVAL_DATA_PATH"]
media_root = os.environ["MEDIA_ROOT"]
enable_return_routed_experts = os.environ.get("ENABLE_RETURN_ROUTED_EXPERTS", "0")
enable_evaluate = eval_data_path != ""

# GLM-5.3 is a VL-wrapped config: the MTP layer count lives in text_config
# (top level has none). Speculative decoding uses the vllm_ascend mtp method,
# whose draft loads from the same checkpoint.
with Path(model_path, "config.json").open() as f:
    _hf_cfg = json.load(f)
enable_mtp_spec = _hf_cfg.get("text_config", _hf_cfg).get("num_nextn_predict_layers", 0) > 0

# geo3k geometry problems need a <think> section plus a \boxed{} answer; 2048
# response tokens cover the reasoning+answer at temperature 1.0 comfortably.
experimental_name = "grpo_geo3k"
total_train_steps = 5
global_batch_size = 64
prompt_repeat_k = 5
rollout_tp_size = 4
rollout_dp_size = 1
rollout_ep_size = 1
max_prompt_length = 1024
max_response_length = 2048
pack_max_length = 8192
train_optimizer_steps = 1
hf_interval = 100
enable_initial_evaluate = False
evaluate_step = 10

# 1. resources
resources = AcceleratorResourcesConfig(
    accelerator="NPU",
    num_workers=16,
    num_cpus_per_worker=6,
    cpu_memory_per_worker=16 * 1024**3,
)

# 2. rollout
rollout_config = RolloutConfig(
    env=experimental_name,
    device=resources.accelerator,
    model_path=model_path,
    dtype="bfloat16",
    tensor_parallel_size=rollout_tp_size,
    data_parallel_size=rollout_dp_size,
    expert_parallel_size=rollout_ep_size,
    # Leaves ~3 GiB for the engine wake-up transient on the 61.27 GiB-visible
    # cards; geo3k sequences are short, so the smaller KV pool does not bind
    # rollout concurrency.
    gpu_memory_utilization=0.80,
    context_length=max_response_length + max_prompt_length,
    enable_return_routed_experts=enable_return_routed_experts == "1",
    extra_rollout_config={
        **(
            {
                "vllm_speculative_config": {
                    "method": "mtp",
                    "num_speculative_tokens": 1,
                    "enforce_eager": True,
                },
            }
            if enable_mtp_spec
            else {}
        ),
    },
)

# sampling params
training_sample_params = SampleParams(max_tokens=max_response_length)
evaluation_sample_params = deepcopy(training_sample_params)
evaluation_sample_params.top_p = 1.0
evaluation_sample_params.temperature = 0.0
evaluation_sample_params.top_k = 1

# 3. datasets
train_dataset_cfg = [
    {
        "dataset": DatasetConfig(
            name=experimental_name,
            anno_path=data_path,
            class_name="VLMJsonlDataset",
            media_root=media_root,
            sample_ratio=1.0,
        ),
        "tokenize_fn": RLGlm53VLTokenizeFnConfig(processor_path=model_path, max_length=max_prompt_length),
    }
]
dataloader_cfg = DataloaderConfig(
    dataset_config_list=train_dataset_cfg,
    pack_max_length=pack_max_length,
    collator="fake_collator",
    pack_level="none",
)
eval_dataset_cfg = [
    {
        "dataset": DatasetConfig(
            name=experimental_name,
            anno_path=eval_data_path if enable_evaluate else data_path,
            class_name="VLMJsonlDataset",
            media_root=media_root,
            sample_ratio=1.0,
        ),
        "tokenize_fn": RLGlm53VLTokenizeFnConfig(
            processor_path=model_path, max_length=max_prompt_length, ignore_multimodal_info=True
        ),
    }
]
eval_dataloader_cfg = DataloaderConfig(
    dataset_config_list=eval_dataset_cfg,
    pack_max_length=pack_max_length,
    collator="fake_collator",
    pack_level="none",
)

# 4. judger
judger_config = GEO3KJudgerConfig(
    cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
)

# 5. train worker
# Full VL compose config: vision tower + projector + GLM-5.3-Flash text MoE,
# all three parts trainable.
model_cfg = Glm53BaseConfig.from_hf(model_path)
model_cfg.freeze_vision = False
model_cfg.freeze_projector = False
# NPU fused backends: the fp32 reference producer materializes a full q@k^T
# score matrix (OOM at pack 8192); torch_npu is the fused DSA producer and the
# same layout contract GLM-5.3's kpool indexer emits natively.
if hasattr(model_cfg.text_config.attention, "sparse_mla_backend"):
    model_cfg.text_config.attention.sparse_mla_backend = "torch_npu"
if hasattr(model_cfg.text_config.attention, "indexer_backend"):
    model_cfg.text_config.attention.indexer_backend = "torch_npu"
# Router logits in native bf16; fp32 routing raises the memory baseline on long
# packs.
model_cfg.text_config.router_compute_dtype = os.environ.get("MOE_ROUTER_COMPUTE_DTYPE", "native")
# SwapAdamW parks exp_avg/exp_avg_sq in pinned host memory and streams them
# per-parameter at step time; on-device 2x fp32 optimizer state OOMs at 30B
# scale alongside the fp32 master weights + grads.
optim_cfg = AdamWConfig(lr=1e-6, foreach=False, swap_optimizer=True)
loss_cfg = GRPOLossConfig(
    policy_loss_cfg=dict(
        cliprange_high=0.2,
        cliprange_low=0.2,
        loss_type="vanilla",
    ),
    ignore_idx=-100,
    use_kl_loss=False,
    kl_loss_coef=0.001,
    kl_loss_type="low_var_kl",
    mode="chunk",
    chunk_size=512,
)
lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0, lr_min=1e-6)
# RL's TrainingWorker builds TrainEngine directly and skips the Trainer-side
# ep_size reconciliation; model_cfg ep_size must equal fsdp ep_size explicitly.
fsdp_ep_size = int(os.environ.get("FSDP_EP_SIZE", "8"))
model_cfg.text_config.ep_size = fsdp_ep_size
fsdp_cfg = FSDPConfig(
    torch_compile=False,
    cpu_offload=False,
    ep_size=fsdp_ep_size,
    recompute_ratio=float(os.environ.get("RECOMPUTE_RATIO", "1.0")),
)
train_worker_cfg = WorkerConfig(
    model_cfg=model_cfg,
    load_from=model_path,
    optim_cfg=optim_cfg,
    loss_cfg=loss_cfg,
    lr_cfg=lr_cfg,
    fsdp_cfg=fsdp_cfg,
    # SP shards the packed sequence across ranks; raise via XTUNER_SP_SIZE.
    sp_size=int(os.environ.get("XTUNER_SP_SIZE", "1")),
    optimizer_steps=train_optimizer_steps,
    pack_max_length=pack_max_length,
    profile_memory=os.environ.get("PROFILE_MEMORY", "0").lower() in ("1", "true", "yes", "on"),
    profile_time=os.environ.get("PROFILE_TIME", "0").lower() in ("1", "true", "yes", "on"),
    profile_step=[int(x) for x in os.environ.get("PROFILE_STEP", "").split(",") if x],
    update_weight_bucket_size_in_gb=2.0,
)

# 6. agent loop managers
agent_loop_config = SingleTurnAgentLoopConfig(
    hf_checkpoint=model_path,
    sample_params=training_sample_params,
)
agent_loop_manager_cfg = AgentLoopManagerConfig(
    tasks=TaskSpecConfig(
        task_name="train_task",
        agent_loop_config=agent_loop_config,
        judger_config=judger_config,
        produce_strategy_config=SyncProduceStrategyConfig(),
        sampler_config=SamplerConfig(dataloader_cfg=dataloader_cfg, prompt_repeat_k=prompt_repeat_k),
    ),
)

eval_agent_loop_config = SingleTurnAgentLoopConfig(
    hf_checkpoint=model_path,
    sample_params=evaluation_sample_params,
)
eval_agent_loop_manager_cfg = AgentLoopManagerConfig(
    tasks=TaskSpecConfig(
        task_name="eval_task",
        agent_loop_config=eval_agent_loop_config,
        judger_config=judger_config,
        sampler_config=SamplerConfig(dataloader_cfg=eval_dataloader_cfg, prompt_repeat_k=1),
    ),
)

# 7. trainer
trainer = RLColocateTrainerConfig(
    resources=resources,
    train_worker_cfg=train_worker_cfg,
    rollout_config=rollout_config,
    tokenizer_path=model_path,
    replay_buffer_config=SyncReplayBufferConfig(),
    agent_loop_manager_cfg=agent_loop_manager_cfg,
    eval_agent_loop_manager_cfg=eval_agent_loop_manager_cfg,
    evaluator_config=EvaluatorConfig(compute_metric_func=None),
    load_from=model_path,
    total_train_steps=total_train_steps,
    train_batch_size=global_batch_size,
    advantage_estimator_config=GRPOAdvantageConfig(eps=1e-8),
    enable_evaluate=enable_evaluate,
    enable_initial_evaluate=enable_evaluate and enable_initial_evaluate,
    evaluate_step=evaluate_step,
    work_dir=work_dir,
    hf_interval=hf_interval,
    exp_tracker="jsonl",
)
