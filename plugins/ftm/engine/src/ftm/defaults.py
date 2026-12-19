"""Every tunable number and pinned version lives here and nowhere else."""

from __future__ import annotations

# ---- base model -------------------------------------------------------------
BASE_MODEL = "Qwen/Qwen3-1.7B"
BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BASE_LICENSE = "Apache-2.0"
BASE_PARAMS_B = 2.03
BASE_DOWNLOAD_GB = 4.1  # bf16 safetensors as published
THINK_PREFIX = "<think>\n\n</think>\n\n"  # non-thinking mode: empty think block on every answer
EOS_TOKEN = "<|im_end|>"

# ---- training stack (pinned, verified 2026-12-17) --------------------------
TORCH_VERSION = "2.15.0"
TORCH_CUDA_TAG = "cu132"
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu132"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
MIN_NVIDIA_DRIVER = 580  # CUDA 13.2 wheels
TRAIN_PACKAGES = [
    "transformers==5.27.1",
    "peft==0.22.0",
    "trl==1.20.0",
    "accelerate==1.16.0",
    "datasets==5.2.0",
    "sentencepiece>=0.2,<0.3",
    "protobuf>=4.21,<5",
    "numpy>=2.2,<3",
    "pyyaml>=6,<7",
    "httpx>=0.27,<1",
    "psutil>=5.9",
]
BITSANDBYTES = "bitsandbytes==0.51.0"
TRAIN_VENV_GB = 4.5  # torch cu132 wheel unpacks to ~3.1 GB, rest ~1 GB

# ---- export -----------------------------------------------------------------
LLAMA_CPP_FALLBACK_TAG = "b13085"  # what Ollama 0.40.22 vendors
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_SPARSE_PATHS = ["/convert_hf_to_gguf.py", "/conversion/", "/gguf-py/", "/requirements/"]
QUANT_LADDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]  # best quality first; pick first that meets targets
QUANT_FALLBACK = "Q8_0"  # producible by the converter alone (no llama-quantize)
BENCH_PROMPT = "Write three short sentences about the ocean."
BENCH_GEN_TOKENS = 128
BENCH_RUNS = 2
MERGED_GB = 3.5
GGUF_BF16_GB = 3.5

# ---- resources --------------------------------------------------------------
DISK_RESERVE_GB = 3.0  # never let a step leave less than this free
MIN_CUDA_USABLE_VRAM_GB = 3.0  # first run on a GPU; later runs use the need measured there (profile.measured_need)
# GPU memory a training process holds outside torch's allocator (CUDA context, cuBLAS workspaces). Measured 71 MB on
# Windows 11 (WDDM, GTX 1650, torch 2.15: per-process dedicated 2485 MB vs 2414 MB reserved); Linux counts the whole
# context in nvidia-smi (typically 0.3-0.5 GB), so the estimate there is conservative.
CUDA_CONTEXT_GB = {"windows": 0.1, "other": 0.4}
# Windows (WDDM) evicts part of other processes' VRAM under pressure and spills the rest to shared system memory
# instead of failing: on a GTX 1650 driving a 3440x1440 desktop, a run needing 2.49 GB started with 2.64 GB free,
# the desktop compositor gave back ~0.2 GB and steps ran at full speed (73 s, as with 3.43 GB free).
WDDM_VRAM_SLACK_GB = 0.2
WINDOWS_MAX_HOME_CHARS = 60
VRAM_STEP_UP_BELOW = 0.70
VRAM_STEP_DOWN_ABOVE = 0.92
MAX_OOM_RETRIES = 2
MIN_SEQ_LEN = 512

# ---- training tiers: (min_usable_vram_gb, seq_len, batch, grad_accum, r, alpha) -
# Effective batch is 16 everywhere. TRL 1.20's SFTTrainer scores the LM head in tiles (fused_lm_head) and never
# builds the full logits, but the tiers are sized as if it did, so a TRL change cannot make them run out of memory:
# full fp32 logits would take batch * seq_len * BASE_VOCAB_SIZE * 4 bytes, kept under MAX_LOGITS_VRAM_SHARE of each
# tier's minimum VRAM (17 GB: 2*4096 -> 4.6 GiB; 9 GB: 2*2048 -> 2.3 GiB; 5 GB: 1*2048 -> 1.2 GiB; 3 GB: 0.6 GiB).
BASE_VOCAB_SIZE = 151936  # Qwen3 lm_head rows
MAX_LOGITS_VRAM_SHARE = 0.3
VRAM_TIERS = [
    (17.0, 4096, 2, 8, 64, 128),
    (9.0, 2048, 2, 8, 32, 64),
    (5.0, 2048, 1, 16, 16, 32),
    (3.0, 1024, 1, 16, 16, 32),
]
MPS_TIER = (0.0, 1024, 1, 8, 16, 32)
CPU_SMOKE_TIER = (0.0, 512, 1, 1, 8, 16)
LORA_DROPOUT = 0.05
LEARNING_RATE = 2e-4
EPOCHS = 2
WARMUP_RATIO = 0.05
SEED = 42
OPTIM = "adamw_torch"
LOGGING_STEPS = 5

# ---- data / eval ------------------------------------------------------------
GOLDEN_SIZE = 40
GOLDEN_MIN = 12
GOLDEN_REAL_SHARE = 0.7
MIN_TRAIN_ROWS = 50
RECOMMENDED_TRAIN_ROWS = 300
NEAR_GOLDEN_JACCARD = 0.6
NEAR_GOLDEN_WARN_JACCARD = 0.4  # extend-golden lists pairs from here up as warnings (refuses at NEAR_GOLDEN_JACCARD)
NGRAM = 5
APPROX_CHARS_PER_TOKEN = 3.5  # token estimate when no tokenizer is available (data manifest)
JUDGE_BATCH_SIZE = 10
SPOT_CHECK_K = 5

# ---- loop -------------------------------------------------------------------
WIN_RATE_ACCEPT = 0.55
SCORE_MARGIN = 0.03
CHECK_PASS_TOLERANCE = 0.02  # the smallest check-pass drop the accept rule always allows
# ... widened to CHECK_NOISE_Z x the sampling-noise standard error of the rate difference, estimated
# from how often a model passes an item on one sampled answer and fails it on another
# (scoring.check_noise): a drop that seed noise explains is no regression. Real differences between
# the models never widen it. Measured: one unchanged model scored 25-28/40 on a check across 5 seeds.
CHECK_NOISE_Z = 1.64  # one-sided 95%
PLATEAU_ROUNDS = 3
MAX_ROUNDS_HARD_CAP = 30
SYNTH_REAL_GAP_WARN = 0.15

# ---- jobs -------------------------------------------------------------------
HEARTBEAT_SECONDS = 20
STALE_SECONDS = 180
WAIT_DEFAULT_SECONDS = 540  # stay under a 10-minute tool-call cap
WAIT_POLL_SECONDS = 5
JOB_PROGRESS_WRITE_SECONDS = 1.0  # throttle job-json rewrites from ctx.progress()
JOB_LAUNCH_WAIT_SECONDS = 10  # worker waits this long for start_job to record the launcher pid
CANCEL_GRACE_SECONDS = 5  # POSIX: SIGTERM, then SIGKILL after this long

# ---- serving ----------------------------------------------------------------
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL_PREFIX = "ftm-"
DEFAULT_GENERATION = {"temperature": 0.2, "max_tokens": 768, "num_ctx": 4096}
NON_THINKING_SAMPLING = {"top_p": 0.8, "top_k": 20}
MIN_TOKENS_PER_SEC = 15.0
MCP_MAX_PROMPT_CHARS = 32000
MCP_MAX_TOKENS = 4096
MCP_MAX_COMMENT_CHARS = 4000  # rate_output comment cap (corrections use MCP_MAX_PROMPT_CHARS)
MCP_ASK_TIMEOUT_S = 300.0  # one `ask` generation incl. a cold model load on a small GPU

# ---- graders / eval (F) -------------------------------------------------------
FIELD_MATCH_MIN_RATIO = 0.8  # field_match default: multiset overlap / max(len) vs reference
EVAL_ITEM_TIMEOUT_S = 300.0  # per golden item Ollama chat timeout (includes model load on item 1)
EVAL_TIMEOUT_RETRIES = 1  # retry a timed-out item this many times, then record it as failed
# Answers per golden item when sampling (temperature > 0): seeds SEED, SEED+1, ... Checks are scored
# as the pass fraction over the samples, so one unlucky draw does not decide a round. The first
# sample (seed SEED) is the item's `output`: the one judges, feedback and spot-checks see.
EVAL_SAMPLES = 3
EVAL_SAMPLES_MAX = 10
EVAL_SAMPLE_TIMEOUT_MAX_SHARE = 0.25  # this share of extra answers timing out, or more, fails the eval (retryable)

# ---- judging / rating / decide (G) ---------------------------------------------
SPOT_CHECK_LOWEST = 2  # spot-check picks: lowest judge quality ...
SPOT_CHECK_DISAGREE = 1  # ... biggest check-vs-judge disagreement, rest seeded-random
RATING_DISPLAY_CHARS = 1500  # truncate input/output/reference shown to the user for rating
FEEDBACK_SNIPPET_CHARS = 120  # output/evidence/comment snippets in feedback.md
FEEDBACK_MAX_EXAMPLES = 2  # snippets per failing-check cluster / rubric axis
DISK_PAUSE_MARGIN_GB = 2.0  # decide pauses when free disk < DISK_RESERVE_GB + this
SUGGEST_CHECK_FAIL_RATE = 0.10  # a check failing on >= this share of items gets targeted data
SUGGEST_WEAK_RUBRIC = 3.5  # mean 1-5 judge score below this is a weak rubric axis
SUGGEST_OVERFIT_LOSS = 0.15  # final train loss below this + worse score than champion => overfit
SUGGEST_UNDERFIT_DROP = 0.10  # loss still fell >= 10% over the last quarter of training => underfit
SUGGEST_MAX_EPOCHS = 5
SUGGEST_MAX_LORA_R = 64

# ---- hardware / profile / setup (B) --------------------------------------------
MIN_CUDA_COMPUTE_CAP = 7.5  # CUDA 13.x (cu132 wheels) dropped Maxwell/Pascal/Volta
BF16_MIN_COMPUTE_CAP = 8.0  # Ampere+ has bf16; below that train in fp16
MPS_MEMORY_FRACTION = 0.6  # Apple unified memory usable for training
# MPS trains LoRA on unquantized fp32 weights: 2.03B params * 4 B = ~8.1 GB, plus ~1-2 GB of activations /
# fp32 logits at seq 1024 and what macOS itself needs. Below this much unified memory training is blocked.
MPS_MIN_RAM_GB = 16.0
RAM_WARN_GB = 8.0  # CPU merge of the bf16 base needs ~2x its size in RAM
PROBE_TIMEOUT_S = 2.0  # Ollama /api/version probe
CMD_TIMEOUT_S = 15.0  # nvidia-smi / sysctl / --version probes
SMOKE_MAX_STEPS = 3  # --smoke trains this many optimizer steps
SEQ_LEN_ROUND = 256  # data-driven seq_len is rounded up to a multiple of this
MAX_SEQ_LEN = 8192  # upper bound accepted for a seq_len override
SETUP_PYTHON = "3.11"  # `uv venv --python` for the train venv
SETUP_PROGRESS_SECONDS = 15  # setup steps report progress (and heartbeat) at least this often

# ---- train (D) -----------------------------------------------------------------
SMOKE_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"  # --smoke default: tiny Qwen3, CPU, no quant
TRAIN_LOGGING_STEPS = 1  # log loss every optimizer step: loss_curve + early NaN guard
NAN_GUARD_STEPS = 10  # a NaN/inf loss within this many steps restarts once in fp32
# GTX 16xx (sm_75, no tensor cores) run fp16 GEMMs ~4.5x slower than fp32 (measured 0.37 vs 1.7 TFLOPs on a
# GTX 1650): when fp32 GEMM is this many times faster than fp16, QLoRA keeps fp16 weights but computes the
# 4-bit layers in fp32 with AMP off (2.75x faster per step at the same VRAM, measured 2026-12-17).
FP16_SLOW_RATIO = 2.0
OLLAMA_UNLOAD_WAIT_S = 15.0  # train: wait this long for unloaded ftm-* Ollama models to leave VRAM

# ---- ollama / export (E) -------------------------------------------------------
OLLAMA_HTTP_TIMEOUT_S = 30.0  # metadata calls: version / tags / ps / show / copy / delete / unload
OLLAMA_CREATE_TIMEOUT_S = 900.0  # `ollama create` copies a multi-GB GGUF into Ollama's blob store
BENCH_TIMEOUT_S = 300.0  # one bench generation, incl. a cold model load
LLAMA_CPP_TAG_URL = "https://raw.githubusercontent.com/ollama/ollama/v{version}/LLAMA_CPP_VERSION"
LLAMA_CPP_TAG_TIMEOUT_S = 10.0
# Disk estimates (bits per weight vs the bf16 checkpoint; K-quants are mixes, these are upper-ish averages).
QUANT_BITS_PER_WEIGHT = {"BF16": 16.0, "F16": 16.0, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q4_K_M": 4.9}
MERGE_SHARD_SIZE = "2GB"  # save_pretrained max_shard_size for the merged checkpoint
