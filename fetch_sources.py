#!/usr/bin/env python3
"""
Deterministic multi-source collector for YuGoAI Reading Desk v3.0.
Pure Python standard library. No credentials or cookies sent.
Collects:
  1. Open-source & frontier LLM models (HF API + /refs step probe + LMArena live leaderboard)
  2. Open-source pretraining / SFT / RL datasets (HF Datasets API + curated registry)
  3. Daily frontier stream candidates:
     - New models & official lab releases (OpenAI, DeepMind, Google Research, Qwen, HF Blog)
     - Open datasets (HF whitelisted orgs + high-signal trending LLM/RL datasets)
     - RL/Post-training & Pretraining papers (HF Daily Papers + OpenAlex strictly bounded <= today)
     - Whitelisted leaders & professors (Karpathy, Nathan Lambert/Interconnects, Raschka/Ahead of AI,
       苏剑林/科学空间, Lil'Log, EleutherAI, Cameron Wolfe, Latent Space, Dwarkesh, Simon Willison)
     - Hot community discussions (HN high-score LLM stories, Reddit r/LocalLLaMA & r/MachineLearning)
Applies strict anti-noise filtering and '另见' (also-seen-on) cross-source clustering.
Writes .state/raw-candidates.json.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlparse
import gzip
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".state"
OUT_FILE = STATE_DIR / "raw-candidates.json"
METHODS_HISTORY_FILE = STATE_DIR / "methods-history.json"
SOURCE_HEALTH_FILE = STATE_DIR / "source-health.json"
ARXIV_CACHE_FILE = STATE_DIR / "arxiv-query-cache.json"
BENCH_CACHE_FILE = STATE_DIR / "benchmarks-cache.json"
HF_MODEL_LIKES_CACHE = STATE_DIR / "hf-model-likes-cache.json"
HF_DS_LIKES_CACHE = STATE_DIR / "hf-ds-likes-cache.json"
HF_CURATED_CACHE = STATE_DIR / "hf-curated-cache.json"
HF_STEP_SUITES_CACHE = STATE_DIR / "hf-step-suites-cache.json"
HF_BACKTRACE_CACHE = STATE_DIR / "hf-backtrace-cache.json"
HF_ARENA_SEED_CACHE = STATE_DIR / "hf-arena-seed-cache.json"
HF_DS_LINKED_CACHE = STATE_DIR / "hf-ds-linked-cache.json"
PAPER_DS_LINK_CACHE = STATE_DIR / "paper-dataset-links-cache.json"
FRAMEWORK_RELEASES_CACHE = STATE_DIR / "framework-releases-cache.json"

HF_CACHE_SCHEMA_VERSION = 4

FETCH_DEADLINE_S = 140.0
PRE_STAGE_MIN_REMAINING_S = 115.0
MODELS_MIN_REMAINING_S = 90.0
CURATED_DS_MIN_REMAINING_S = 78.0
LEDGER_MIN_REMAINING_S = 65.0
PAPER_DS_MIN_REMAINING_S = 18.0
BENCH_GRACE_DAYS = 7
MAX_AUTO_MODELS_PER_ORG = 24
MAX_AUTO_MODELS_TOTAL = 320
MAX_HUB_REQUESTS_PER_RUN = 130
MAX_MODEL_LIST_HTTP = 24
MAX_DS_LIST_HTTP = 24
MAX_SHARED_DETAIL_HTTP = 8
MIN_FULL_CHECKPOINT_BYTES = 100_000_000
MIN_FULL_CHECKPOINT_PARAMS = 50_000_000
DETAIL_EVIDENCE_VERSION = 3
MAX_ARXIV_GAP_QUERIES = 4
MAX_SEEDED_STEP_HTTP = 12
MAX_CURATED_STEP_HTTP = 24
MAX_GGUF_PARENT_FETCHES = 8
MAX_ARENA_SEED_QUERIES = 4
MAX_LINKED_DS_FETCHES = 8
MAX_PAPER_PDF_SCANS = 4
MAX_PAPER_DS_VERIFY = 8
PAPER_PDF_MAX_BYTES = 8 * 1024 * 1024
MAX_COLD_ORG_LIKES_FILLS = 15

METHOD_STAGES = ("pretrain", "data", "midtrain", "sft", "rl", "system")
METHOD_STAGE_LABELS = {
    "pretrain": "预训练与架构",
    "data": "数据工程与合成",
    "midtrain": "中训与长上下文",
    "sft": "SFT 与蒸馏",
    "rl": "RL 与后训练",
    "system": "训练系统与效率",
}

BENCHMARK_CATEGORIES = ("general", "math_reasoning", "coding", "agent", "longctx_multi", "safety_align")
BENCHMARK_CATEGORY_LABELS = {
    "general": "通用与知识",
    "math_reasoning": "数学与推理",
    "coding": "代码与软件工程",
    "agent": "Agent 与工具",
    "longctx_multi": "长上下文与多语言",
    "safety_align": "安全与对齐",
}

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
BJT = timezone(timedelta(hours=8))

# ==================== STRICT ANTI-NOISE & TOPIC RULES ====================
SPONSOR_OR_HYPE_RE = re.compile(
    r"\b(sponsor|sponsored|advertisement|giveaway|promo\s+code|webinar|job\s+opening|hiring|"
    r"gpt-?[678]\s+leak|leaked\s+weights?\s+rumor|agi\s+achieved\s+internally|shocking\s+ai)\b|"
    r"广告|推广|赞助|震惊|重磅泄露",
    re.I,
)

# Noise domains/topics that frequently false-match generic ML keywords
OFF_TOPIC_RE = re.compile(
    r"\b(locomotion|quadruped|humanoid\s+walk|bipedal|robotic\s+arm|robot\s+morphology|"
    r"robotic\s+planning|robotic\s+world\s+model|robot\s+polic\w*|use\s+robots|embodied\s+robot\w*|"
    r"open-?world\s+embodied|across\s+embodiments|crystal\s+generation|biomedicine|cancer\s+center|"
    r"manipulation\s+policy|autonomous\s+driving|self-?driving|lidar|3d\s+gaussian|nerf|"
    r"drug\s+discovery|protein\s+folding|for\s+biology|clinical\s+trial|medical\s+imaging|"
    r"mri\s+segmentation|satellite\s+imagery|federated\s+iot|smart\s+grid|"
    r"stock\s+price\s+prediction|crypto|nft|blockchain|ambassador\s+community\s+highlights|"
    r"arabic\s+asr|speech\s+recognition|product\s+rollout|global\s+rollout|"
    r"phased\s+rollout|feature\s+rollout|rollout\s+to\s+users)\b",
    re.I,
)

LLM_CONTEXT_RE = re.compile(
    r"\b(llm|llms|large\s+language\s+model|language\s+model|vlm|transformer|reasoning\s+model|"
    r"foundation\s+model|ai\s+model|ai\s+research|open[\s-]+source\s+ai|open[\s-]+weight\w*|"
    r"rlhf|grpo|dr\.?\s*grpo|rlvr|dpo|kto|orpo|simpo|ppo|dapo|gspo|cispo|vapo|rloo|"
    r"reinforce\+\+|reinforce-?k|post-?training|pre-?training|pretraining|mid-?training|"
    r"mixture[\s-]+of[\s-]+experts|\bmoe\b|scaling\s+law|tokenizer|tokenization|long[\s-]+context|"
    r"muon\s+optimizer|flashattention|kv\s+cache|mflashkv|inference\s+engine|speculative\s+decoding|"
    r"distillation|self-?distill\w*|synthetic\s+data|continual\s+learning|sparse\s+autoencoder|"
    r"diffusion\s+language|test-?time\s+training|test-?time\s+compute|test-?time\s+rl|ttrl|"
    r"verifiable\s+reward|verifiable\s+rl|reward\s+hacking|process\s+reward|policy\s+optimization|"
    r"policy\s+gradient|advantage\s+estimation|entropy\s+collapse|rollout\s+allocation|"
    r"recursive\s+self-?improvement|self-?evolving|on-?policy|off-?policy|offline\s+rlvr|"
    r"trillion-?parameter|credit\s+assignment|world\s+model\w*|jepa|latent\s+dynamics|"
    r"deepseek|qwen|llama|gemma|olmo|kimi|glm-?\d|smollm|apertus|marin|mistral|claude|opus\s*\d|sonnet\s*\d|"
    r"gpt-?[456]|gemini|mimo|nemotron|minimax|step-?3|internlm|k2-?horizon|nanbeige|"
    r"openai|anthropic|deepmind|thinking\s+machines|hugging\s*face|skydive|icml|neurips|iclr|openreview|"
    r"lecun|karpathy|sutskever|amodei|hassabis|open-?source\s+model|"
    r"verl|openrlhf|trl\b|nemo[\s-]+rl|skyrl|prime-?rl|open-?r1|search-?r1|vllm|sglang|megatron|torchtitan|"
    r"dolma|fineweb|common\s+pile|openthoughts)\b|"
    r"大模型|语言模型|预训练|中训|退火|后训练|强化学习|推理模型|推理引擎|开源模型|开源数据|分词器|缩放定律|优化器|注意力|稀疏架构|世界模型|多模态模型|人工智能研究|AI模型",
    re.I,
)

RL_STRICT_RE = re.compile(
    r"\b(grpo|dr\.?\s*grpo|rlvr|rlhf|dpo|kto|orpo|simpo|rloo|dapo|gspo|cispo|vapo|"
    r"reinforce\+\+|reinforce-?k|ttrl|test-?time\s+rl|rl-?zero|open-?r1|search-?r1|"
    r"verifiable\s+reward|verifiable\s+rl|offline\s+rlvr|reward\s+hacking|process\s+reward|"
    r"outcome\s+reward|reward\s+model|rubric\s+reward|rl\s+rewards?|rl\s+training|"
    r"policy\s+optimization|preference\s+optimization|policy\s+gradient|advantage\s+estimation|"
    r"credit\s+assignment|reasoning\s+rl|agentic\s+rl|multi-?turn\s+rl|long-?horizon\s+rl|"
    r"post-?training\s+rl|on-?policy\s+distill\w*|self-?distill\w*|entropy\s+collapse|"
    r"rollout\s+allocation|self-?verified\s+policy|asynchronous\s+rl|kl[\s-]+regulariz\w*|"
    r"rl\s+for\s+llm|llm\s+post-?training|evolution\s+strategies.*llm|"
    r"verl|openrlhf|trl\b|nemo[\s-]+rl|skyrl|prime-?rl|ppo\s+for\s+llm|"
    r"reinforcement\s+learning\s+for\s+llm|reinforcement\s+learning\s+from\s+verifiable|"
    r"reinforcement\s+learning\s+of\s+multi-?turn|reinforcement\s+learning\s+with\s+verifiable)\b|"
    r"强化学习|后训练|奖励模型|策略优化|偏好对齐|推理强化|可验证奖励|策略蒸馏",
    re.I,
)

PRETRAIN_STRICT_RE = re.compile(
    r"\b(pre-?train\w*|mid-?train\w*|annealing|cooldown|scaling\s+law|chinchilla|"
    r"data\s+mix\w*|data\s+curat\w*|data\s+filter\w*|deduplicat\w*|tokeniz\w*|"
    r"mixture[\s-]+of[\s-]+experts|\bmoe\b|muon|adamw|flashattention|linear\s+attention|"
    r"sparse\s+attention|\bmla\b|mamba|long[\s-]+context|rope\b|fp8|fp4|quantization-?aware|"
    r"jepa|i-?jepa|v-?jepa|vl-?jepa|joint[\s-]+embedding\s+predictive|world\s+model\w*|"
    r"latent\s+prediction|latent\s+dynamics|representation\s+learning|"
    r"distributed\s+training|fsdp|megatron|torchtitan|pipeline\s+parallel|step-?level\s+checkpoint)\b|"
    r"预训练|中训|退火|缩放定律|数据配比|分词器|优化器|注意力|稀疏|长上下文|分布式训练|世界模型|表征学习",
    re.I,
)

DATASET_STRICT_RE = re.compile(
    r"\b(dataset|corpus|corpora|pretraining\s+data|training\s+data|synthetic\s+data|"
    r"dolma|fineweb|finepdfs|atlantic-?cc|nemotron-?cc|common\s+pile|openthoughts|txt360|"
    r"openr1-?math|dapo-?math|ultra-?terminal|swe-?lego|terminal-?lego|rlvr\s+dataset)\b|"
    r"开源数据|数据集|预训练语料|合成数据",
    re.I,
)

# 6-stage model training method & algorithm classifiers (broadened beyond RL & Pretraining)
METHOD_OFF_TOPIC_RE = re.compile(
    r"\b(motion\s+mamba|humanoid|quadruped|locomotion|robot\w*|embodied|manipulat\w*|"
    r"spatial-?language-?action|vision-?language-?action|\bvla\b|"
    r"3d\s+(?:scene|mesh|recon|gauss|asset|object|generat|world)|video\s+generat\w*|"
    r"visual\s+generat\w*|vector\s+quantiz\w*|"
    r"text-?to-?(?:image|video|3d|audio|speech|music)|image\s+generat\w*|image\s+edit\w*|"
    r"color\s+(?:edit\w*|grad\w*)|photographic|image\s+restor\w*|super-?resolution|"
    r"object\s+detection|semantic\s+segmentation|"
    r"talking\s+head|avatar|computer\s+graphics|rendering|audio\s+generat\w*|music\s+generat\w*|"
    r"speech\s+(?:synthesis|recognition)|asr\b|tts\b|"
    r"eeg\b|electroencephalog\w*|ecg\b|mri\b|ct\s+scan|interatomic|molecular|hessian\s+interatomic|"
    r"peptide|proteom\w*|mass\s+spectrom\w*|biomedical|clinical|medical|pathology|"
    r"radiology|protein|drug\s+discovery|genomic|catalyst|crystal\s+structure|materials?\s+science|"
    r"satellite|remote\s+sensing|weather\s+forecast\w*|climate\s+model|seismic|battery|"
    r"autonomous\s+driving|lidar|point\s+cloud|traffic\s+flow|"
    r"financial\s+forecast|stock\s+price|recommendation\s+system|click-?through|ctr\s+predict\w*|"
    r"time[\s-]+series\s+forecast\w*|cyber\s*security|cyber\w*playground|vulnerabilit\w*)\b|"
    r"遥感|卫星|光谱|脑电|医学影像|临床|病理|蛋白质|分子|药物发现|气候预测|天气预报|"
    r"自动驾驶|激光雷达|具身|机器人|图像生成|图像编辑|视频生成|语音合成|语音识别|股票预测|推荐系统",
    re.I,
)

# Strict LLM / language / reasoning / transformer training context (no generic 'foundation model' / 'pretraining' bypass!)
METHOD_LLM_CONTEXT_RE = re.compile(
    r"\b(llm|llms|large\s+language\s+model\w*|language\s+model\w*|vlm|vlms|multimodal\s+language|"
    r"reasoning\s+model\w*|transformer\w*|autoregressive\s+language|diffusion\s+language|"
    r"grpo|dr\.?\s*grpo|rlvr|dapo|gspo|cispo|vapo|rlhf|dpo|kto|orpo|simpo|rloo|ttrl|rl-?zero|"
    r"verifiable\s+reward\w*|verifiable\s+rl|reward\s+hacking|process\s+reward|rubric\s+reward|"
    r"agentic\s+(?:rl|llm|post-?training|reasoning)|multi-?turn\s+rl|"
    r"mixture[\s-]+of[\s-]+experts|\bmoe\b|tokeniz\w*|long[\s-]+context|rope\b|yarn\b|"
    r"flash-?attention|kv[\s-]+cache|megatron|fsdp|torchtitan|deepspeed|mxfp4|mxfp8|nvfp4|fp8|fp4|"
    r"speculative\s+decoding|training-?inference\s+mismatch|bitwise[\s-]+(?:identical|consistent)|"
    r"asynchronous\s+rl|async\s+rl|rollout\s+(?:engine|allocation|worker)|"
    r"verl\b|openrlhf|trl\b|skyrl|prime-?rl|nemo[\s-]+rl|vllm|sglang|datatrove|nemo[\s-]+curator|llama-?factory|"
    r"muon\s+optimizer|\bmhc\b|hyper-?connection\w*|jepa|world\s+model\w*|scaling\s+law\w*|"
    r"mid-?train\w*|continued\s+pre-?train\w*|chain-?of-?thought|on-?policy\s+distill\w*|"
    r"deepseek|qwen|llama|gemma|olmo|kimi|glm-?\d|smollm|apertus|marin|mistral|claude|gpt-?[456]|gemini|nemotron|"
    r"fineweb|dolma|common\s+pile|openthoughts)\b|"
    r"大模型|大语言模型|语言模型|推理模型|多模态大模型|混合专家|分词器|长上下文|缩放定律|"
    r"思维链|可验证奖励|奖励作弊|策略蒸馏|指令微调|监督微调|偏好对齐|世界模型|扩散语言模型",
    re.I,
)

SYSTEM_METHOD_RE = re.compile(
    r"\b(megatron|fsdp|torchtitan|deepspeed|flash-?attention|fp8|fp4|mxfp4|mxfp8|nvfp4|"
    r"quantized\s+training|quantization-?aware\s+training|\bqat\b|low-?precision\s+training|"
    r"distributed\s+training|pipeline[\s-]+parallel\w*|tensor[\s-]+parallel\w*|context[\s-]+parallel\w*|"
    r"expert[\s-]+parallel\w*|sequence[\s-]+parallel\w*|data[\s-]+parallel\w*|zero-?[123]\b|"
    r"kernel\s+fusion|triton\s+kernel|cuda\s+kernel|bitwise[\s-]+(?:identical|consistent)|"
    r"training-?inference\s+mismatch|asynchronous\s+rl|async\s+rl|rollout\s+(?:engine|system|allocation|throughput|worker)|"
    r"verl\b|openrlhf|skyrl|prime-?rl|nemo[\s-]+rl|slime\b|areal\b|miles\s+v|"
    r"activation\s+checkpoint\w*|memory[\s-]+efficient\s+training|low-?bandwidth\s+pipeline|"
    r"communication[\s-]+overlap|all-?to-?all|speculative\s+decoding|kv[\s-]+cache\s+(?:compress|quant|evict|opt)|"
    r"offload\w*\s+(?:training|optimizer)|gradient\s+checkpoint\w*|training\s+throughput|mfu\b)\b|"
    r"分布式训练|低精度训练|量化训练|算子融合|训练推理一致|异步强化学习|训练系统|显存优化|并行训练|通信重叠",
    re.I,
)

DATA_METHOD_RE = re.compile(
    r"\b(data\s+(?:curat\w*|filter\w*|mix\w*|select\w*|prun\w*|reweight\w*|quality|scaling|synthe\w*|recipe|pipeline|centr\w*)|"
    r"synthetic\s+(?:data|corpus|corpora|trajector\w*|reasoning\s+data|pretrain\w*|prompt\w*|problem\w*)|"
    r"deduplicat\w*|curriculum\s+learning|active\s+data\s+selection|web\s+corpus\s+filter\w*|"
    r"datatrove|nemo[\s-]+curator|rephras\w*\s+(?:web|pretraining|corpus)|token\s+selection|"
    r"training\s+data\s+(?:mix|filter|curat|select|attribut|influenc)|data\s+attribution|"
    r"corpus\s+(?:curat\w*|filter\w*|construction)|self-?play\s+data|verified\s+trajector\w*)\b|"
    r"数据工程|数据配比|数据筛选|数据清洗|数据去重|合成数据|课程学习|语料过滤|数据配方",
    re.I,
)

MIDTRAIN_METHOD_RE = re.compile(
    r"\b(mid-?train\w*|anneal\w*\s+(?:stage|phase|data|lr|learning|language|pretrain\w*|schedule)|"
    r"cooldown\s+(?:stage|phase|training|schedule)|continued\s+pre-?train\w*|continual\s+pre-?train\w*|"
    r"long[\s-]+context\s+(?:exten\w*|scal\w*|train\w*|adapt\w*|attention|llm|reason\w*|model)|"
    r"context[\s-]+(?:length|window)\s+(?:exten\w*|scal\w*|expand\w*)|yarn\b|"
    r"rope\s+(?:scal\w*|exten\w*|extrapol\w*)|rotary\s+position\s+(?:extrapol|scal)|"
    r"position\s+interpolation|parametric\s+memory|context\s+consolidation|continual\s+learning|"
    r"catastrophic\s+forgetting|domain\s+adaptation\s+(?:pretrain|llm)|wsd\s+schedule|warmup-?stable-?decay)\b|"
    r"中训|退火|继续预训练|持续预训练|长上下文扩展|位置外推|遗忘缓解|上下文窗口",
    re.I,
)

SFT_METHOD_RE = re.compile(
    r"\b(supervised\s+fine-?tun\w*|\bsft\b|instruction[\s-]+tun\w*|instruction[\s-]+follow\w*\s+tun\w*|"
    r"on-?policy\s+distill\w*|self-?distill\w*|knowledge\s+distill\w*|cot\s+distill\w*|"
    r"reasoning\s+distill\w*|chain-?of-?thought\s+distill\w*|distill\w*\s+(?:reason\w*|llm|language\s+model)|"
    r"\blora\b|qlora|dora\b|\bpeft\b|parameter-?efficient\s+fine-?tun\w*|adapter\s+tun\w*|"
    r"model\s+merg\w*|task\s+arithmetic|cold-?start\s+sft|rejection\s+sampling\s+fine|"
    r"fine-?tun\w*\s+(?:llm|language\s+model|reasoning|alignment))\b|"
    r"监督微调|指令微调|知识蒸馏|自蒸馏|策略蒸馏|思维链蒸馏|参数高效微调|模型合并|微调",
    re.I,
)

RL_METHOD_RE = re.compile(
    r"\b(grpo|dr\.?\s*grpo|rlvr|rlhf|dpo|kto|orpo|simpo|rloo|dapo|gspo|cispo|vapo|"
    r"reinforce\+\+|reinforce-?k|ttrl|test-?time\s+rl|rl-?zero|open-?r1|search-?r1|"
    r"verifiable\s+reward|verifiable\s+rl|offline\s+rlvr|reward\s+hacking|process\s+reward|"
    r"outcome\s+reward|reward\s+model\w*|rubric\s+reward|rl\s+rewards?|rl\s+training|"
    r"policy\s+optimization|preference\s+optimization|policy\s+gradient|advantage\s+estimation|"
    r"credit\s+assignment|reasoning\s+rl|agentic\s+rl|multi-?turn\s+rl|long-?horizon\s+rl|"
    r"post-?training|entropy\s+collapse|kl[\s-]+regulariz\w*|self-?verified\s+policy|"
    r"ppo\s+(?:for|in)\s+llm|reinforcement\s+learning\s+(?:for|with|from|of|in)\s+(?:llm|language|reason|verif|rubric|agent|multi-?turn|self)|"
    r"self-?evolving|recursive\s+self-?improvement|test-?time\s+training|test-?time\s+scaling|best-?of-?n)\b|"
    r"强化学习|后训练|奖励模型|奖励作弊|策略优化|偏好对齐|推理强化|可验证奖励|测试时训练",
    re.I,
)

PRETRAIN_METHOD_RE = re.compile(
    r"\b(pre-?train\w*|scaling\s+law|chinchilla|tokeniz\w*|\bbpe\b|bytepiece|"
    r"mixture[\s-]+of[\s-]+experts|\bmoe\b|expert\s+rout\w*|load\s+balanc\w*|"
    r"muon\b|adamw|shampoo|soap\s+optimizer|optimizer\s+(?:for|in)\s+(?:llm|pretrain|transformer)|"
    r"hyper-?connection\w*|\bmhc\b|linear\s+attention|sparse\s+attention|\bmla\b|grouped[\s-]+query|"
    r"multi-?head\s+latent|sliding\s+window\s+attention|mamba|state[\s-]+space\s+model|hybrid\s+architecture|"
    r"jepa|i-?jepa|v-?jepa|vl-?jepa|world\s+model\w*|latent\s+prediction|latent\s+dynamics|"
    r"diffusion\s+language|masked\s+diffusion|autoregressive.*diffusion|"
    r"transformer\s+architecture|qk-?norm|rmsnorm|training\s+stability|gradient\s+geometry|"
    r"sparse\s+autoencoder|mechanistic\s+interpret\w*|representation\s+learning|looped\s+transformer)\b|"
    r"预训练|缩放定律|分词器|优化器|注意力|稀疏架构|混合专家|世界模型|扩散语言模型|表征学习|训练稳定性",
    re.I,
)

# CamelCase-aware benchmark matcher (catches AgentWorldBench, ProcessBench, AutoOntologyBench, SimpleQA, HLE, etc.)
BENCHMARK_ONLY_RE = re.compile(
    r"(?:^|[-_/])(bench|benchmark|eval|evals|exam|mmlu|gpqa|hle|gaia|aime|humaneval|mbpp|"
    r"bigcodebench|swe-?bench|reward-?bench|wildguard|harmbench|truthful|ifeval|ifbench|"
    r"mrcr|longbench|processbench|zebralogic|wildbench|arena-?hard|frames-?benchmark|"
    r"simpleqa|theoremqa|ceval|cmmlu|bfcl|liveav-?bench|cooperation-?bench|recall-?eval|"
    r"multichallenge|browsecomp|last-?exam|jbb-?behaviors|terminal-?bench|specter-?bench)(?:$|[-_/0-9])|"
    r"(?:[a-z0-9](?:Bench|Benchmark|Eval|Evals|Exam|QA)(?:$|[-_/0-9v]))|"
    r"(?:(?:bench|benchmark|eval|evals|exam)$)",
    re.I,
)

STRONG_TRAINING_CORPUS_RE = re.compile(
    r"(trajector|traces?|corpus|corpora|pretrain|training|prompts|preference|rollout)",
    re.I,
)

EXPLICIT_EVAL_SUFFIX_RE = re.compile(
    r"(?:^|[-_/])(?:eval|evals|bench|benchmark|exam)$|"
    r"(?:[a-z0-9](?:Bench|Benchmark|Eval|Evals|Exam|QA)$)",
)

WEAK_TRAINING_RE = re.compile(
    r"(?:^|[-_/])(sft|instruct|finetune|synthetic|distill|mix)(?:$|[-_/0-9])",
    re.I,
)

TRAINING_TRAJECTORY_RE = STRONG_TRAINING_CORPUS_RE


def norm_id_key(repo_id):
    """Case/hyphen/underscore-insensitive normalized HF repo key for strict cross-table dedup."""
    s = str(repo_id or "").strip().lower()
    if "/" in s:
        org, short = s.split("/", 1)
        return re.sub(r"[^a-z0-9]+", "", org) + "/" + re.sub(r"[^a-z0-9]+", "", short)
    return re.sub(r"[^a-z0-9]+", "", s)


def is_benchmark_repo(short_name, tags=None):
    """Determine if an HF dataset repo is an evaluation benchmark (vs training dataset/trajectories).
    Precedence: (1) Strong trajectory/corpus markers -> dataset; (2) Explicit eval/bench suffix -> benchmark
    (so AgentBench-SFT-Eval, AgentBench-Synthetic-Eval, Math-Mix-Eval route to benchmarks);
    (3) Weak training keywords without eval suffix -> dataset; (4) BENCHMARK_ONLY_RE / CamelCase bench -> benchmark."""
    short = str(short_name or "")
    if not short:
        return False
    if STRONG_TRAINING_CORPUS_RE.search(short):
        return False
    if EXPLICIT_EVAL_SUFFIX_RE.search(short) or re.search(r"(?:^|[-_/])(?:eval|evals|bench|benchmark|exam)$", short, re.I):
        return True
    if WEAK_TRAINING_RE.search(short):
        return False
    if BENCHMARK_ONLY_RE.search(short):
        return True
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", short)
    if re.search(r"\b(bench|benchmark|eval|evals|exam)\b", spaced, re.I):
        return True
    return False


def classify_benchmark_cat(short_name, tags=None):
    """Deterministic 6-category classifier for auto-discovered trusted-org benchmarks."""
    blob = str(short_name or "") + " " + " ".join(str(t) for t in (tags or []))
    if re.search(r"\b(swe|code|coding|humaneval|mbpp|bigcode|livecode|programming|repo|debug|patch)\b", blob, re.I):
        return "coding"
    if re.search(r"\b(agent|tool|terminal|browser|browse|gaia|bfcl|function[- ]call|osworld|cooperation|multi[- ]turn|tau[- ]bench)\b", blob, re.I):
        return "agent"
    if re.search(r"\b(math|aime|olympiad|theorem|logic|zebra|bbh|process|reason|arc[- ]agi|gsm)\b", blob, re.I):
        return "math_reasoning"
    if re.search(r"\b(long[- ]?ctx|long[- ]?context|longbench|mrcr|ruler|recall|multilingual|global[- ]?mmlu|mmmlu|translat|liveav|cross[- ]?lingual)\b", blob, re.I):
        return "longctx_multi"
    if re.search(r"\b(safety|safe|guard|harm|jailbreak|red[- ]?team|truthful|ifeval|ifbench|reward[- ]?bench|align|hallucinat|toxic)\b", blob, re.I):
        return "safety_align"
    return "general"


def classify_method_stage(title, summary="", source_kind=""):
    """Classify a model-training method/algorithm into 6 concrete lifecycle stages.
    Enforces strict LLM/language/training-infra context and rejects non-LLM domains across BOTH title and summary."""
    t = str(title or "").strip()
    s = str(summary or "").strip()
    blob = f"{t} {s}"
    if not t or SPONSOR_OR_HYPE_RE.search(blob) or OFF_TOPIC_RE.search(blob) or METHOD_OFF_TOPIC_RE.search(blob):
        return None, ""
    if source_kind == "community":
        return None, ""
    # Strict LLM / foundation-LM / training-infra context required (no generic pretraining/distillation bypass)
    if not METHOD_LLM_CONTEXT_RE.search(blob):
        return None, ""

    checks = (
        ("system", SYSTEM_METHOD_RE),
        ("data", DATA_METHOD_RE),
        ("midtrain", MIDTRAIN_METHOD_RE),
        ("sft", SFT_METHOD_RE),
        ("rl", RL_METHOD_RE),
        ("pretrain", PRETRAIN_METHOD_RE),
    )
    title_hits = [st for st, rx in checks if rx.search(t)]
    blob_hits = [st for st, rx in checks if rx.search(blob)]

    if title_hits:
        primary = title_hits[0]
        # Preserve pure RL papers when title explicitly focuses on RLVR/GRPO/DAPO/reward hacking rather than SFT
        if primary == "sft" and "rl" in title_hits and re.search(r"\b(grpo|rlvr|dapo|gspo|rlhf|reward\s+hacking|policy\s+optimization)\b", t, re.I) and not re.search(r"distill", t, re.I):
            primary = "rl"
        secondary = next((h for h in title_hits if h != primary), "") or next((h for h in blob_hits if h != primary), "")
        return primary, secondary

    if blob_hits:
        primary = blob_hits[0]
        secondary = next((h for h in blob_hits if h != primary), "")
        return primary, secondary

    return None, ""

MODEL_RELEASE_RE = re.compile(
    r"\b(releases?|introduc\w+|announc\w+|open-?sourc\w+|launches?|open-?weights?)\b.*"
    r"\b(model|llm|vlm|deepseek|qwen|kimi|glm|gemma|llama|olmo|claude|gpt|gemini|mistral|nemotron|mimo|minimax|granite|molmo|smollm|apertus)\b|"
    r"\b(deepseek-?v\d|qwen\d|kimi-?k\d|glm-\d|gemma\s?\d|olmo\s?\d|llama\s?\d|claude\s?\d|gpt-\d|gemini\s?\d)\b|"
    r"开源.*模型|发布.*模型",
    re.I,
)

# ==================== CURATED OPEN-SOURCE MODELS REGISTRY ====================
CURATED_MODELS = [
    # Step-Level Open Source (步长级开源)
    {"id": "allenai/Olmo-3-1125-32B", "name": "OLMo 3 32B", "org": "AllenAI", "tier": "step", "params": "32B Dense", "stages": ["Pretrain(步长)", "Mid-train", "SFT", "RLVR"], "checkpointRepo": "allenai/Olmo-3-1125-32B", "reportUrl": "https://arxiv.org/abs/2512.13961", "reportLabel": "arXiv:2512.13961", "arenaAliases": ["Olmo 3.1 32B Instruct", "Olmo 3 32B Think"], "licenseFallback": "Apache 2.0"},
    {"id": "allenai/Olmo-3-1025-7B", "name": "OLMo 3 7B", "org": "AllenAI", "tier": "step", "params": "7B Dense", "stages": ["Pretrain(步长)", "Mid-train", "RLVR"], "checkpointRepo": "allenai/Olmo-3-1025-7B", "reportUrl": "https://arxiv.org/abs/2512.13961", "reportLabel": "arXiv:2512.13961", "arenaAliases": ["Olmo 3 7B Instruct"], "licenseFallback": "Apache 2.0"},
    {"id": "allenai/Olmo-3-32B-Think", "name": "OLMo 3 32B Think", "org": "AllenAI", "tier": "step", "params": "32B · RLVR", "stages": ["RLVR(步长)"], "checkpointRepo": "allenai/Olmo-3-32B-Think", "reportUrl": "https://arxiv.org/abs/2512.13961", "reportLabel": "arXiv:2512.13961", "arenaAliases": ["Olmo 3 32B Think"], "licenseFallback": "Apache 2.0"},
    {"id": "allenai/olmicro-2.7b-base", "name": "OLMicro 2.7B", "org": "AllenAI", "tier": "step", "params": "2.7B Dense", "stages": ["Pretrain(步长)"], "checkpointRepo": "allenai/olmicro-2.7b-base", "reportUrl": "https://huggingface.co/allenai/olmicro-2.7b-base", "reportLabel": "Model Card", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    {"id": "allenai/OLMo-2-0325-32B", "name": "OLMo 2 32B", "org": "AllenAI", "tier": "step", "params": "32B Dense", "stages": ["Pretrain(步长)", "Dolmino", "RLVR"], "checkpointRepo": "allenai/OLMo-2-0325-32B", "reportUrl": "https://arxiv.org/abs/2501.00656", "reportLabel": "arXiv:2501.00656", "arenaAliases": ["OLMo 2 32B Instruct (0325)", "OLMo 2 32B Instruct"], "licenseFallback": "Apache 2.0"},
    {"id": "allenai/OLMo-2-1124-7B", "name": "OLMo 2 7B / 13B", "org": "AllenAI", "tier": "step", "params": "7B / 13B", "stages": ["Pretrain(步长)", "Annealing"], "checkpointRepo": "allenai/OLMo-2-1124-7B", "reportUrl": "https://arxiv.org/abs/2501.00656", "reportLabel": "arXiv:2501.00656", "arenaAliases": ["OLMo 2 13B Instruct"], "licenseFallback": "Apache 2.0"},
    {"id": "swiss-ai/Apertus-70B-2509", "name": "Apertus 70B", "org": "Swiss AI", "tier": "step", "params": "70B · 15T", "stages": ["Pretrain(步长)", "Long-Ctx"], "checkpointRepo": "swiss-ai/Apertus-70B-2509", "reportUrl": "https://arxiv.org/abs/2509.14233", "reportLabel": "arXiv:2509.14233", "arenaAliases": ["Apertus 70B Instruct"], "licenseFallback": "Apache 2.0"},
    {"id": "swiss-ai/Apertus-8B-2509", "name": "Apertus 8B", "org": "Swiss AI", "tier": "step", "params": "8B · 15T", "stages": ["Pretrain(步长)", "Long-Ctx"], "checkpointRepo": "swiss-ai/Apertus-8B-2509", "reportUrl": "https://arxiv.org/abs/2509.14233", "reportLabel": "arXiv:2509.14233", "arenaAliases": ["Apertus 8B Instruct"], "licenseFallback": "Apache 2.0"},
    {"id": "HuggingFaceTB/SmolLM3-3B", "name": "SmolLM3 3B", "org": "Hugging Face", "tier": "step", "params": "3B · 11.2T", "stages": ["Pretrain(步长)", "Mid-train", "APO"], "checkpointRepo": "HuggingFaceTB/SmolLM3-3B-checkpoints", "reportUrl": "https://huggingface.co/blog/smollm3", "reportLabel": "HF Tech Blog", "arenaAliases": ["SmolLM3 3B"], "licenseFallback": "Apache 2.0"},
    {"id": "marin-community/marin-32b-base", "name": "Marin 32B", "org": "Stanford Marin", "tier": "step", "params": "32B Dense", "stages": ["Pretrain(分相)", "Cooldown"], "checkpointRepo": "marin-community/marin-32b-base", "reportUrl": "https://marin.community/", "reportLabel": "Marin Lab", "arenaAliases": ["Marin 32B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-V2-Instruct", "name": "IFM / LLM360 K2-V2", "org": "IFM (LLM360)", "tier": "step", "params": "70B Dense", "stages": ["Pretrain(步长)", "Post-train"], "checkpointRepo": "IFM/K2-V2", "reportUrl": "https://arxiv.org/abs/2512.06201", "reportLabel": "arXiv:2512.06201", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/Amber", "name": "IFM / LLM360 Amber 7B", "org": "IFM (LLM360)", "tier": "step", "params": "7B · 1.3T", "stages": ["Pretrain(360步)"], "checkpointRepo": "IFM/Amber", "reportUrl": "https://arxiv.org/abs/2312.06550", "reportLabel": "arXiv:2312.06550", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    {"id": "common-pile/comma-v0.1-2t", "name": "Comma v0.1", "org": "Common Pile", "tier": "step", "params": "7B · 2T", "stages": ["Pretrain(合规语料)"], "checkpointRepo": "common-pile/comma-v0.1-2t", "reportUrl": "https://arxiv.org/abs/2506.05209", "reportLabel": "arXiv:2506.05209", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    {"id": "yulan-team/YuLan-Mini", "name": "YuLan-Mini 2.4B", "org": "RUC", "tier": "step", "params": "2.4B · 1.08T", "stages": ["Pretrain(步长)", "Annealing"], "checkpointRepo": "yulan-team/YuLan-Mini", "reportUrl": "https://arxiv.org/abs/2412.17743", "reportLabel": "arXiv:2412.17743", "arenaAliases": [], "licenseFallback": "MIT"},
    {"id": "EleutherAI/pythia-12b", "name": "Pythia 12B Suite", "org": "EleutherAI", "tier": "step", "params": "70M–12B", "stages": ["Pretrain(154步)"], "checkpointRepo": "EleutherAI/pythia-12b", "reportUrl": "https://arxiv.org/abs/2304.01373", "reportLabel": "arXiv:2304.01373", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    # Stage-Level Open Source (阶段级开源)
    {"id": "XiaomiMiMo/MiMo-V2.6-Pro-RL", "name": "MiMo-V2.6-Pro-RL", "org": "Xiaomi MiMo", "tier": "stage", "params": "MoE · RL", "stages": ["Base", "Pro-RL", "MOPD"], "reportUrl": "https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL", "reportLabel": "HF Card", "arenaAliases": ["MiMo-V2.6-Pro"], "licenseFallback": "MIT"},
    {"id": "XiaomiMiMo/MiMo-V2.6-Flash-RL", "name": "MiMo-V2.6-Flash-RL", "org": "Xiaomi MiMo", "tier": "stage", "params": "MoE · RL", "stages": ["Base", "Flash-RL"], "reportUrl": "https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL", "reportLabel": "HF Card", "arenaAliases": ["MiMo-V2.6-Flash"], "licenseFallback": "MIT"},
    {"id": "zai-org/GLM-5.3", "name": "GLM-5.3", "org": "Z.ai (智谱)", "tier": "stage", "params": "Frontier MoE", "stages": ["Pretrain", "Instruct", "RL"], "reportUrl": "https://arxiv.org/abs/2602.15763", "reportLabel": "arXiv:2602.15763", "arenaAliases": ["GLM-5.3 (Max)"], "licenseFallback": "MIT"},
    {"id": "zai-org/GLM-5.3-Flash", "name": "GLM-5.3-Flash", "org": "Z.ai (智谱)", "tier": "stage", "params": "MoE Flash", "stages": ["Pretrain", "Instruct", "RL"], "reportUrl": "https://arxiv.org/abs/2602.15763", "reportLabel": "arXiv:2602.15763", "arenaAliases": ["GLM-5.3-Flash"], "licenseFallback": "MIT"},
    {"id": "moonshotai/Kimi-K3", "name": "Kimi K3", "org": "Moonshot AI", "tier": "stage", "params": "Frontier MoE", "stages": ["Pretrain", "RL"], "reportUrl": "https://huggingface.co/moonshotai/Kimi-K3", "reportLabel": "HF Card", "arenaAliases": ["Kimi K3 (Max)"], "licenseFallback": "Kimi K3"},
    {"id": "moonshotai/Kimi-K3.1-Pro", "name": "Kimi K3.1 Pro", "org": "Moonshot AI", "tier": "stage", "params": "MoE · 1M Ctx", "stages": ["Pretrain", "Agent RL"], "reportUrl": "https://huggingface.co/moonshotai/Kimi-K3.1-Pro", "reportLabel": "HF Card", "arenaAliases": ["Kimi K3.1 Pro (Max)"], "licenseFallback": "Kimi K3.1"},
    {"id": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "name": "DeepSeek-V4.1-Flash", "org": "DeepSeek", "tier": "stage", "params": "MoE Flash", "stages": ["Base", "RL / Flash"], "reportUrl": "https://arxiv.org/abs/2606.19348", "reportLabel": "V4 Report", "arenaAliases": ["DeepSeek-V4.1-Flash"], "licenseFallback": "MIT"},
    {"id": "deepseek-ai/DeepSeek-V4-Pro-0813", "name": "DeepSeek-V4-Pro", "org": "DeepSeek", "tier": "stage", "params": "Frontier MoE", "stages": ["Base", "Mid-train", "RLVR"], "reportUrl": "https://arxiv.org/abs/2606.19348", "reportLabel": "arXiv:2606.19348", "arenaAliases": ["DeepSeek-V4-Pro"], "licenseFallback": "MIT"},
    {"id": "Qwen/Qwen4-35B-A3B", "name": "Qwen4-35B-A3B", "org": "Alibaba Qwen", "tier": "stage", "params": "35B / 3B Act", "stages": ["Base", "Thinking"], "reportUrl": "https://qwenlm.github.io/blog/", "reportLabel": "Qwen Blog", "arenaAliases": ["Qwen4-35B-A3B"], "licenseFallback": "Apache 2.0"},
    {"id": "Qwen/Qwen3.8-27B", "name": "Qwen3.8-27B", "org": "Alibaba Qwen", "tier": "stage", "params": "27B Dense", "stages": ["Base", "Thinking"], "reportUrl": "https://qwenlm.github.io/blog/", "reportLabel": "Qwen Blog", "arenaAliases": ["Qwen3.8-27B"], "licenseFallback": "Apache 2.0"},
    {"id": "Qwen/Qwen3.5-397B-A17B", "name": "Qwen3.5-397B-A17B", "org": "Alibaba Qwen", "tier": "stage", "params": "397B / 17B Act", "stages": ["Base", "Thinking"], "reportUrl": "https://qwenlm.github.io/blog/", "reportLabel": "Qwen Blog", "arenaAliases": ["Qwen3.5-397B-A17B"], "licenseFallback": "Apache 2.0"},
    {"id": "google/gemma-4-31b-it", "name": "Gemma 4 31B", "org": "Google", "tier": "stage", "params": "31B Dense", "stages": ["PT", "IT"], "reportUrl": "https://arxiv.org/abs/2607.02770", "reportLabel": "arXiv:2607.02770", "arenaAliases": ["Gemma 4 31B"], "licenseFallback": "Apache 2.0"},
    {"id": "google/gemma-4-26b-a4b-it", "name": "Gemma 4 26B-A4B", "org": "Google", "tier": "stage", "params": "26B / 4B Act", "stages": ["PT", "IT"], "reportUrl": "https://arxiv.org/abs/2607.02770", "reportLabel": "arXiv:2607.02770", "arenaAliases": ["Gemma 4 26B A4B"], "licenseFallback": "Apache 2.0"},
    {"id": "tencent/Hy3", "name": "Hunyuan 3 (Hy3)", "org": "Tencent", "tier": "stage", "params": "MoE", "stages": ["Pretrain", "Instruct", "RL"], "reportUrl": "https://huggingface.co/tencent/Hy3", "reportLabel": "HF Card", "arenaAliases": ["Hy3"], "licenseFallback": "Apache 2.0"},
    {"id": "thinkingmachines/Inkling-2-Mini", "name": "Inkling-2-Mini", "org": "Thinking Machines", "tier": "stage", "params": "26.4B", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/thinkingmachines/Inkling-2-Mini", "reportLabel": "HF Card", "arenaAliases": ["Inkling"], "licenseFallback": "Apache 2.0"},
    {"id": "thinkingmachines/Inkling-2-Small", "name": "Inkling-2-Small", "org": "Thinking Machines", "tier": "stage", "params": "MoE", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/thinkingmachines/Inkling-2-Small", "reportLabel": "HF Card", "arenaAliases": [], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-375B-A23B", "name": "K2-Horizon 375B-A23B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "375B / 23B Act", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-375B-A23B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-375B-A23B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-MoVA-36B-A4B", "name": "K2-Horizon MoVA 36B-A4B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "36B / 4B Act", "stages": ["MoVA", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-MoVA-36B-A4B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-32B", "name": "K2-Horizon 32B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "32B Dense", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-32B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-32B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-7B", "name": "K2-Horizon 7B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "7B Dense", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-7B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-7B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-3.7B", "name": "K2-Horizon 3.7B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "3.7B Dense", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-3.7B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-3.7B"], "licenseFallback": "Apache 2.0"},
    {"id": "IFM/K2-Horizon-0.9B", "name": "K2-Horizon 0.9B", "org": "IFM (MBZUAI)", "tier": "stage", "params": "0.9B Dense", "stages": ["Base", "Post-train"], "reportUrl": "https://huggingface.co/IFM/K2-Horizon-0.9B", "reportLabel": "HF Card", "arenaAliases": ["K2-Horizon-0.9B"], "licenseFallback": "Apache 2.0"},
    {"id": "Nanbeige/Nanbeige4.3-33B", "name": "Nanbeige 4.3 33B (南北阁)", "org": "Nanbeige", "tier": "stage", "params": "33B Dense", "stages": ["Base", "SFT", "RL"], "reportUrl": "https://huggingface.co/Nanbeige/Nanbeige4.3-33B", "reportLabel": "HF Card", "arenaAliases": ["Nanbeige4.3-33B"], "licenseFallback": "Apache 2.0"},
    {"id": "Nanbeige/Nanbeige4.3-3B", "name": "Nanbeige 4.3 3B (南北阁)", "org": "Nanbeige", "tier": "stage", "params": "3B Dense", "stages": ["Base", "SFT", "RL"], "reportUrl": "https://huggingface.co/Nanbeige/Nanbeige4.3-3B", "reportLabel": "HF Card", "arenaAliases": ["Nanbeige4.3-3B"], "licenseFallback": "Apache 2.0"},
    {"id": "openbmb/MiniCPM5-15B-A2.5B", "name": "MiniCPM5 15B-A2.5B", "org": "OpenBMB", "tier": "stage", "params": "15B / 2.5B Act", "stages": ["Base", "Instruct"], "reportUrl": "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B", "reportLabel": "HF Card", "arenaAliases": ["MiniCPM5-15B-A2.5B"], "licenseFallback": "Apache 2.0"},
    {"id": "meituan-longcat/LongCat-2.5", "name": "LongCat 2.5", "org": "Meituan LongCat", "tier": "stage", "params": "Frontier MoE", "stages": ["Pretrain", "RL"], "reportUrl": "https://huggingface.co/meituan-longcat/LongCat-2.5", "reportLabel": "HF Card", "arenaAliases": ["LongCat-2.5"], "licenseFallback": "MIT"},
    {"id": "PrimeIntellect/INTELLECT-3", "name": "INTELLECT-3", "org": "Prime Intellect", "tier": "stage", "params": "106B MoE", "stages": ["Pretrain", "Open RL"], "reportUrl": "https://huggingface.co/PrimeIntellect/INTELLECT-3", "reportLabel": "HF Card", "arenaAliases": ["INTELLECT-3"], "licenseFallback": "MIT"},
    {"id": "PrimeIntellect/INTELLECT-4", "name": "INTELLECT-4", "org": "Prime Intellect", "tier": "stage", "params": "MoE · Open RL", "stages": ["Open RL", "Post-train"], "reportUrl": "https://huggingface.co/PrimeIntellect/INTELLECT-4", "reportLabel": "HF Card", "arenaAliases": ["INTELLECT-4"], "licenseFallback": "MIT"},
    {"id": "openai/gpt-oss-120b", "name": "gpt-oss-120b", "org": "OpenAI", "tier": "stage", "params": "120B MoE", "stages": ["Base", "Open Weights"], "reportUrl": "https://huggingface.co/openai/gpt-oss-120b", "reportLabel": "HF Card", "arenaAliases": ["gpt-oss-120b"], "licenseFallback": "Apache 2.0"},
    {"id": "openai/gpt-oss-20b", "name": "gpt-oss-20b", "org": "OpenAI", "tier": "stage", "params": "20B MoE", "stages": ["Base", "Open Weights"], "reportUrl": "https://huggingface.co/openai/gpt-oss-20b", "reportLabel": "HF Card", "arenaAliases": ["gpt-oss-20b"], "licenseFallback": "Apache 2.0"},
    {"id": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "name": "Nemotron 3.5 / Ultra", "org": "NVIDIA", "tier": "stage", "params": "8B–550B MoE", "stages": ["Base", "SFT", "RL"], "reportUrl": "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", "reportLabel": "NVIDIA Card", "arenaAliases": ["NVIDIA-Nemotron-3-Ultra-550B-A55B (NVFP4)"], "licenseFallback": "OpenMDW-1.1"},
    {"id": "internlm/Sage-Evolve-35B", "name": "Sage-Evolve 35B", "org": "InternLM", "tier": "stage", "params": "35B", "stages": ["Base", "Self-Evolve RL"], "reportUrl": "https://arxiv.org/abs/2612.24800", "reportLabel": "arXiv:2612.24800", "arenaAliases": [], "licenseFallback": "MIT"},
    {"id": "inclusionAI/LingSante-3.1-flash", "name": "LingSante 3.1 Flash", "org": "InclusionAI", "tier": "stage", "params": "MoE Flash", "stages": ["Pretrain", "RL"], "reportUrl": "https://arxiv.org/abs/2612.16318", "reportLabel": "arXiv:2612.16318", "arenaAliases": [], "licenseFallback": "MIT"},
    {"id": "MiniMaxAI/MiniMax-M2.7", "name": "MiniMax-M2.7", "org": "MiniMax", "tier": "stage", "params": "Frontier MoE", "stages": ["Pretrain", "Agent RL"], "reportUrl": "https://huggingface.co/MiniMaxAI/MiniMax-M2.7", "reportLabel": "HF Card", "arenaAliases": ["MiniMax-M2.7"], "licenseFallback": "MiniMax"},
    {"id": "stepfun-ai/Step-3.5-Flash-Base", "name": "Step-3.5-Flash", "org": "StepFun", "tier": "stage", "params": "MoE", "stages": ["Base", "Mid-train", "RL"], "reportUrl": "https://arxiv.org/abs/2602.10604", "reportLabel": "arXiv:2602.10604", "arenaAliases": ["Step-3.5-Flash"], "licenseFallback": "Apache 2.0"},
    {"id": "deepseek-ai/DeepSeek-R1", "name": "DeepSeek-R1", "org": "DeepSeek", "tier": "stage", "params": "671B / 37B Act", "stages": ["Base", "Zero-RL", "R1"], "reportUrl": "https://arxiv.org/abs/2501.12948", "reportLabel": "arXiv:2501.12948", "arenaAliases": ["DeepSeek-R1 (0528)", "DeepSeek-R1"], "licenseFallback": "MIT"},
]

# ==================== CURATED OPEN-SOURCE DATASETS REGISTRY ====================
# Covers Pretraining, Mid-training, SFT, and RL/Agent datasets; dynamically enriched via HF Datasets API.
CURATED_DATASETS = [
    {"id": "commoncrawl/atlantic-cc-v1.0", "name": "Atlantic-CC v1.0", "org": "Common Crawl", "use": "预训练", "scale": "Web Corpus", "note": "Common Crawl 新一代高质量清洗网页预训练语料", "licenseFallback": "CC-BY-4.0"},
    {"id": "harness-hub/UltraTerminal", "name": "UltraTerminal", "org": "Harness Hub", "use": "RL / Agent", "scale": "Terminal Traces", "note": "终端交互与软件工程 Agent 训练/强化轨迹数据集", "licenseFallback": "Apache 2.0"},
    {"id": "agentica-org/DeepScaleR-Preview-Dataset", "name": "DeepScaleR Math RL", "org": "Agentica", "use": "RL / 推理", "scale": "40K RL Prompts", "note": "去重校验的高难度竞赛数学可验证强化学习训练集", "licenseFallback": "MIT"},
    {"id": "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x", "name": "Fable-5.1 Reasoning Filtered", "org": "MoreThought", "use": "SFT / 推理", "scale": "10K+ CoT", "note": "过滤清洗的长思维链推理蒸馏轨迹集", "licenseFallback": "Apache 2.0"},
    {"id": "open-thoughts/OpenThoughts-Agent-RL-5K", "name": "OpenThoughts-Agent-RL", "org": "OpenThoughts", "use": "RL / Agent", "scale": "5K RL Tasks", "note": "面向 Agent 强化学习的可验证任务与冷启动 SFT 配对集", "licenseFallback": "Apache 2.0"},
    {"id": "PrimeIntellect/Terminal-Lego-15k", "name": "Terminal-Lego 15K", "org": "Prime Intellect", "use": "RL / Agent", "scale": "15K Tasks", "note": "可组合终端与 SWE 强化学习训练环境数据", "licenseFallback": "Apache 2.0"},
    {"id": "HuggingFaceFW/finepdfs", "name": "FinePDFs", "org": "HuggingFaceFW", "use": "预训练", "scale": "3T Tokens", "note": "大规模 PDF 文档提取与过滤预训练语料", "licenseFallback": "ODC-BY"},
    {"id": "HuggingFaceFW/finephrase", "name": "FinePhrase", "org": "HuggingFaceFW", "use": "中训 / 预训练", "scale": "Curated Text", "note": "高密度知识改写与教育风格高质量文本语料", "licenseFallback": "ODC-BY"},
    {"id": "HuggingFaceFW/fineweb-2", "name": "FineWeb-2", "org": "HuggingFaceFW", "use": "预训练", "scale": "Multi-lingual", "note": "覆盖 1000+ 语言的大规模去重多语种网页预训练语料", "licenseFallback": "ODC-BY"},
    {"id": "common-pile/comma_v0.1_training_dataset", "name": "Common Pile v0.1", "org": "Common Pile", "use": "预训练", "scale": "8TB / 2T+ Tok", "note": "100% 开放合规许可的预训练全量语料集", "licenseFallback": "Open Licenses"},
    {"id": "HuggingFaceFW/fineweb-edu", "name": "FineWeb-Edu", "org": "HuggingFaceFW", "use": "预训练", "scale": "1.3T–5.4T Tok", "note": "分类器筛选的高质量教育风格网页预训练语料", "licenseFallback": "ODC-BY"},
    {"id": "nvidia/Nemotron-Post-Training-Dataset-v1", "name": "Nemotron Post-Training v1", "org": "NVIDIA", "use": "SFT / RL", "scale": "Multi-Domain", "note": "覆盖数学、代码、推理与工具调用的后训练开放数据集", "licenseFallback": "CC-BY-4.0"},
    {"id": "allenai/dolma3_mix-6T-1025", "name": "Dolma 3 Mix (OLMo 3)", "org": "AllenAI", "use": "预训练", "scale": "6T Tokens", "note": "OLMo 3 全开放预训练与中训退火数据配方", "licenseFallback": "ODC-BY"},
    {"id": "allenai/Dolci-RL-Zero-Math-7B", "name": "Dolci RL / Post-Train", "org": "AllenAI", "use": "RL / 推理", "scale": "RLVR Prompts", "note": "OLMo 3 / TÜLU 系列可验证强化学习训练提示集", "licenseFallback": "ODC-BY"},
    {"id": "open-r1/OpenR1-Math-220k", "name": "OpenR1-Math-220k", "org": "Hugging Face", "use": "RL / 推理", "scale": "220K Math", "note": "带可验证推理过程的开源数学强化与蒸馏语料", "licenseFallback": "Apache 2.0"},
    {"id": "BytedTsinghua-SIA/DAPO-Math-17k", "name": "DAPO-Math-17k", "org": "ByteDance / THU", "use": "RL / 推理", "scale": "17K Prompts", "note": "DAPO 大规模开源 RLVR 算法标准数学训练集", "licenseFallback": "Apache 2.0"},
    {"id": "openbmb/Ultra-FineWeb-L1", "name": "Ultra-FineWeb-L1", "org": "OpenBMB", "use": "预训练", "scale": "Filtered Web", "note": "面壁/OpenBMB 高质量模型验证筛选的预训练网页语料", "licenseFallback": "Apache 2.0"},
]

# ==================== CURATED OPEN-SOURCE BENCHMARKS REGISTRY ====================
# Every HF dataset ID below is live-verified against huggingface.co/api/datasets/{id}.
# Covers 6 concrete evaluation categories with honest 3-state access/license provenance.
CURATED_BENCHMARKS = [
    # 1. 通用与知识 (general)
    {"id": "google/physical-engineerings-last-exam", "name": "Physical Engineering's Last Exam", "org": "Google", "cat": "general", "scale": "Frontier Exam", "note": "物理与工程高难前沿学科评测集（防污染验证）"},
    {"id": "TIGER-Lab/MMLU-Pro", "name": "MMLU-Pro", "org": "TIGER-Lab", "cat": "general", "scale": "12K · 10-Opt", "note": "10 选项增强版多学科推理与知识综合基准"},
    {"id": "Idavidrein/gpqa", "name": "GPQA Diamond", "org": "NYU / Cohere", "cat": "general", "scale": "448 PhD Qs", "note": "博士级物理/生物/化学防谷歌检索难题集"},
    {"id": "m-a-p/SuperGPQA", "name": "SuperGPQA", "org": "M-A-P", "cat": "general", "scale": "26.5K · 285学科", "note": "覆盖 285 个研究生学科的大规模高难知识评测"},
    {"id": "cais/hle", "name": "Humanity's Last Exam (HLE)", "org": "CAIS / Scale", "cat": "general", "scale": "2.5K Frontier", "note": "跨学科前沿专家级闭卷综合难题基准"},
    {"id": "cais/hle-diamond", "name": "HLE Diamond", "org": "CAIS / Scale", "cat": "general", "scale": "Diamond Subset", "note": "HLE 精选高难核心防污染子集"},
    {"id": "google/frames-benchmark", "name": "FRAMES", "org": "Google", "cat": "general", "scale": "824 Multi-Hop", "note": "事实性、多步检索与跨文档推理综合评测集"},
    {"id": "basicv8vc/SimpleQA", "name": "SimpleQA", "org": "OpenAI (Mirror)", "cat": "general", "scale": "4.3K Factuality", "note": "短问事实准确度与幻觉校准评测集"},
    {"id": "lmarena-ai/arena-hard-auto", "name": "Arena-Hard-Auto", "org": "LMArena", "cat": "general", "scale": "500 Hard Prompts", "note": "高区分度真实用户难题自动化裁判基准"},
    {"id": "allenai/WildBench", "name": "WildBench", "org": "AllenAI", "cat": "general", "scale": "1,024 Tasks", "note": "源自真实对话分布的开放指令高难评测集"},
    {"id": "ceval/ceval-exam", "name": "C-Eval", "org": "SJTU / THU", "cat": "general", "scale": "13.9K · 52科", "note": "中文多层次多学科基础与专业知识评测套件"},
    {"id": "haonan-li/cmmlu", "name": "CMMLU", "org": "MBZUAI", "cat": "general", "scale": "11.5K · 67科", "note": "涵盖中国语境与专业知识的中文综合理解基准"},
    # 2. 数学与推理 (math_reasoning)
    {"id": "MathArena/aime_2026", "name": "AIME 2026", "org": "MathArena", "cat": "math_reasoning", "scale": "30 Competition", "note": "2026 年美国数学邀请赛防污染实时推理评测"},
    {"id": "MathArena/aime_2025", "name": "AIME 2025", "org": "MathArena", "cat": "math_reasoning", "scale": "30 Competition", "note": "2025 年 AIME 竞赛数学推理标准评测集"},
    {"id": "Maxwell-Jia/AIME_2024", "name": "AIME 2024", "org": "AIME / Community", "cat": "math_reasoning", "scale": "30 Competition", "note": "2024 年 AIME 推理模型标配竞赛数学集"},
    {"id": "HuggingFaceH4/MATH-500", "name": "MATH-500", "org": "Hugging Face H4", "cat": "math_reasoning", "scale": "500 Problems", "note": "OpenAI 精选 500 题竞赛数学代表性评测子集"},
    {"id": "KbsdJames/Omni-MATH", "name": "Omni-MATH", "org": "Omni-MATH", "cat": "math_reasoning", "scale": "4,428 Olympiad", "note": "奥赛级多领域分层难度数学推理基准"},
    {"id": "Qwen/ProcessBench", "name": "ProcessBench", "org": "Alibaba Qwen", "cat": "math_reasoning", "scale": "3,400 Traces", "note": "数学推理过程错误定位与 PRM/Critic 评测集"},
    {"id": "allenai/ZebraLogicBench", "name": "ZebraLogic", "org": "AllenAI", "cat": "math_reasoning", "scale": "1,000 Puzzles", "note": "可扩展难度的约束满足与纯逻辑推理基准"},
    {"id": "lukaemon/bbh", "name": "BIG-Bench Hard (BBH)", "org": "Google / Community", "cat": "math_reasoning", "scale": "23 Hard Tasks", "note": "经典 23 项多步思维链逻辑与符号推理集"},
    {"id": "TIGER-Lab/TheoremQA", "name": "TheoremQA", "org": "TIGER-Lab", "cat": "math_reasoning", "scale": "800 Theorems", "note": "覆盖数学/物理/CS 350+ 大学定理应用评测"},
    # 3. 代码与软件工程 (coding)
    {"id": "ScaleAI/SWE-bench_Pro", "name": "SWE-bench Pro", "org": "Scale AI", "cat": "coding", "scale": "Pro SWE Repos", "note": "面向长周期复杂工程任务的新一代 SWE 基准"},
    {"id": "princeton-nlp/SWE-bench_Verified", "name": "SWE-bench Verified", "org": "Princeton / OpenAI", "cat": "coding", "scale": "500 Human-Verif", "note": "人工校验可解的真实 GitHub Issue 修复金标准"},
    {"id": "SWE-bench/SWE-bench_Multilingual", "name": "SWE-bench Multilingual", "org": "SWE-bench", "cat": "coding", "scale": "300 · 9 Langs", "note": "覆盖 9 种主流编程语言的跨语言软件工程基准"},
    {"id": "SWE-bench/SWE-bench_Lite", "name": "SWE-bench Lite", "org": "SWE-bench", "cat": "coding", "scale": "300 Issues", "note": "轻量化自包含 Python 仓库修复评测子集"},
    {"id": "livecodebench/code_generation_lite", "name": "LiveCodeBench", "org": "LiveCodeBench", "cat": "coding", "scale": "Rolling Contests", "note": "按时间滚动采集算法竞赛题的防污染代码基准"},
    {"id": "bigcode/bigcodebench", "name": "BigCodeBench", "org": "BigCode", "cat": "coding", "scale": "1,140 Tasks", "note": "面向真实多库调用与复杂指令的函数级代码评测"},
    {"id": "evalplus/humanevalplus", "name": "HumanEval+ (EvalPlus)", "org": "EvalPlus", "cat": "coding", "scale": "164 · 80x Tests", "note": "80 倍增强边界单测的 Python 代码生成基准"},
    {"id": "evalplus/mbppplus", "name": "MBPP+ (EvalPlus)", "org": "EvalPlus", "cat": "coding", "scale": "378 · 35x Tests", "note": "35 倍增强单测的基础 Python 编程评测集"},
    # 4. Agent 与工具 (agent)
    {"id": "ScaleAI/cooperation-bench", "name": "Cooperation-Bench", "org": "Scale AI", "cat": "agent", "scale": "Multi-Agent", "note": "多智能体协作、协商与分工决策基准"},
    {"id": "zai-org/terminal-bench-2-verified", "name": "Terminal-Bench 2 Verified", "org": "Z.ai / T-Bench", "cat": "agent", "scale": "Terminal Tasks", "note": "人工核验终端交互与命令行工程智能体评测集"},
    {"id": "gaia-benchmark/GAIA", "name": "GAIA", "org": "Meta / HF", "cat": "agent", "scale": "466 Real Tasks", "note": "真实联网检索、工具使用与多模态助手基准"},
    {"id": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "name": "BFCL (Function Calling)", "org": "UC Berkeley", "cat": "agent", "scale": "Multi-Turn API", "note": "单轮/多轮/并行工具与函数调用标准评测榜"},
    {"id": "openai/BrowseCompLongContext", "name": "BrowseComp Long-Context", "org": "OpenAI", "cat": "agent", "scale": "Deep Browse", "note": "面向长文档深度浏览与难寻信息检索的 Agent 评测"},
    {"id": "ScaleAI/MultiChallenge", "name": "MultiChallenge", "org": "Scale AI", "cat": "agent", "scale": "Multi-Turn Eval", "note": "多轮记忆保持、指令更新与推理一致性基准"},
    # 5. 长上下文与多语言 (longctx_multi)
    {"id": "google/liveav-bench", "name": "LiveAV-Bench", "org": "Google", "cat": "longctx_multi", "scale": "Live Audio-Visual", "note": "防污染实时音视频与跨模态理解评测集"},
    {"id": "huggingface/recall-eval", "name": "Recall-Eval", "org": "Hugging Face", "cat": "longctx_multi", "scale": "Long Recall", "note": "长上下文精确信息回忆与检索保真度评测集"},
    {"id": "bosonai/Higgs-Multilingual-Eval", "name": "Higgs-Multilingual-Eval", "org": "Boson AI", "cat": "longctx_multi", "scale": "Multilingual", "note": "多语言生成质量与跨语种理解开源评测套件"},
    {"id": "openai/mrcr", "name": "OpenAI MRCR", "org": "OpenAI", "cat": "longctx_multi", "scale": "Up to 1M Ctx", "note": "最高百万 token 级别多针精确检索与区分评测"},
    {"id": "THUDM/LongBench-v2", "name": "LongBench v2", "org": "THUDM", "cat": "longctx_multi", "scale": "503 · 8K–2M", "note": "覆盖 8K 至 2M 上下文的深度多任务长文理解基准"},
    {"id": "CohereLabs/Global-MMLU", "name": "Global-MMLU", "org": "Cohere Labs", "cat": "longctx_multi", "scale": "42 Languages", "note": "覆盖 42 种语言且区分文化敏感度的多语种 MMLU"},
    {"id": "openai/MMMLU", "name": "OpenAI MMMLU", "org": "OpenAI", "cat": "longctx_multi", "scale": "14 Languages", "note": "人工专业翻译的 14 语种 MMLU 跨语言知识评测"},
    # 6. 安全与对齐 (safety_align)
    {"id": "reflection/iris-safety-evals", "name": "Iris Safety Evals", "org": "Reflection", "cat": "safety_align", "scale": "Safety Suite", "note": "面向前沿模型边界风险与安全对齐的开源评测集"},
    {"id": "allenai/reward-bench-2", "name": "RewardBench 2", "org": "AllenAI", "cat": "safety_align", "scale": "RM / Verifier", "note": "新一代奖励模型与偏好打分防饱和评测集"},
    {"id": "allenai/reward-bench", "name": "RewardBench", "org": "AllenAI", "cat": "safety_align", "scale": "2,985 Pairs", "note": "RLHF / DPO 奖励模型经典对话、推理与安全评测"},
    {"id": "google/IFEval", "name": "IFEval", "org": "Google", "cat": "safety_align", "scale": "541 Verifiable", "note": "可程序自动校验格式与约束的指令遵循基准"},
    {"id": "allenai/wildguardmix", "name": "WildGuard", "org": "AllenAI", "cat": "safety_align", "scale": "Safety Guard", "note": "涵盖越狱、有害请求与过度拒绝的安全护栏评测"},
    {"id": "walledai/HarmBench", "name": "HarmBench", "org": "CAIS / WalledAI", "cat": "safety_align", "scale": "Red-Teaming", "note": "标准化自动化红队攻击与越狱鲁棒性评测套件"},
    {"id": "JailbreakBench/JBB-Behaviors", "name": "JailbreakBench", "org": "JailbreakBench", "cat": "safety_align", "scale": "200 Behaviors", "note": "开源可复现的越狱攻防行为标准评测集"},
    {"id": "truthfulqa/truthful_qa", "name": "TruthfulQA", "org": "Oxford / Lin et al.", "cat": "safety_align", "scale": "817 Questions", "note": "检测语言模型模仿人类常见误区与幻觉的基准"},
]

# ==================== WHITELISTED DIRECT RSS/ATOM FEEDS ====================
# Leaders, Professors, Labs, Engineering — zero generic SEO hype farms!
# Note: karpathy.bearblog.dev, dwarkesh.com and qwen.ai are covered via fetch_frontier_lab_radar (direct feeds had SSL/stale failures).
DIRECT_FEEDS = [
    # Leaders & Professors (观点)
    {"id": "interconnects", "name": "Interconnects (N. Lambert)", "kind": "opinion", "url": "https://www.interconnects.ai/feed"},
    {"id": "ahead", "name": "Ahead of AI (S. Raschka)", "kind": "opinion", "url": "https://magazine.sebastianraschka.com/feed"},
    {"id": "spaces", "name": "科学空间 (苏剑林)", "kind": "opinion", "url": "https://spaces.ac.cn/feed"},
    {"id": "eleuther", "name": "EleutherAI", "kind": "opinion", "url": "https://blog.eleuther.ai/index.xml"},
    {"id": "cameron", "name": "Cameron Wolfe", "kind": "opinion", "url": "https://cameronrwolfe.substack.com/feed"},
    {"id": "latent", "name": "Latent Space", "kind": "opinion", "url": "https://www.latent.space/feed"},
    {"id": "simonw", "name": "Simon Willison", "kind": "opinion", "url": "https://simonwillison.net/atom/everything/"},
    {"id": "importai", "name": "Import AI (J. Clark)", "kind": "opinion", "url": "https://importai.substack.com/feed"},
    {"id": "eugene_yan", "name": "Eugene Yan", "kind": "opinion", "url": "https://eugeneyan.com/rss/"},
    {"id": "hamel_blog", "name": "Hamel Husain", "kind": "opinion", "url": "https://hamel.dev/index.xml"},
    {"id": "epoch_ai", "name": "Epoch AI", "kind": "opinion", "url": "https://epoch.ai/atom.xml"},
    {"id": "mittr_ai", "name": "MIT Tech Review", "kind": "community", "url": "https://www.technologyreview.com/topic/artificial-intelligence/feed"},
    {"id": "qbitai", "name": "量子位", "kind": "community", "url": "https://www.qbitai.com/feed"},
    {"id": "lobsters_ai", "name": "Lobsters AI", "kind": "community", "url": "https://lobste.rs/t/ai.rss"},
    # Official Frontier Labs & Research Groups (模型 / 预训练 / RL / 系统)
    {"id": "hfblog", "name": "Hugging Face Blog", "kind": "lab", "url": "https://huggingface.co/blog/feed.xml"},
    {"id": "deepmind", "name": "Google DeepMind", "kind": "lab", "url": "https://deepmind.google/blog/rss.xml"},
    {"id": "google_res", "name": "Google Research", "kind": "lab", "url": "https://research.google/blog/rss/"},
    {"id": "openai", "name": "OpenAI", "kind": "lab", "url": "https://openai.com/news/rss.xml"},
    {"id": "pytorch", "name": "PyTorch", "kind": "lab", "url": "https://pytorch.org/blog/feed.xml"},
    {"id": "nvidia_dev", "name": "NVIDIA Technical Blog", "kind": "lab", "url": "https://developer.nvidia.com/blog/feed/"},
    {"id": "together_blog", "name": "Together AI", "kind": "lab", "url": "https://www.together.ai/blog/rss.xml"},
    {"id": "bair_blog", "name": "BAIR (UC Berkeley)", "kind": "lab", "url": "https://bair.berkeley.edu/blog/feed.xml"},
]

# Official open-source LLM training framework releases (GitHub public releases.atom — zero REST API 403 rate limit!)
FRAMEWORK_RELEASE_FEEDS = [
    {"repo": "volcengine/verl", "name": "verl", "stage": "rl", "desc": "字节开源大规模 LLM 强化学习（GRPO/PPO/RLVR）训练框架"},
    {"repo": "OpenRLHF/OpenRLHF", "name": "OpenRLHF", "stage": "rl", "desc": "基于 Ray/vLLM 的开源高性能 RLHF/RLVR 后训练框架"},
    {"repo": "huggingface/trl", "name": "TRL", "stage": "rl", "desc": "Hugging Face 官方 SFT/DPO/GRPO 后训练算法库"},
    {"repo": "NVIDIA/NeMo-RL", "name": "NeMo-RL", "stage": "rl", "desc": "NVIDIA 开源可扩展多节点 LLM 强化学习后训练框架"},
    {"repo": "NovaSky-AI/SkyRL", "name": "SkyRL", "stage": "rl", "desc": "UC Berkeley Sky 实验室开源多轮 Agentic RL 训练框架"},
    {"repo": "Dao-AILab/flash-attention", "name": "FlashAttention", "stage": "system", "desc": "IO 感知高效注意力算子库（含 FA3/FA4 FP8/FP4 内核）"},
    {"repo": "vllm-project/vllm", "name": "vLLM", "stage": "system", "desc": "高吞吐大模型推理与 RL Rollout 引擎"},
    {"repo": "sgl-project/sglang", "name": "SGLang", "stage": "system", "desc": "高性能结构化生成与大规模 RL Rollout 服务引擎"},
    {"repo": "huggingface/datatrove", "name": "DataTrove", "stage": "data", "desc": "Hugging Face 大规模预训练语料清洗、过滤与去重管线"},
    {"repo": "NVIDIA/NeMo-Curator", "name": "NeMo-Curator", "stage": "data", "desc": "NVIDIA GPU 加速大规模多模态与 LLM 语料策展框架"},
    {"repo": "hiyouga/LLaMA-Factory", "name": "LLaMA-Factory", "stage": "sft", "desc": "开源一站式大模型 SFT/LoRA/偏好微调框架"},
]

FRAMEWORK_SKIP_TAG_RE = re.compile(
    r"\b(ciflow|fake-pg|beep\s+boop|nightly|canary|snapshot|test-release|prerelease|pre-?release|preview)\b|"
    r"(?:^|[-._\s]|\d)(?:dev|alpha|beta|rc|pre)(?:[-._]?\d+)?(?=$|[-._+\s:/])|"
    r"(?:\d)(?:a|b|rc)\d+(?=$|[-._+\s:/])|"
    r"proto-",
    re.I,
)


def _extract_release_tag(link):
    path = unquote(urlparse(str(link or "")).path).rstrip("/")
    m = re.search(r"/releases/tag/([^/]+)$", path, re.I)
    if m:
        return m.group(1)
    m2 = re.search(r"/releases/tag/([^/]+)", path, re.I)
    return m2.group(1) if m2 else ""


def is_prerelease_framework(title, link=""):
    """Unified pre-release detector checking release title AND normalized/unquoted GitHub tag path."""
    tag = _extract_release_tag(link)
    return bool(FRAMEWORK_SKIP_TAG_RE.search(str(title or "")) or (tag and FRAMEWORK_SKIP_TAG_RE.search(tag)))

REDDIT_FEEDS = [
    {"id": "r_localllama", "name": "r/LocalLLaMA", "url": "https://api.rss2json.com/v1/api.json?rss_url=" + quote("https://www.reddit.com/r/LocalLLaMA/top/.rss?t=week", safe="")},
    {"id": "r_ml", "name": "r/MachineLearning", "url": "https://api.rss2json.com/v1/api.json?rss_url=" + quote("https://www.reddit.com/r/MachineLearning/top/.rss?t=week", safe="")},
]

TWEET_NOISE_RE = re.compile(
    r"^\s*(?:R to @|Re @|magnet:\?)|"
    r"\b(we['’]re\s+hiring|join\s+our\s+team|tenure-?track|apply\s+now|open\s+roles?|"
    r"congrats\s+to|happy\s+birthday|xkcd|merch|giveaway|apple\s+watch|send\s+this\s+to\s+your\s+admin|"
    r"podcast\s+episode\s+out\s+now)\b",
    re.I,
)


# ==================== PER-HOST SCHEDULER, DEADLINE & TELEMETRY ====================
_ORIG_URLOPEN = urllib.request.urlopen


def _canonical_host(url_or_host):
    """Normalize a URL or host[:port] to canonical lowercase host, stripping default ports (:80 for http, :443 for https)."""
    s = str(url_or_host or "").strip()
    if not s:
        return ""
    if "://" in s:
        p = urlparse(s)
        scheme = (p.scheme or "").lower()
        hn = (p.hostname or "").lower().rstrip(".")
        if not hn:
            return (p.netloc or "").lower().rstrip(".")
        try:
            port = p.port
        except ValueError:
            return (p.netloc or "").lower().rstrip(".")
        if port is None or (scheme == "https" and port == 443) or (scheme == "http" and port == 80):
            return hn
        return f"{hn}:{port}"
    low = s.lower()
    if low.endswith(":443"):
        return low[:-4].rstrip(".")
    if low.endswith(":80"):
        return low[:-3].rstrip(".")
    return low.rstrip(".")


class _SubcapCtx:
    """Thread-local active subcap stack so redirect hops also charge list/detail/arena/step subcaps atomically."""

    def __init__(self, sched, budget_dict, lock=None):
        self._sched = sched
        self._entry = (budget_dict, lock) if isinstance(budget_dict, dict) else None

    def __enter__(self):
        if self._entry is not None:
            stack = getattr(self._sched._tls, "subcaps", None)
            if stack is None:
                stack = []
                self._sched._tls.subcaps = stack
            stack.append(self._entry)
        return self._sched

    def __exit__(self, exc_type, exc, tb):
        if self._entry is not None:
            stack = getattr(self._sched._tls, "subcaps", None)
            if stack:
                stack.pop()
        return False


class _DeadlineRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforces an absolute monotonic phase_deadline, active subcaps, and HostScheduler cap/reserve across EVERY HTTP redirect hop without reading slow redirect bodies."""

    def __init__(self, phase_deadline, req_timeout, scheduler=None, optional=False, subcaps=()):
        self._phase_deadline = float(phase_deadline)
        self._req_timeout = float(req_timeout)
        self._scheduler = scheduler
        self._optional = bool(optional)
        self._subcaps = list(subcaps or ())
        self.last_redirect_url = ""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        charged_subcaps = []
        try:
            # 1. Charge every active thread-local subcap (model_list / ds_list / shared_detail / gguf / arena / linked / step) BEFORE dispatch!
            for b_dict, b_lock in self._subcaps:
                if b_lock is not None:
                    with b_lock:
                        if b_dict.get("used", 0) >= b_dict.get("limit", 999):
                            msg_s = f"Active subcap exhausted on redirect ({b_dict.get('used', 0)}/{b_dict.get('limit', 999)})"
                            raise RateLimitPausedError(msg_s) if self._optional else TimeoutError(msg_s)
                        b_dict["used"] = b_dict.get("used", 0) + 1
                else:
                    if b_dict.get("used", 0) >= b_dict.get("limit", 999):
                        msg_s = f"Active subcap exhausted on redirect ({b_dict.get('used', 0)}/{b_dict.get('limit', 999)})"
                        raise RateLimitPausedError(msg_s) if self._optional else TimeoutError(msg_s)
                    b_dict["used"] = b_dict.get("used", 0) + 1
                charged_subcaps.append((b_dict, b_lock))
            # 2. Charge centralized HostScheduler cap/reserve/cooldown using canonical host (strips :443/:80)!
            if self._scheduler is not None:
                redir_host = _canonical_host(new_req.full_url)
                self._scheduler.charge_redirect_hop(redir_host, optional=self._optional)
        except Exception:
            for b_dict, b_lock in charged_subcaps:
                if b_lock is not None:
                    with b_lock:
                        b_dict["used"] = max(0, b_dict.get("used", 0) - 1)
                else:
                    b_dict["used"] = max(0, b_dict.get("used", 0) - 1)
            raise
        self.last_redirect_url = new_req.full_url
        return new_req

    def http_error_302(self, req, fp, code, msg, headers):
        # Immediately close the redirect response so neither we nor stdlib super().http_error_302 ever blocks reading a slow/large redirect body!
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        rem = self._phase_deadline - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("Phase deadline exceeded before HTTP redirect")
        # Update req.timeout right before super().http_error_302 calls self.parent.open(new, timeout=req.timeout)
        req.timeout = min(self._req_timeout, rem)
        import io as _io
        res = super().http_error_302(req, _io.BytesIO(b""), code, msg, headers)
        if time.monotonic() > self._phase_deadline:
            if res is not None:
                try:
                    res.close()
                except Exception:
                    pass
            raise TimeoutError("Phase deadline exceeded during HTTP redirect")
        return res

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


class RateLimitPausedError(TimeoutError):
    """Raised when an optional request is skipped because the target host is in a 429 cooldown window."""


class _PhaseReserveCtx:
    def __init__(self, sched, reserve_s):
        self._sched = sched
        self._reserve_s = float(reserve_s)
        self._prev = 0.0

    def __enter__(self):
        with self._sched._lock:
            self._prev = self._sched._phase_reserve
            self._sched._phase_reserve = max(self._prev, self._reserve_s)
        return self._sched

    def __exit__(self, exc_type, exc, tb):
        with self._sched._lock:
            self._sched._phase_reserve = self._prev
        return False


class _HostRequestReserveCtx:
    """Reserve downstream request quota for a specific host inside HostScheduler."""

    def __init__(self, sched, host, reserve_count):
        self._sched = sched
        self._host = _canonical_host(host)
        self._reserve = max(0, int(reserve_count or 0))
        self._prev = 0

    def __enter__(self):
        with self._sched._lock:
            self._prev = self._sched._host_reserves.get(self._host, 0)
            self._sched._host_reserves[self._host] = max(self._prev, self._reserve)
        return self._sched

    def __exit__(self, exc_type, exc, tb):
        with self._sched._lock:
            self._sched._host_reserves[self._host] = self._prev
        return False


class HostScheduler:
    """Per-host concurrency + start-to-start spacing + run-scoped memoization + monotonic deadline, phase-reserve, host request cap/reserve & atomic 429 cooldown guard."""

    HOST_POLICIES = {
        "export.arxiv.org": (1, 3.0),
        "arxiv.org": (2, 0.5),
        "news.google.com": (1, 1.0),
        "api.openalex.org": (1, 1.2),
        "huggingface.co": (8, 0.06),
        "datasets-server.huggingface.co": (6, 0.06),
        "github.com": (4, 0.10),
    }
    HOST_RUN_CAPS = {
        "huggingface.co": MAX_HUB_REQUESTS_PER_RUN,
    }

    def __init__(self, deadline_s=FETCH_DEADLINE_S):
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._sems = {}
        self._spacing_locks = {}
        self._last_start = {}
        self._memo = {}
        self._phase_reserve = 0.0
        self._host_reserves = {}
        self._host_429_until = {}
        self.deadline = time.monotonic() + float(deadline_s)
        self.host_stats = {}

    def active_subcap(self, budget_dict, lock=None):
        return _SubcapCtx(self, budget_dict, lock=lock)

    def reset_deadline(self, deadline_s=FETCH_DEADLINE_S):
        with self._lock:
            self.deadline = time.monotonic() + float(deadline_s)
            self._phase_reserve = 0.0
            self._host_reserves.clear()
            self._host_429_until.clear()
            self._memo.clear()
            self.host_stats.clear()

    def phase_reserve(self, reserve_s):
        return _PhaseReserveCtx(self, reserve_s)

    def host_request_reserve(self, host, reserve_count):
        return _HostRequestReserveCtx(self, host, reserve_count)

    def _host_budget_exhausted_locked(self, host):
        cap = self.HOST_RUN_CAPS.get(host)
        if cap is None:
            return False, 0, 0, 0
        used = int((self.host_stats.get(host) or {}).get("requests", 0))
        res = int(self._host_reserves.get(host, 0))
        eff_cap = max(0, int(cap) - res)
        return used >= eff_cap, used, eff_cap, res

    def host_requests_remaining(self, host):
        h = _canonical_host(host)
        with self._lock:
            cap = self.HOST_RUN_CAPS.get(h)
            if cap is None:
                return 999999
            used = int((self.host_stats.get(h) or {}).get("requests", 0))
            res = int(self._host_reserves.get(h, 0))
            return max(0, int(cap) - res - used)

    def remaining(self):
        return max(0.0, self.deadline - time.monotonic())

    def phase_remaining(self, min_remaining=0.0):
        with self._lock:
            eff_res = max(float(min_remaining or 0.0), self._phase_reserve)
        return max(0.0, self.remaining() - eff_res)

    def _is_rate_limited_locked(self, host):
        return time.monotonic() < self._host_429_until.get(host, 0.0)

    def is_rate_limited(self, host):
        with self._lock:
            return self._is_rate_limited_locked(_canonical_host(host))

    def record_rate_limit(self, host, retry_after=None):
        """Monotonically extend host 429 cooldown under _lock and always record in host_stats."""
        h = _canonical_host(host)
        try:
            ra_s = float(retry_after) if retry_after is not None and str(retry_after).strip() != "" else 0.0
        except (ValueError, TypeError):
            ra_s = 0.0
        if not math.isfinite(ra_s) or ra_s <= 0.0:
            ra_s = 60.0
        cooldown_s = min(180.0, ra_s)
        new_until = time.monotonic() + cooldown_s
        with self._lock:
            if h not in self.host_stats:
                self.host_stats[h] = {"requests": 0, "errors": 0, "rateLimited": 0}
            self.host_stats[h]["rateLimited"] += 1
            self._host_429_until[h] = max(self._host_429_until.get(h, 0.0), new_until)

    def _get_host_controls(self, host):
        with self._lock:
            if host not in self._sems:
                conc, min_iv = self.HOST_POLICIES.get(host, (8, 0.0))
                self._sems[host] = threading.Semaphore(conc)
                self._spacing_locks[host] = threading.Lock()
                self._last_start[host] = 0.0
                self.host_stats.setdefault(host, {"requests": 0, "errors": 0, "rateLimited": 0})
            return self._sems[host], self._spacing_locks[host], self.HOST_POLICIES.get(host, (8, 0.0))[1]

    def charge_redirect_hop(self, host, optional=False):
        """Atomically enforce 429 cooldown + host cap/reserve and charge an HTTP redirect hop BEFORE dispatch."""
        h = _canonical_host(host)
        with self._lock:
            if optional and self._is_rate_limited_locked(h):
                raise RateLimitPausedError(f"Optional redirect skipped during 429 cooldown for {h}")
            cap_hit, used_n, eff_cap, res_n = self._host_budget_exhausted_locked(h)
            if cap_hit:
                msg = f"Host request cap/reserve reached on redirect for {h} ({used_n}/{eff_cap}, reserve={res_n})"
                raise RateLimitPausedError(msg) if optional else TimeoutError(msg)
            if h not in self.host_stats:
                self.host_stats[h] = {"requests": 0, "errors": 0, "rateLimited": 0}
            self.host_stats[h]["requests"] += 1

    def fetch(self, url, timeout=14, use_memo=True, min_remaining=0.0, optional=False, max_bytes=None):
        memo_key = url if max_bytes is None else f"{url}#max={int(max_bytes)}"
        if use_memo:
            with self._lock:
                if memo_key in self._memo:
                    return self._memo[memo_key]
        host = _canonical_host(url)
        # Check 1 (pre-semaphore): fail fast for 429 cooldown or centralized host request cap/reserve
        with self._lock:
            if optional and self._is_rate_limited_locked(host):
                raise RateLimitPausedError(f"Optional fetch skipped during 429 cooldown for {host}")
            cap_hit, used_n, eff_cap, res_n = self._host_budget_exhausted_locked(host)
            if cap_hit:
                msg = f"Host request cap/reserve reached for {host} ({used_n}/{eff_cap}, reserve={res_n})"
                raise RateLimitPausedError(msg) if optional else TimeoutError(msg)
        sem, sp_lock, min_iv = self._get_host_controls(host)
        with sem:
            # Check 2 (post-semaphore): recheck cooldown and host request cap/reserve
            with self._lock:
                if optional and self._is_rate_limited_locked(host):
                    raise RateLimitPausedError(f"Optional fetch skipped post-semaphore during 429 cooldown for {host}")
                cap_hit, used_n, eff_cap, res_n = self._host_budget_exhausted_locked(host)
                if cap_hit:
                    msg = f"Host request cap/reserve reached post-semaphore for {host} ({used_n}/{eff_cap}, reserve={res_n})"
                    raise RateLimitPausedError(msg) if optional else TimeoutError(msg)
            last_exc = None
            max_tries = 1 if optional else (2 if host in ("export.arxiv.org", "news.google.com") else 1)
            for attempt in range(max_tries):
                # Enforce start-to-start spacing before EVERY attempt
                if min_iv > 0:
                    with sp_lock:
                        now = time.monotonic()
                        wait = min_iv - (now - self._last_start[host])
                        if wait > 0:
                            if self.phase_remaining(min_remaining) < wait + 1.5:
                                raise TimeoutError(f"Fetch deadline/phase reserve reached before {host}")
                            time.sleep(wait)
                        self._last_start[host] = time.monotonic()
                # Check 3 (atomic post-spacing dispatch admission point under _lock before urlopen)
                with self._lock:
                    if optional and self._is_rate_limited_locked(host):
                        raise RateLimitPausedError(f"Optional fetch skipped at admission during 429 cooldown for {host}")
                    cap_hit, used_n, eff_cap, res_n = self._host_budget_exhausted_locked(host)
                    if cap_hit:
                        msg = f"Host request cap/reserve reached at dispatch for {host} ({used_n}/{eff_cap}, reserve={res_n})"
                        raise RateLimitPausedError(msg) if optional else TimeoutError(msg)
                    eff_res = max(float(min_remaining or 0.0), self._phase_reserve)
                    phase_deadline = self.deadline - eff_res
                    phase_rem = phase_deadline - time.monotonic()
                    if phase_rem < 1.5:
                        raise TimeoutError(f"Fetch deadline/phase reserve reached for {host}")
                    # Split tight phase budget across connect + body read so elapsed wall time stays <= phase_rem
                    connect_timeout = min(float(timeout), max(0.25, phase_rem * 0.5))
                    self.host_stats[host]["requests"] += 1
                redir_handler = None
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
                    if urllib.request.urlopen is _ORIG_URLOPEN:
                        subcaps = tuple(getattr(self._tls, "subcaps", ()) or ())
                        redir_handler = _DeadlineRedirectHandler(
                            phase_deadline, connect_timeout, scheduler=self, optional=optional, subcaps=subcaps,
                        )
                        opener = urllib.request.build_opener(redir_handler)
                        resp_ctx = opener.open(req, timeout=connect_timeout)
                    else:
                        resp_ctx = urllib.request.urlopen(req, timeout=connect_timeout)
                    with resp_ctx as r:
                        if time.monotonic() >= phase_deadline:
                            raise TimeoutError(f"Phase deadline reached after connect for {host}")
                        hdrs = r.headers if hasattr(r, "headers") and r.headers else {}
                        is_gzip_hdr = str(hdrs.get("Content-Encoding", "")).lower() == "gzip"
                        limit_b = int(max_bytes) if max_bytes is not None else None
                        if limit_b is not None:
                            cl_hdr = hdrs.get("Content-Length")
                            if cl_hdr and not is_gzip_hdr:
                                try:
                                    if int(cl_hdr) > limit_b:
                                        raise ValueError(f"Response Content-Length {cl_hdr} exceeds max_bytes={limit_b}")
                                except ValueError as cl_exc:
                                    if "exceeds max_bytes" in str(cl_exc):
                                        raise
                        # Locate socket (real HTTPResponse or timeout-aware test mock) so timeout tightens BEFORE EVERY read!
                        sock = None
                        for cand_sock in (
                            getattr(getattr(getattr(r, "fp", None), "raw", None), "_sock", None),
                            getattr(r, "_sock", None),
                            r if hasattr(r, "settimeout") else None,
                        ):
                            if cand_sock is not None and hasattr(cand_sock, "settimeout"):
                                sock = cand_sock
                                break
                        # Unified single-read-bounded chunk loop: recalculates remaining budget & socket timeout before EVERY underlying read!
                        chunks = []
                        total_read = 0
                        read_fn = getattr(r, "read1", None) or r.read
                        while True:
                            read_rem = phase_deadline - time.monotonic()
                            if read_rem <= 0.0:
                                raise TimeoutError(f"Phase deadline reached before body read for {host}")
                            if sock is not None:
                                try:
                                    sock.settimeout(min(float(timeout), read_rem))
                                except Exception:
                                    pass
                            step_n = min(8192, (limit_b + 1) - total_read) if limit_b is not None else 16384
                            try:
                                chunk = read_fn(step_n)
                                single_shot = False
                            except TypeError:
                                chunk = r.read()
                                single_shot = True
                            if time.monotonic() > phase_deadline:
                                raise TimeoutError(f"Phase deadline exceeded during body read for {host}")
                            if not chunk:
                                break
                            chunks.append(chunk)
                            total_read += len(chunk)
                            if limit_b is not None and total_read > limit_b:
                                raise ValueError(f"Response body exceeds max_bytes={limit_b}")
                            if single_shot:
                                break
                        raw = b"".join(chunks)
                        if time.monotonic() > phase_deadline:
                            raise TimeoutError(f"Phase deadline exceeded after body read for {host}")
                        if is_gzip_hdr or raw[:2] == b"\x1f\x8b":
                            import zlib
                            out_parts = []
                            out_len = 0
                            buf = raw
                            try:
                                while buf:
                                    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                    if limit_b is not None:
                                        rem_cap = (limit_b + 1) - out_len
                                        piece = decomp.decompress(buf, rem_cap)
                                        if decomp.unconsumed_tail:
                                            raise ValueError(f"Decompressed response exceeds max_bytes={limit_b}")
                                    else:
                                        piece = decomp.decompress(buf)
                                    piece += decomp.flush()
                                    out_len += len(piece)
                                    if limit_b is not None and out_len > limit_b:
                                        raise ValueError(f"Decompressed response exceeds max_bytes={limit_b}")
                                    if not decomp.eof:
                                        raise ValueError("Truncated or incomplete gzip stream (missing EOF)")
                                    out_parts.append(piece)
                                    buf = decomp.unused_data
                                raw = b"".join(out_parts)
                            except zlib.error as zexc:
                                raise ValueError(f"Invalid gzip stream: {zexc}") from zexc
                    if use_memo:
                        with self._lock:
                            self._memo[memo_key] = raw
                    return raw
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    err_url = getattr(exc, "url", None) or (redir_handler.last_redirect_url if redir_handler is not None else "") or url
                    err_host = _canonical_host(err_url) or host
                    if exc.code == 429:
                        self.record_rate_limit(err_host, ra)
                    if exc.code in (429, 503) and attempt + 1 < max_tries and err_host == host:
                        if exc.code == 503:
                            with self._lock:
                                self.host_stats.setdefault(err_host, {"requests": 0, "errors": 0, "rateLimited": 0})
                                self.host_stats[err_host]["rateLimited"] += 1
                        try:
                            backoff = min(8.0, max(min_iv, float(ra))) if ra else max(min_iv, 3.5)
                        except ValueError:
                            backoff = max(min_iv, 3.5)
                        if self.phase_remaining(min_remaining) > backoff + 2.0:
                            time.sleep(backoff)
                            continue
                    with self._lock:
                        self.host_stats.setdefault(err_host, {"requests": 0, "errors": 0, "rateLimited": 0})
                        self.host_stats[err_host]["errors"] += 1
                    raise
                except Exception as exc:
                    last_exc = exc
                    with self._lock:
                        self.host_stats[host]["errors"] += 1
                    raise
            raise last_exc


SCHEDULER = HostScheduler()


def fetch_bytes(url, timeout=14, min_remaining=0.0, optional=False, max_bytes=None):
    return SCHEDULER.fetch(url, timeout=timeout, use_memo=True, min_remaining=min_remaining, optional=optional, max_bytes=max_bytes)


def fetch_text(url, timeout=14, min_remaining=0.0, optional=False):
    return fetch_bytes(url, timeout=timeout, min_remaining=min_remaining, optional=optional).decode("utf-8", errors="replace")


def fetch_json(url, timeout=14, min_remaining=0.0, optional=False):
    return json.loads(fetch_text(url, timeout=timeout, min_remaining=min_remaining, optional=optional))


def _safe_int(val, default=0):
    try:
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, float) and not math.isfinite(val):
            return default
        return int(val)
    except (ValueError, TypeError, OverflowError):
        return default


def load_ttl_cache(path):
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def save_atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def clean_title_tex(s):
    """Strip common inline TeX superscripts/subscripts (e.g. Li$^{2}$SAO -> Li²SAO) without touching dollar amounts."""
    if not s or "$" not in s:
        return s
    s = re.sub(r"\$\^\{?2\}?\$", "²", s)
    s = re.sub(r"\$\^\{?3\}?\$", "³", s)
    s = re.sub(r"\$\^\{([A-Za-z0-9+\-]+)\}\$", r"^\1", s)
    s = re.sub(r"\$_\{([A-Za-z0-9+\-]+)\}\$", r"_\1", s)
    s = re.sub(r"\$\\(?:mathrm|text|mathbf|mathcal)\{([^}]+)\}\$", r"\1", s)
    return s


def clean_text(raw):
    if not raw:
        return ""
    s = re.sub(r"<!\[CDATA\[([\s\S]*?)\]\]>", r"\1", str(raw))
    s = re.sub(r"<(script|style)[\s\S]*?</\1>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]*>", " ", s)
    s = unescape(s)
    s = clean_title_tex(s)
    return re.sub(r"\s+", " ", s).strip()


def make_excerpt(raw, limit_chars=260):
    s = clean_text(raw)
    s = re.sub(r"arXiv:[\s\S]*?Abstract:\s*", "", s, flags=re.I)
    s = re.sub(r"\[(.*?)\]\([^)]*\)", r"\1", s)
    if len(s) > limit_chars:
        s = s[:limit_chars].rsplit(" ", 1)[0] + "…"
    return s


def safe_url(val):
    if not isinstance(val, str) or not val.strip():
        return ""
    u = val.strip()
    p = urlparse(u)
    if p.scheme == "https" and p.netloc and not p.username and not p.password:
        return u
    return ""


def parse_iso(val, now_ts):
    if not val:
        return ""
    s = str(val).strip()
    s_norm = re.sub(r"^(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)$", r"\1T\2Z", s)
    if re.fullmatch(r"\d{4}-\d\d-\d\d", s_norm):
        s_norm += "T00:00:00Z"
    dt = None
    try:
        dt = datetime.fromisoformat(s_norm.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(s)
        except Exception:
            return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    ts = dt.timestamp()
    if ts > now_ts + 3600:
        return ""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_xml_feed(xml_text, source_name, now_ts, limit=10):
    """Parse RSS 2.0 or Atom 1.0 using stdlib ElementTree."""
    out = []
    try:
        root = ET.fromstring(xml_text.strip().encode("utf-8", errors="ignore"))
    except ET.ParseError:
        # Fallback regex for malformed RSS
        for m in list(re.finditer(r"<item\b[^>]*>([\s\S]*?)</item>", xml_text, re.I))[:limit]:
            blk = m.group(1)
            def fld(tag):
                fm = re.search(rf"<{tag}(?:\s[^>]*)?>([\s\S]*?)</{tag}>", blk, re.I)
                return clean_text(fm.group(1)) if fm else ""
            link = safe_url(fld("link") or fld("guid"))
            title = fld("title")
            if title and link:
                out.append({
                    "title": title,
                    "link": link,
                    "summary": make_excerpt(fld("description")),
                    "date": parse_iso(fld("pubDate"), now_ts),
                    "source": source_name,
                })
        return out

    def strip_ns(tag):
        return tag.split("}", 1)[-1].lower()

    root_name = strip_ns(root.tag)
    if root_name == "feed":
        # Atom 1.0
        for entry in root.findall("./*")[:limit * 2]:
            if strip_ns(entry.tag) != "entry":
                continue
            title = ""
            link = ""
            summary = ""
            pub = ""
            for ch in entry:
                cn = strip_ns(ch.tag)
                if cn == "title":
                    title = clean_text(ch.text or "".join(ch.itertext()))
                elif cn == "link":
                    href = ch.attrib.get("href", "")
                    rel = ch.attrib.get("rel", "alternate")
                    if href and (not link or rel == "alternate"):
                        link = safe_url(href)
                elif cn in ("summary", "content") and not summary:
                    summary = make_excerpt(ch.text or "".join(ch.itertext()))
                elif cn in ("published", "updated") and not pub:
                    pub = parse_iso(ch.text, now_ts)
            if title and link:
                out.append({"title": title, "link": link, "summary": summary, "date": pub, "source": source_name})
            if len(out) >= limit:
                break
    else:
        # RSS 2.0 / RDF
        items = [el for el in root.iter() if strip_ns(el.tag) == "item"]
        for item in items[:limit * 2]:
            title = link = summary = pub = ""
            for ch in item:
                cn = strip_ns(ch.tag)
                txt = ch.text or "".join(ch.itertext())
                if cn == "title" and not title:
                    title = clean_text(txt)
                elif cn == "link" and not link:
                    link = safe_url(txt)
                elif cn == "guid" and not link:
                    link = safe_url(txt)
                elif cn in ("description", "encoded") and not summary:
                    summary = make_excerpt(txt)
                elif cn in ("pubdate", "date", "published", "updated") and not pub:
                    pub = parse_iso(txt, now_ts)
            if title and link:
                out.append({"title": title, "link": link, "summary": summary, "date": pub, "source": source_name})
            if len(out) >= limit:
                break
    return out


def norm_key(s):
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def title_tokens(title):
    return {w for w in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", str(title or "").lower())}


def title_sim(a, b):
    sa, sb = title_tokens(a), title_tokens(b)
    if not sa or not sb:
        return 0.0
    return 2.0 * len(sa & sb) / (len(sa) + len(sb))


def canonical_key(link):
    m = re.search(r"/(?:abs|pdf|papers)/(\d{4}\.\d{4,5})", link)
    if m and re.search(r"(arxiv\.org|huggingface\.co)", link):
        return "paper:" + m.group(1)
    p = urlparse(link)
    host = p.netloc.lower().removeprefix("www.")
    path = p.path.rstrip("/")
    return f"{host}{path}"


def is_clean_candidate(title, summary="", source_kind=""):
    blob = f"{title} {summary}"
    if SPONSOR_OR_HYPE_RE.search(blob):
        return False
    if OFF_TOPIC_RE.search(title):
        return False
    # Whitelisted opinion leaders: accept if related to AI/LLM/research/engineering
    if source_kind == "opinion":
        return bool(re.search(r"\b(ai|llm|model|train|rl|gpt|claude|qwen|deepseek|code|agent|token|neural|attention|math|scale|benchmark|compute|gpu)\b|模型|训练|语言|优化|注意|强化|推理|算力", blob, re.I))
    return bool(LLM_CONTEXT_RE.search(blob))


def deterministic_classify(title, summary="", source_kind="", explicit_kind=None):
    """Deterministic fallback classifier (also enforces strict boundaries)."""
    t = str(title or "")
    blob = f"{t} {summary}"
    if explicit_kind in ("model", "dataset", "rl", "pretrain", "opinion", "community"):
        if explicit_kind == "opinion":
            # Leader post that's specifically about RL gets RL accent flag too
            return "opinion", bool(RL_STRICT_RE.search(blob))
        return explicit_kind, explicit_kind == "rl" or bool(RL_STRICT_RE.search(t))
    if source_kind == "opinion":
        return "opinion", bool(RL_STRICT_RE.search(blob))
    if source_kind == "community":
        return "community", bool(RL_STRICT_RE.search(t))
    if DATASET_STRICT_RE.search(t):
        return "dataset", bool(RL_STRICT_RE.search(blob))
    if RL_STRICT_RE.search(t):
        return "rl", True
    if MODEL_RELEASE_RE.search(t):
        return "model", bool(RL_STRICT_RE.search(blob))
    if PRETRAIN_STRICT_RE.search(t):
        return "pretrain", False
    if RL_STRICT_RE.search(blob) and not OFF_TOPIC_RE.search(blob):
        return "rl", True
    if PRETRAIN_STRICT_RE.search(blob):
        return "pretrain", False
    if source_kind == "lab":
        return "model", False
    return None, False


# ==================== DATA SOURCE COLLECTORS ====================
ARENA_ORG_TO_HF_ORGS = {
    "reflection": {"reflection"},
    "zai": {"zai-org", "thudm"},
    "zhipu": {"zai-org", "thudm"},
    "alibaba": {"qwen", "alibaba-nlp"},
    "qwen": {"qwen", "alibaba-nlp"},
    "deepseek": {"deepseek-ai"},
    "moonshot": {"moonshotai"},
    "xiaomi": {"xiaomimimo"},
    "google": {"google"},
    "nvidia": {"nvidia"},
    "allenai": {"allenai"},
    "mistral": {"mistralai"},
    "openai": {"openai"},
    "tencent": {"tencent"},
    "minimax": {"minimaxai"},
    "stepfun": {"stepfun-ai"},
    "meituan": {"meituan-longcat"},
    "meta": {"meta-llama"},
    "cohere": {"coherelabs"},
    "ibm": {"ibm-granite"},
    "microsoft": {"microsoft"},
    "ifm": {"ifm", "llm360"},
    "llm360": {"ifm", "llm360"},
    "nanbeige": {"nanbeige"},
    "openbmb": {"openbmb"},
    "prime-intellect": {"primeintellect"},
    "primeintellect": {"primeintellect"},
    "thinking-machines": {"thinkingmachines"},
    "thinkingmachines": {"thinkingmachines"},
    "internlm": {"internlm"},
    "ant-group": {"inclusionai"},
    "inclusionai": {"inclusionai"},
    "swiss-ai": {"swiss-ai"},
    "huggingface": {"huggingfacetb", "huggingfaceh4", "huggingfaceswarms"},
    "domyn": {"domyn"},
    "ai21-labs": {"ai21labs"},
    "arcee-ai": {"arcee-ai"},
    "zeroone-ai": {"01-ai"},
    "nousresearch": {"nousresearch"},
    "trillionlabs": {"trillionlabs"},
    "ai-sage": {"ai-sage"},
    "liquid": {"liquidai"},
    "liquidai": {"liquidai"},
    "marin": {"marin-community"},
    "eleutherai": {"eleutherai"},
    "baai": {"baai"},
    "lgai": {"lgai-exaone"},
    "upstage": {"upstage"},
    "sakana": {"sakanaai"},
    "sarvam": {"sarvamai"},
    "openllm-france": {"openllm-france"},
}

ARENA_PERMISSIVE_EXACT = {
    "apache 2.0", "apache-2.0", "apache2.0", "mit", "bsd", "bsd-2-clause",
    "bsd-3-clause", "bsd-3-clause-clear", "cc-by-4.0", "cc-by-sa-4.0",
    "cc0-1.0", "odc-by", "openmdw", "openmdw-1.1", "mpl-2.0",
    "lgpl-3.0", "gpl-3.0", "cdla-permissive-2.0", "isc",
}


def is_arena_permissive_license(lic_str):
    """Exact normalized permissive-license predicate for LMArena reverse nomination (rejects CC-BY-NC/ND/custom/other)."""
    raw = re.sub(r"\s+", " ", str(lic_str or "").strip().lower())
    if not raw or any(tok in raw for tok in ("-nc", "non-commercial", "noncommercial", "-nd", "no-deriv", "proprietary", "custom", "other", "modified", "research")):
        return False
    if raw in ARENA_PERMISSIVE_EXACT or raw.replace(" ", "-") in ARENA_PERMISSIVE_EXACT:
        return True
    return False


def fetch_lmarena_open():
    rows = []
    publish_date = ""
    for off in (0, 100, 200, 300):
        if SCHEDULER.phase_remaining(PRE_STAGE_MIN_REMAINING_S) < 2.0:
            break
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=lmarena-ai%2Fleaderboard-dataset&config=text&split=latest&offset={off}&length=100"
        )
        try:
            d = fetch_json(url, timeout=8, min_remaining=PRE_STAGE_MIN_REMAINING_S)
        except Exception:
            continue
        for entry in d.get("rows", []):
            r = entry.get("row", {})
            if r.get("category") != "overall":
                continue
            if str(r.get("license", "")).strip().lower() == "proprietary":
                continue
            if not publish_date and r.get("leaderboard_publish_date"):
                publish_date = str(r["leaderboard_publish_date"])
            rows.append({
                "modelName": str(r.get("model_name", "")).strip(),
                "org": str(r.get("organization", "")).strip(),
                "license": str(r.get("license", "")).strip(),
                "elo": round(float(r["rating"]), 1) if r.get("rating") is not None else None,
                "rank": _safe_int(r.get("rank"), default=None) if r.get("rank") is not None else None,
                "publishDate": str(r.get("leaderboard_publish_date", "")),
            })
    return {"publishDate": publish_date, "rows": rows}


def arena_org_to_hf_orgs(arena_org):
    """Map an LMArena organization slug to verified official HF org namespaces (exact approved aliases only)."""
    raw = str(arena_org or "").strip().lower()
    if not raw:
        return set()
    if raw in ARENA_ORG_TO_HF_ORGS:
        return set(ARENA_ORG_TO_HF_ORGS[raw])
    return set()


def match_arena(model_entry, arena_rows):
    """Strict joint (official_hf_org, normalized_model_name) LMArena matcher.
    Rejects missing/unknown Arena orgs and prevents same-name lookalike repos from different orgs from hijacking Elo."""
    mid = str(model_entry.get("id") or "")
    if "/" not in mid:
        return None
    hf_org_low = mid.split("/", 1)[0].strip().lower()
    if not hf_org_low:
        return None

    by_org_name = {}
    for ar in arena_rows or ():
        mapped_orgs = arena_org_to_hf_orgs(ar.get("org"))
        if not mapped_orgs:
            continue
        ak = norm_key(ar.get("modelName", ""))
        if not ak:
            continue
        for mapped_org in mapped_orgs:
            key = (mapped_org, ak)
            if key not in by_org_name or (ar.get("elo") or 0) > (by_org_name[key].get("elo") or 0):
                by_org_name[key] = ar

    for cand in list(model_entry.get("arenaAliases") or []) + [model_entry.get("name", ""), mid.split("/", 1)[-1]]:
        ck = norm_key(cand)
        if ck and (hf_org_low, ck) in by_org_name:
            return by_org_name[(hf_org_low, ck)]
    return None


def format_param_b(param_b):
    if param_b is None:
        return ""
    if param_b >= 1000:
        return f"{param_b / 1000:.2f}".rstrip("0").rstrip(".") + "T"
    if param_b >= 100:
        return f"{round(param_b)}B"
    if param_b >= 10:
        s = f"{param_b:.1f}".rstrip("0").rstrip(".")
        return s + "B"
    return f"{param_b:.1f}".rstrip("0").rstrip(".") + "B"


def classify_size_bucket(param_b):
    if param_b is None:
        return "unknown"
    if param_b <= 10.0:
        return "small"
    if param_b <= 50.0:
        return "medium"
    if param_b <= 200.0:
        return "large"
    return "xlarge"


NON_WEIGHT_FILE_RE = re.compile(
    r"(optimizer|scheduler|rng_state|training_args|trainer_state|tokenizer|vocab|merges|"
    r"adapter|lora|mm_projector|projector|config|placeholder|dummy|empty)",
    re.I,
)
WEIGHT_BIN_FILE_RE = re.compile(
    r"^(?:pytorch_model|model|consolidated|weights)(?:[-_.\d]+of[-_.\d]+|\.\d+)?\.(?:bin|pt|pth)$",
    re.I,
)
MIN_WEIGHT_SHARD_BYTES = 1_000_000


def _is_valid_finite_size(val, min_bytes=MIN_WEIGHT_SHARD_BYTES):
    """Strict numeric size check (rejects strings like '999999999', booleans, None, NaN, Inf, and < min_bytes)."""
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and val >= min_bytes
    )


def is_real_weight_filename(filename):
    raw = str(filename or "").strip()
    base = raw.rsplit("/", 1)[-1].lower()
    if not base or NON_WEIGHT_FILE_RE.search(base) or DISQUALIFYING_MODEL_FILE_RE.search(raw):
        return False
    return base.endswith(".safetensors") or bool(WEIGHT_BIN_FILE_RE.match(base))


def has_verified_weight_evidence(info):
    """Require real upstream HF weight/safetensors evidence with verified strict finite numeric non-zero size.
    Rejects empty repos, optimizer.pt, adapter*.safetensors, orphaned index.json, 0-byte placeholders,
    string-valued sizes, sizeless sibling dicts, and contradictory zero safetensors summaries."""
    if not isinstance(info, dict):
        return False
    st = info.get("safetensors")
    if isinstance(st, dict) and st:
        total = st.get("total")
        tfs = st.get("totalFileSize")
        # Check explicit contradictory 0-param/0-byte summaries FIRST before trusting positive parameters dict!
        if (isinstance(total, (int, float)) and not isinstance(total, bool) and total == 0) or (
            isinstance(tfs, (int, float)) and not isinstance(tfs, bool) and tfs == 0
        ):
            return False
        if _is_valid_finite_size(total, 1e7) or _is_valid_finite_size(tfs, 1e7):
            return True
        params = st.get("parameters")
        if isinstance(params, dict):
            psum = sum(
                v for v in params.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
            )
            if psum >= 1e7:
                return True
    siblings = info.get("siblings")
    if isinstance(siblings, list):
        for s in siblings:
            if not isinstance(s, dict):
                continue
            fn = str(s.get("rfilename") or s.get("path") or "").strip()
            if not is_real_weight_filename(fn):
                continue
            # Strict numeric finite size >= 1 MB (rejects missing size, 0-byte, and string sizes!)
            if _is_valid_finite_size(s.get("size"), MIN_WEIGHT_SHARD_BYTES):
                return True
    return False


DISQUALIFYING_MODEL_FILE_RE = re.compile(
    r"(?:^|/)(?:adapter_config\.json|lora_config\.json|peft_config\.json|adapter_model\.[^/]+|mergekit_config\.ya?ml|"
    r"quantize_config\.json|quant_config\.json|[^/]*\.gguf|"
    r"(?:[^/]*[-_.])?(?:lora|adapter|awq|gptq|exl2|quant|quantized|bnb)(?:[-_.][^/]*)?\.(?:safetensors|bin|pt|pth))$",
    re.I,
)


def _is_valid_siblings_manifest(siblings):
    """Return True ONLY when siblings is a non-empty list of well-formed file dicts with non-empty string filenames."""
    if not isinstance(siblings, list) or not siblings:
        return False
    for s in siblings:
        if not isinstance(s, dict):
            return False
        fn = s.get("rfilename") if s.get("rfilename") is not None else s.get("path")
        if not isinstance(fn, str) or not fn.strip():
            return False
    return True


def inspect_model_manifest(info):
    """Inspect complete HF siblings & cardData.base_model_relation before compacting.
    Returns (has_disqualifying_file: bool, base_model_relations: list[str])."""
    has_disq = bool(info.get("hasDisqualifyingFile")) if isinstance(info, dict) else False
    rels = []
    if isinstance(info, dict):
        if isinstance(info.get("baseModelRelation"), list):
            for x in info["baseModelRelation"]:
                if isinstance(x, str) and x.strip():
                    rels.append(x.strip().lower())
        card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
        bmr = card.get("base_model_relation")
        if isinstance(bmr, str) and bmr.strip():
            rels.append(bmr.strip().lower())
        elif isinstance(bmr, list):
            for x in bmr:
                if isinstance(x, str) and x.strip():
                    rels.append(x.strip().lower())
        siblings = info.get("siblings")
        if isinstance(siblings, list):
            for s in siblings:
                if isinstance(s, dict):
                    fn = s.get("rfilename") if s.get("rfilename") is not None else s.get("path")
                    fn_s = fn.strip() if isinstance(fn, str) else ""
                elif isinstance(s, str):
                    fn_s = s.strip()
                else:
                    continue
                if fn_s and DISQUALIFYING_MODEL_FILE_RE.search(fn_s):
                    has_disq = True
                    break
    return has_disq, sorted(set(rels))


def has_full_checkpoint_weight_evidence(info):
    """Require full LLM checkpoint weight floor (>= 100 MB total verified weight bytes OR >= 50M verified params).
    Prevents small 2 MB placeholder safetensors from bypassing admission while admitting real >= 100M models and 2.97 GB .bin repos."""
    if not has_verified_weight_evidence(info):
        return False
    st = info.get("safetensors")
    if isinstance(st, dict) and st:
        total = st.get("total")
        tfs = st.get("totalFileSize")
        if _is_valid_finite_size(total, MIN_FULL_CHECKPOINT_PARAMS) or _is_valid_finite_size(tfs, MIN_FULL_CHECKPOINT_BYTES):
            return True
        params = st.get("parameters")
        if isinstance(params, dict):
            psum = sum(
                v for v in params.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
            )
            if psum >= MIN_FULL_CHECKPOINT_PARAMS:
                return True
    siblings = info.get("siblings")
    if isinstance(siblings, list):
        total_bytes = 0.0
        for s in siblings:
            if not isinstance(s, dict):
                continue
            fn = str(s.get("rfilename") or s.get("path") or "").strip()
            if is_real_weight_filename(fn) and _is_valid_finite_size(s.get("size"), MIN_WEIGHT_SHARD_BYTES):
                total_bytes += float(s["size"])
        if total_bytes >= MIN_FULL_CHECKPOINT_BYTES:
            return True
    return False


STEP_REF_RE = re.compile(
    r"(?:step|ckpt|checkpoint|token|stage\d|phase|iter|\d+(?:\.\d+)?[tmbk](?:$|[-_]))|^\d{4,}$",
    re.I,
)
NON_LLM_ARCH_RE = re.compile(
    r"(?:^|[^a-z])(?:vit|clip|siglip|bert|roberta|deberta|electra|whisper|wav2vec\w*|hubert|resnet|"
    r"convnext|swin|dino|sam|yolo|detr|unet|vae|diffusion|autoencoder|imageclassification|"
    r"audio|speech|objectdetection|segmentation)",
    re.I,
)
LLM_ARCH_RE = re.compile(
    r"(ForCausalLM|LMHeadModel|ForConditionalGeneration|ForTextGeneration|"
    r"\b(?:llama|qwen\w*|deepseek\w*|mistral|mixtral|gemma\w*|olmo\w*|domyn\w*|gpt\w*|"
    r"granite|phi\w*|starcoder\w*|mamba\w*|jamba|falcon|internlm\w*|glm\w*|chatglm|"
    r"minicpm\w*|nemotron|cohere\w*|command|smollm|apertus|marin|pythia|gpt_neox|"
    r"amber|k2|trillion|gigachat|beam|nanbeige|mimo|baichuan|yi|bloom|opt|rwkv|arctic|dbrx)\b)",
    re.I,
)
STEP_STAGE_STRIP_RE = re.compile(r"\([^)]*(?:步长|步|分相)[^)]*\)")


def _natural_ref_sort_key(rname):
    parts = re.split(r"(\d+)", str(rname or "").lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts if p)


def is_llm_config_payload(cfg):
    """Verify a checkpoint's config.json describes an autoregressive/multimodal LLM (unconditionally rejects vision/audio/BERT)."""
    if not isinstance(cfg, dict) or not cfg:
        return False
    archs = cfg.get("architectures")
    arch_str = " ".join(str(a) for a in (archs if isinstance(archs, list) else [archs or ""]))
    mtype = str(cfg.get("model_type") or "")
    combined = f"{arch_str} {mtype}".strip()
    if not combined:
        return False
    # Unconditional non-LLM rejection FIRST (blocks BertLMHeadModel, WhisperForConditionalGeneration, vit+LlamaForCausalLM!)
    if NON_LLM_ARCH_RE.search(mtype) or NON_LLM_ARCH_RE.search(arch_str):
        return False
    return bool(LLM_ARCH_RE.search(combined))


def _strip_step_stage_annotations(stages):
    cleaned = []
    for s in (stages or []):
        t = STEP_STAGE_STRIP_RE.sub("", str(s)).strip()
        if t and t not in cleaned:
            cleaned.append(t)
    return cleaned or ["Open Weights"]


def verify_checkpoint_repo(ckpt_id, expected_org, step_cache, http_budget, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=None):
    """Unified fail-closed verifier for step-level checkpoint repos (shared by curated AND auto-discovered models).
    Verifies: (1) same org, (2) >=5 distinct targetCommit step branches/tags, (3) 2 distinct spot-checked commits
    carrying config.json + >=1MB real weight shards with DISTINCT weight LFS/object IDs, (4) LLM config.json."""
    if not ckpt_id or "/" not in ckpt_id:
        return {"verified": False, "status": "invalid_id", "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}
    c_org = ckpt_id.split("/", 1)[0].strip().lower()
    if c_org != str(expected_org or "").strip().lower():
        return {"verified": False, "status": "org_mismatch", "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}

    def _cache_get(k):
        if cache_lock:
            with cache_lock:
                return step_cache.get(k) if isinstance(step_cache, dict) else None
        return step_cache.get(k) if isinstance(step_cache, dict) else None

    def _cache_set(k, val):
        if isinstance(step_cache, dict):
            if cache_lock:
                with cache_lock:
                    step_cache[k] = val
            else:
                step_cache[k] = val

    ck = ckpt_id.lower()
    cached = _cache_get(ck)
    if (
        isinstance(cached, dict)
        and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
        and cached.get("status") in ("ok", "empty", "not_found", "private_or_gated")
        and (now_ts - float(cached.get("ts") or 0)) < 86400.0
    ):
        return dict(cached)

    # Atomic 4-call reservation under cache_lock (1 refs + 2 tree + 1 config.json) so concurrent workers
    # never starve each other mid-verification; any unspent calls on early exit are refunded atomically!
    def _reserve(n=4):
        if not isinstance(http_budget, dict):
            return True
        if cache_lock:
            with cache_lock:
                if http_budget.get("used", 0) + n > http_budget.get("limit", 999):
                    return False
                http_budget["used"] = http_budget.get("used", 0) + n
                return True
        if http_budget.get("used", 0) + n > http_budget.get("limit", 999):
            return False
        http_budget["used"] = http_budget.get("used", 0) + n
        return True

    def _refund(n):
        if n <= 0 or not isinstance(http_budget, dict):
            return
        if cache_lock:
            with cache_lock:
                http_budget["used"] = max(0, http_budget.get("used", 0) - n)
        else:
            http_budget["used"] = max(0, http_budget.get("used", 0) - n)

    if SCHEDULER.phase_remaining(min_remaining) < 4.0 or not _reserve(4):
        return {"verified": False, "status": "budget_skipped", "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}

    reserved_left = 4
    try:
        reserved_left -= 1
        try:
            refs = fetch_json(f"https://huggingface.co/api/models/{ckpt_id}/refs", timeout=8, min_remaining=min_remaining, optional=True)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "not_found", "verified": False, "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}
                _cache_set(ck, res)
                return res
            if exc.code in (401, 403):
                res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "private_or_gated", "verified": False, "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}
                _cache_set(ck, res)
                return res
            return {"verified": False, "status": "transient_err", "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}
        except Exception:
            return {"verified": False, "status": "transient_err", "candidateStepCommits": 0, "verifiedStepCommits": 0, "checkpointUrl": ""}

        # Collect branches & tags matching STEP_REF_RE and deduplicate by targetCommit (5 refs -> 1 commit = 1!)
        by_commit = {}
        for ref_group in ("branches", "tags"):
            for item in (refs.get(ref_group) or []) if isinstance(refs, dict) else []:
                if not isinstance(item, dict):
                    continue
                rname = str(item.get("name") or "").strip()
                commit = str(item.get("targetCommit") or item.get("oid") or "").strip()
                if not rname or rname.lower() == "main" or not commit:
                    continue
                if STEP_REF_RE.search(rname):
                    if commit not in by_commit:
                        by_commit[commit] = rname

        distinct_items = sorted(by_commit.items(), key=lambda kv: (_natural_ref_sort_key(kv[1]), kv[0]))
        if len(distinct_items) < 5:
            res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "empty", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
            _cache_set(ck, res)
            return res

        # Spot-verify 2 distinct commits (earliest & latest numeric-ordered ref) for config.json + >=1MB real weight + distinct weight OIDs
        sample_commits = [distinct_items[0], distinct_items[-1]]
        weight_oid_sets = []
        for commit, rname in sample_commits:
            reserved_left -= 1
            try:
                tree = fetch_json(
                    f"https://huggingface.co/api/models/{ckpt_id}/tree/{quote(commit, safe='')}?recursive=false",
                    timeout=8, min_remaining=min_remaining, optional=True,
                )
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 410):
                    res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "not_found", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
                    _cache_set(ck, res)
                    return res
                if exc.code in (401, 403):
                    res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "private_or_gated", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
                    _cache_set(ck, res)
                    return res
                return {"verified": False, "status": "transient_err", "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
            except Exception:
                return {"verified": False, "status": "transient_err", "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}

            has_cfg = False
            w_oids = set()
            for entry in (tree if isinstance(tree, list) else []):
                if not isinstance(entry, dict):
                    continue
                p = str(entry.get("path") or "").strip()
                if p.lower() == "config.json":
                    has_cfg = True
                elif is_real_weight_filename(p) and _is_valid_finite_size(entry.get("size"), MIN_WEIGHT_SHARD_BYTES):
                    lfs_oid = str((entry.get("lfs") or {}).get("oid") or entry.get("oid") or "").strip()
                    if lfs_oid:
                        w_oids.add(lfs_oid)
            if not has_cfg or not w_oids:
                res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "empty", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
                _cache_set(ck, res)
                return res
            weight_oid_sets.append(w_oids)

        if len(weight_oid_sets) < 2 or weight_oid_sets[0] == weight_oid_sets[1]:
            res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "empty", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
            _cache_set(ck, res)
            return res

        # Verify config.json describes an actual LLM architecture (bounded <= 64 KB DURING reading!)
        latest_commit, latest_ref = sample_commits[-1]
        reserved_left -= 1
        try:
            cfg_raw = fetch_bytes(
                f"https://huggingface.co/{ckpt_id}/resolve/{quote(latest_commit, safe='')}/config.json",
                timeout=8, min_remaining=min_remaining, optional=True, max_bytes=65536,
            )
            if not isinstance(cfg_raw, (bytes, bytearray)) or len(cfg_raw) > 65536:
                raise ValueError("config.json exceeds 64KB limit")
            cfg_obj = json.loads(cfg_raw.decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "not_found", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
                _cache_set(ck, res)
                return res
            if exc.code in (401, 403):
                res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "private_or_gated", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
                _cache_set(ck, res)
                return res
            return {"verified": False, "status": "transient_err", "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
        except ValueError:
            res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "empty", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
            _cache_set(ck, res)
            return res
        except Exception:
            return {"verified": False, "status": "transient_err", "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}

        if not is_llm_config_payload(cfg_obj):
            res = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "empty", "verified": False, "candidateStepCommits": len(distinct_items), "verifiedStepCommits": 0, "checkpointUrl": ""}
            _cache_set(ck, res)
            return res

        res = {
            "ts": now_ts,
            "schemaVersion": HF_CACHE_SCHEMA_VERSION,
            "status": "ok",
            "verified": True,
            "candidateStepCommits": len(distinct_items),
            "verifiedStepCommits": 2,
            "distinctWeightOids": 2,
            "verifiedRef": latest_ref,
            "checkpointUrl": f"https://huggingface.co/{ckpt_id}/tree/{quote(latest_ref, safe='')}",
        }
        _cache_set(ck, res)
        return res
    finally:
        _refund(reserved_left)


def extract_param_b(info, spec_params="", model_id=""):
    """Extract verified parameter count (in Billions) from HF safetensors first, else spec/id."""
    st = (info.get("safetensors") or {}) if isinstance(info, dict) else {}
    total = st.get("total")
    if isinstance(total, (int, float)) and total >= 1e7:
        return round(float(total) / 1e9, 2)
    params = st.get("parameters")
    if isinstance(params, dict):
        psum = sum(v for v in params.values() if isinstance(v, (int, float)))
        if psum >= 1e7:
            return round(float(psum) / 1e9, 2)
    # Fallback: parse explicit parameter label before '·' (avoid matching training token counts like 15T)
    head = str(spec_params or "").split("·", 1)[0]
    nums = []
    for m in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([bBmM])(?![a-zA-Z])", head):
        val = float(m.group(1))
        if m.group(2).lower() == "m":
            val /= 1000.0
        nums.append(val)
    if nums:
        return round(max(nums), 2)
    for m in re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", str(model_id or "")):
        return round(float(m.group(1)), 2)
    return None


def enrich_model(spec, arena_rows, step_cache=None, step_budget=None, now_ts=None, cache_lock=None):
    mid = spec["id"]
    org = mid.split("/", 1)[0] if "/" in mid else ""
    now_ts = time.time() if now_ts is None else now_ts
    info = {}
    hf_exists = False
    definitive_http_reject = False
    try:
        info = fetch_json(f"https://huggingface.co/api/models/{mid}?blobs=true", timeout=10, min_remaining=MODELS_MIN_REMAINING_S)
        if isinstance(info, dict) and info.get("id"):
            if str(info.get("id") or "").strip().lower() == str(mid).strip().lower():
                hf_exists = True
            else:
                info = {}
                hf_exists = False
                definitive_http_reject = True
    except urllib.error.HTTPError as exc:
        info = {}
        definitive_http_reject = exc.code in (401, 403, 404, 410)
    except Exception:
        info = {}

    step_branches = 0
    step_verified_commits = 0
    step_status = ""
    checkpoint_url = ""
    tier = spec["tier"]
    stages = list(spec.get("stages") or [])
    ckpt_repo = spec.get("checkpointRepo")
    if ckpt_repo or tier == "step":
        proof = verify_checkpoint_repo(
            ckpt_repo or mid, org, step_cache, step_budget, now_ts,
            min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock,
        )
        step_status = str(proof.get("status") or "")
        if proof.get("verified"):
            tier = "step"
            step_branches = _safe_int(proof.get("candidateStepCommits"))
            step_verified_commits = _safe_int(proof.get("verifiedStepCommits"))
            checkpoint_url = proof.get("checkpointUrl") or ""
        else:
            # Unified fail-closed downgrade: never claim 'step' or keep misleading step annotations without verified checkpoint commits!
            tier = "stage"
            step_branches = 0
            step_verified_commits = 0
            checkpoint_url = ""
            stages = _strip_step_stage_annotations(stages)

    disp_lic, m_access, lic_verified, research_ow = classify_model_license_access(info)
    is_private = bool(info.get("private") or info.get("disabled"))
    if lic_verified or research_ow:
        lic = disp_lic
    elif info.get("gated") or is_private:
        lic = "需申请授权"
    else:
        # Never fabricate OSI licenses from hand-written licenseFallback when HF reports license:other or missing!
        card_lic_name = str((info.get("cardData") or {}).get("license_name") or "").strip()
        raw_tags = [t.strip().split(":", 1)[1].strip() for t in (info.get("tags") or []) if isinstance(t, str) and t.strip().lower().startswith("license:") and t.strip().lower() != "license:other"]
        lic = raw_tags[0] if raw_tags else (card_lic_name if card_lic_name and card_lic_name.lower() != "other" else "未核验")
    public_verified = bool(hf_exists and not is_private and (lic_verified or research_ow))
    weight_verified = has_full_checkpoint_weight_evidence(info)
    has_disq_file, bm_rels = inspect_model_manifest(info)
    bad_rel = any(r in ("merge", "quantized", "adapter") for r in bm_rels)
    # Unified provenance check shared identically with auto-discovery (normalized tags + cardData.base_model, zero bypasses!)
    provenance_verified = bool(public_verified and not _has_hard_rejected_tag(info) and not has_disq_file and not bad_rel and not _has_cross_org_base_model(info, org))
    all_ok = bool(public_verified and (lic_verified or research_ow) and weight_verified and provenance_verified)
    definitive_reject = bool(definitive_http_reject or (hf_exists and not all_ok))

    param_b = extract_param_b(info, spec.get("params", ""), mid)
    params_display = spec["params"]
    if param_b is not None and not re.search(r"\d+(?:\.\d+)?\s*[bBmMtT]", params_display.split("·", 1)[0]):
        p_lbl = format_param_b(param_b)
        if "MoE" in params_display:
            extra = params_display.split("·", 1)[1].strip() if "·" in params_display else ""
            params_display = f"{p_lbl} MoE" + (f" · {extra}" if extra else "")
        else:
            params_display = p_lbl

    created = str(info.get("createdAt") or "")[:10]
    modified = str(info.get("lastModified") or "")[:10]
    arena = match_arena(spec, arena_rows)
    card_ds = (info.get("cardData") or {}).get("datasets")
    linked_ds = []
    if isinstance(card_ds, str) and "/" in card_ds:
        linked_ds.append(card_ds.strip())
    elif isinstance(card_ds, list):
        for item in card_ds:
            if isinstance(item, str) and "/" in item:
                linked_ds.append(item.strip())
    return {
        "id": mid,
        "slug": "m-" + norm_key(mid)[:28],
        "name": spec["name"],
        "org": spec["org"],
        "tier": tier,
        "params": params_display,
        "paramB": param_b,
        "sizeBucket": classify_size_bucket(param_b),
        "stages": stages,
        "releaseDate": created or modified or "2026-01-01",
        "license": lic,
        "access": m_access if (lic_verified or research_ow) else "rejected",
        "licenseVerified": bool(public_verified and lic_verified),
        "researchOpenWeight": bool(public_verified and research_ow),
        "weightVerified": bool(weight_verified),
        "provenanceVerified": bool(provenance_verified),
        "definitiveReject": bool(definitive_reject),
        "likes": _safe_int(info.get("likes")),
        "downloads": _safe_int(info.get("downloads")),
        "stepBranches": step_branches,
        "stepVerifiedCommits": step_verified_commits,
        "stepStatus": step_status,
        "hfUrl": f"https://huggingface.co/{mid}",
        "hfVerified": public_verified,
        "checkpointUrl": checkpoint_url,
        "reportUrl": safe_url(spec["reportUrl"]) or f"https://huggingface.co/{mid}",
        "reportLabel": spec["reportLabel"],
        "arenaElo": arena["elo"] if arena else None,
        "arenaRank": arena["rank"] if arena else None,
        "arenaModel": arena["modelName"] if arena else "",
        "cardDatasets": linked_ds[:4],
    }


QUALIFYING_LICENSES = {
    "apache-2.0", "mit", "bsd-3-clause", "bsd-3-clause-clear", "bsd-2-clause",
    "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "odc-by", "mpl-2.0",
    "lgpl-3.0", "gpl-3.0", "openmdw-1.1", "cdla-permissive-2.0", "isc",
}

ALLOWED_OPEN_LICENSES_LOWER = {
    ("apache 2.0" if x == "apache-2.0" else ("mit" if x == "mit" else x))
    for x in QUALIFYING_LICENSES
}

RESEARCH_OPEN_WEIGHT_ORGS = {
    "facebook", "meta-llama", "google", "amd", "apple", "nvidia",
    "mistralai", "CohereLabs", "ai21labs", "LGAI-EXAONE", "microsoft",
}

RECOGNIZED_RESEARCH_LICENSES = {
    "fair-noncommercial-research-license": "FAIR 非商用研究",
    "llama3": "Llama 协议",
    "llama3.1": "Llama 协议",
    "llama3.2": "Llama 协议",
    "llama3.3": "Llama 协议",
    "llama4": "Llama 协议",
    "gemma": "Gemma 协议",
    "nvidia-open-model-license": "NVIDIA 开放模型协议",
    "mistral-research": "Mistral 研究协议",
    "mrl": "Mistral 研究协议",
    "cc-by-nc-4.0": "CC BY-NC 4.0",
    "cc-by-nc-sa-4.0": "CC BY-NC 4.0",
}

RECOGNIZED_OTHER_LICENSE_NAMES = {
    "amd-instella": "AMD 研究协议",
    "instella": "AMD 研究协议",
    "fair-research": "FAIR 非商用研究",
    "fair-noncommercial-research-license": "FAIR 非商用研究",
}

ALLOWED_RESEARCH_LICENSES = set(RECOGNIZED_RESEARCH_LICENSES.values()) | set(RECOGNIZED_OTHER_LICENSE_NAMES.values())
ALLOWED_GATED_LICENSES_LOWER = {
    f"{lbl} · 需申请".lower()
    for lbl in (ALLOWED_OPEN_LICENSES_LOWER | {x.lower() for x in ALLOWED_RESEARCH_LICENSES})
}


def classify_model_license_access(info):
    """Unified single-source model license & access classifier (v3.6-r4).
    Always derives canonical org from verified info['id'] and separates license from gating.
    Returns (display_license, access_state, is_permissive_open, is_recognized_research):
      - ('Apache 2.0', 'open', True, False) for non-gated permissive open licenses
      - ('Apache 2.0 · 需申请', 'gated', False, True) for gated permissive models from RESEARCH_OPEN_WEIGHT_ORGS
      - ('FAIR 非商用研究 · 需申请', 'gated', False, True) / ('Gemma 协议', 'research', False, True) for recognized first-party lab research licenses
      - ('', 'rejected', False, False) for missing, malformed, conflicting, bare license:other, or non-allowlisted restricted repos."""
    if not isinstance(info, dict) or not info.get("id") or "/" not in str(info.get("id")):
        return "", "rejected", False, False
    if info.get("private") or info.get("disabled"):
        return "", "rejected", False, False

    mid = str(info["id"]).strip()
    canonical_org = mid.split("/", 1)[0]
    gated = bool(info.get("gated"))
    tags = info.get("tags") if isinstance(info.get("tags"), list) else []
    tag_lics = []
    for t in tags:
        if not isinstance(t, str):
            continue
        t_clean = t.strip()
        if t_clean.lower().startswith("license:"):
            tag_lics.append(t_clean.split(":", 1)[1].strip())
    if not tag_lics:
        return "", "rejected", False, False

    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    card_lics, cd_bad = _parse_card_license_field(card.get("license"))
    card_lic_names, ln_bad = _parse_card_license_field(card.get("license_name"))
    if cd_bad or ln_bad:
        return "", "rejected", False, False

    all_raw = tag_lics + card_lics + card_lic_names
    all_low = [v.lower() for v in all_raw]
    tag_lows = [v.lower() for v in tag_lics]
    card_lows = [v.lower() for v in card_lics]
    ln_lows = [v.lower() for v in card_lic_names]
    tag_set = set(tag_lows)

    # Case 1: Strict permissive open license (EVERY declared value in QUALIFYING_LICENSES AND mutually consistent!)
    if all(v in QUALIFYING_LICENSES for v in all_low):
        if len(tag_set) != 1:
            return "", "rejected", False, False
        if card_lows and set(card_lows) != tag_set:
            return "", "rejected", False, False
        if ln_lows and set(ln_lows) != tag_set:
            return "", "rejected", False, False
        first_disp = all_raw[0]
        f_low = first_disp.lower()
        display = "Apache 2.0" if f_low == "apache-2.0" else ("MIT" if f_low == "mit" else first_disp)
        if not gated:
            return display, "open", True, False
        if canonical_org in RESEARCH_OPEN_WEIGHT_ORGS and not _has_cross_org_base_model(info, canonical_org):
            return f"{display} · 需申请", "gated", False, True
        return "", "rejected", False, False

    # Case 2: Recognized first-party major-lab research/community license (NO bare license:other!)
    if canonical_org not in RESEARCH_OPEN_WEIGHT_ORGS or _has_cross_org_base_model(info, canonical_org):
        return "", "rejected", False, False

    primary_vals = tag_lows + card_lows
    has_other = any(v == "other" for v in primary_vals)
    resolved_labels = set()
    if has_other:
        # When 'other' is declared, ALL primary declarations must be 'other', and cardData.license_name
        # MUST be non-empty, single-valued (exact normalized identity agreement!), and strictly within RECOGNIZED_OTHER_LICENSE_NAMES!
        if any(v != "other" for v in primary_vals) or not ln_lows or len(set(ln_lows)) != 1:
            return "", "rejected", False, False
        for ln in ln_lows:
            if ln in RECOGNIZED_OTHER_LICENSE_NAMES:
                resolved_labels.add(RECOGNIZED_OTHER_LICENSE_NAMES[ln])
            else:
                return "", "rejected", False, False
    else:
        # Check exact license identity agreement BEFORE mapping to Chinese display labels!
        # Rejects e.g. llama3.1 vs llama3.2 and cc-by-nc-4.0 vs cc-by-nc-sa-4.0!
        if len(tag_set) != 1:
            return "", "rejected", False, False
        if card_lows and set(card_lows) != tag_set:
            return "", "rejected", False, False
        if ln_lows and set(ln_lows) != tag_set:
            return "", "rejected", False, False
        for v in primary_vals:
            if v in RECOGNIZED_RESEARCH_LICENSES:
                resolved_labels.add(RECOGNIZED_RESEARCH_LICENSES[v])
            else:
                return "", "rejected", False, False
    if len(resolved_labels) != 1:
        return "", "rejected", False, False
    label = next(iter(resolved_labels))
    if gated:
        return f"{label} · 需申请", "gated", False, True
    return label, "research", False, True


def _parse_card_license_field(val):
    """Parse cardData.license or cardData.license_name strictly.
    Explicit empty/whitespace string or empty list is malformed (only None / key absent is neutral).
    Returns (list_of_normalized_strings, is_malformed)."""
    if val is None:
        return [], False
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return [], True
        return [s], False
    if isinstance(val, list):
        if not val:
            return [], True
        out = []
        for item in val:
            if not isinstance(item, str) or not item.strip():
                return [], True
            out.append(item.strip())
        return out, False
    return [], True


def extract_verified_license(info):
    """Return (display_license, is_verified_open) strictly from public non-gated HF metadata.
    Full-set, order-independent exact allowlist check across ALL license:* tags AND cardData.license / cardData.license_name.
    Requires >=1 license:* tag; rejects malformed elements, custom license_name overrides, mixed restrictive tags, or conflicts."""
    if not isinstance(info, dict) or not info.get("id"):
        return "", False
    if info.get("private") or info.get("gated"):
        return "需申请授权", False
    tags = info.get("tags") if isinstance(info.get("tags"), list) else []
    tag_lics = []
    for t in tags:
        if not isinstance(t, str):
            continue
        t_clean = t.strip()
        if t_clean.lower().startswith("license:"):
            tag_lics.append(t_clean.split(":", 1)[1].strip())
    # Spec §2.1: MUST have at least one license:* tag (never trust cardData alone when tags has no license:*)
    if not tag_lics:
        return "", False

    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    card_lics, cd_bad = _parse_card_license_field(card.get("license"))
    card_lic_names, ln_bad = _parse_card_license_field(card.get("license_name"))

    all_raw = tag_lics + card_lics + card_lic_names
    first_disp = next((x for x in all_raw if x.lower() not in ("other", "unknown")), all_raw[0])
    f_low = first_disp.lower()
    display = "Apache 2.0" if f_low == "apache-2.0" else ("MIT" if f_low == "mit" else first_disp)

    if cd_bad or ln_bad:
        return ("" if f_low in ("other", "unknown") else display), False

    # EVERY declared value (license:* tags, cardData.license, AND cardData.license_name) MUST be in exact QUALIFYING_LICENSES
    for val in all_raw:
        low = val.lower()
        if not low or low in ("other", "unknown") or "-nc" in low or "-nd" in low or low not in QUALIFYING_LICENSES:
            return ("" if f_low in ("other", "unknown") else display), False

    tag_set = {x.lower() for x in tag_lics}
    if len(tag_set) != 1:
        return display, False
    if card_lics and {x.lower() for x in card_lics} != tag_set:
        return display, False
    if card_lic_names and {x.lower() for x in card_lic_names} != tag_set:
        return display, False

    return display, True


# Ordered transparent step-level suite nominations (strictly first-claim in seeded step-verification & linked-dataset pools;
# EVERY repo is still live-verified through the exact same license, weight, and checkpoint commit gates!)
TRANSPARENT_SUITE_SEEDS = [
    {
        "baseId": "domyn/Domyn-Edge-Base",
        "checkpointRepo": "domyn/Domyn-Edge-Base-checkpoints",
        "companionId": "domyn/Domyn-Edge-SFT",
        "org": "domyn",
    },
]

TRACKED_MODEL_ORGS = (
    "IFM", "Nanbeige", "allenai", "Qwen", "deepseek-ai", "moonshotai", "zai-org",
    "XiaomiMiMo", "MiniMaxAI", "stepfun-ai", "nvidia", "google", "mistralai",
    "tencent", "openbmb", "ByteDance-Seed", "internlm", "inclusionAI",
    "meituan-longcat", "thinkingmachines", "PrimeIntellect", "HuggingFaceTB",
    "HuggingFaceH4", "HuggingFaceSwarms", "openai",
    "swiss-ai", "marin-community", "EleutherAI", "NousResearch", "ibm-granite",
    "LiquidAI", "meta-llama", "facebook", "amd", "apple", "CohereLabs", "BAAI",
    "common-pile", "yulan-team", "microsoft", "tiiuae", "LGAI-EXAONE", "01-ai",
    "Arcee-AI", "Aleph-Alpha", "InternScience", "Kwaipilot", "RedNote-Hilab",
    "Skywork", "SenseTime", "Shanghai_AI_Laboratory", "Alibaba-NLP", "ServiceNow-AI",
    "Snowflake", "Zyphra", "RekaAI", "ai21labs", "PleIAs", "EssentialAI", "THUDM",
    "domyn", "reflection", "trillionlabs", "ai-sage", "OpenLLM-France",
    "OpenCoder-LLM", "SakanaAI", "sarvamai", "taobao-mnn", "BytedTsinghua-SIA",
    "WeiboAI", "open-r1", "PRIME-RL", "hkust-nlp", "TIGER-Lab",
)

# Multi-modality-heavy labs that receive a dedicated cached text-generation lane alongside unfiltered likes
MULTIMODAL_HEAVY_ORGS = (
    "microsoft", "nvidia", "google", "facebook", "openbmb", "Qwen",
    "allenai", "apple", "amd", "tencent", "ByteDance-Seed", "ibm-granite", "BAAI",
)

# Explicit allowlist of vetted research labs permitted cross-org open RL/post-training fine-tunes
# (NEVER waives merges, quantizations, adapters, empty repos, missing v2 manifest evidence, or unverified parent licenses!)
TRUSTED_POSTTRAIN_ORGS = {
    "PrimeIntellect", "allenai", "agentica-org", "open-thoughts",
    "simplescaling", "HuggingFaceH4", "HuggingFaceTB", "NousResearch",
    "nvidia", "BytedTsinghua-SIA", "WeiboAI", "open-r1", "PRIME-RL",
    "Skywork", "hkust-nlp", "TIGER-Lab", "ServiceNow-AI",
}

# Exact canonical IDs of audited non-gated permissive base models (NO org prefixes! Explicitly excludes Qwen/Qwen2.5-3B-Instruct, Gemma, Llama, MobileLLM)
REVIEWED_PERMISSIVE_PARENT_IDS = {
    "huggingfacetb/smollm3-3b-base",
    "deepseek-ai/deepseek-r1-distill-qwen-1.5b",
    "deepseek-ai/deepseek-r1-distill-qwen-7b",
    "deepseek-ai/deepseek-r1-distill-qwen-14b",
    "deepseek-ai/deepseek-r1-distill-qwen-32b",
    "qwen/qwen2.5-math-1.5b",
    "qwen/qwen2.5-math-7b",
    "qwen/qwen2.5-7b",
    "qwen/qwen2.5-7b-instruct",
    "qwen/qwen2.5-14b",
    "qwen/qwen2.5-32b",
    "qwen/qwen3-0.6b",
    "qwen/qwen3-1.7b",
    "qwen/qwen3-4b",
    "qwen/qwen3-8b",
    "qwen/qwen3-14b",
    "qwen/qwen3-32b",
    "allenai/olmo-2-0425-1b",
    "allenai/olmo-2-1124-7b",
    "allenai/olmo-2-1124-13b",
    "openbmb/minicpm5-2b-base",
    "microsoft/phi-4-mini-instruct",
}

# Reviewed exact (repo_id_lower -> expected_parent_lower) research post-training milestones
REVIEWED_POSTTRAIN_RELEASES = {
    "bytedtsinghua-sia/open-mopd-smollm3-3b-final": "huggingfacetb/smollm3-3b-base",
    "bytedtsinghua-sia/open-mopd-smollm3-3b-mixsft": "huggingfacetb/smollm3-3b-base",
    "agentica-org/deepscaler-1.5b-preview": "deepseek-ai/deepseek-r1-distill-qwen-1.5b",
    "weiboai/vibethinker-1.5b": "qwen/qwen2.5-math-1.5b",
    "nvidia/openmath-nemotron-1.5b": "qwen/qwen2.5-math-1.5b",
}


def has_verified_permissive_parents(m, parent_lookup=None):
    """Affirmatively verify EVERY declared base_model has verified permissive non-gated license metadata
    or matches an audited exact ID in REVIEWED_PERMISSIVE_PARENT_IDS. Never trusts org prefixes."""
    bases = _extract_declared_base_models(m)
    if not bases:
        return True
    lookup = parent_lookup if isinstance(parent_lookup, dict) else {}
    for b in bases:
        b_low = b.strip().lower()
        if not b_low or "/" not in b_low:
            return False
        if b_low in REVIEWED_PERMISSIVE_PARENT_IDS:
            continue
        p_info = lookup.get(b_low)
        if isinstance(p_info, dict):
            _, p_open = extract_verified_license(p_info)
            if p_open:
                continue
        return False
    return True

COMPANION_EXCLUDE_RE = re.compile(r"\bteacher[-_]", re.I)

MODEL_EXCLUDE_RE = re.compile(
    r"(gguf|awq|gptq|exl2|nvfp4|fp8|mxfp4|int4|int8|mlx|bnb|abliterated|obliterat\w*|uncensored|heretic|quant|"
    r"mergekit|frankenmerge|finetune-?test|"
    r"litert|onnx|svg|tts|voice|whisper|flux|sdxl|lora|adapter|^swift-|dflash|eagle|draft|"
    r"embed|rerank|ocr|docling|video|image|audio|speech|guard|shield|reward-model|transcribe|-uno\b|"
    r"classifier|judge|verifier|prm\b|orm\b|tokenizer|eval|benchmark|probe|medgemma|shieldgemma|"
    r"cellgemma|translate|translator|-mt\d|caption|omni-audio|asr\b|codet5|vla\b|embodied|robot)",
    re.I,
)


def _has_hard_rejected_tag(m):
    """Check normalized (stripped, lowercased) HF tags for merge/quant/adapter/LoRA/mergekit markers."""
    tags = m.get("tags") if isinstance(m.get("tags"), list) else []
    for t in tags:
        if not isinstance(t, str):
            continue
        tl = t.strip().lower()
        if tl.startswith(("base_model:merge:", "base_model:quantized:", "base_model:adapter:")) or tl in (
            "gguf", "awq", "gptq", "peft", "lora", "mergekit"
        ):
            return True
    return False


def _extract_declared_base_models(m):
    """Extract all declared base_model repo IDs across BOTH normalized tags and cardData.base_model."""
    bases = []
    tags = m.get("tags") if isinstance(m.get("tags"), list) else []
    for t in tags:
        if not isinstance(t, str):
            continue
        t_clean = t.strip()
        low = t_clean.lower()
        if low.startswith(("base_model:finetune:", "base_model:merge:", "base_model:adapter:", "base_model:quantized:")):
            parts = t_clean.split(":", 2)
            if len(parts) == 3 and parts[2].strip():
                bases.append(parts[2].strip())
        elif low.startswith("base_model:") and low.count(":") == 1:
            b = t_clean.split(":", 1)[1].strip()
            if b:
                bases.append(b)
    card = m.get("cardData") if isinstance(m.get("cardData"), dict) else {}
    cb = card.get("base_model")
    if isinstance(cb, str) and cb.strip():
        bases.append(cb.strip())
    elif isinstance(cb, list):
        for item in cb:
            if isinstance(item, str) and item.strip():
                bases.append(item.strip())
    return bases


def _has_cross_org_base_model(m, org):
    org_low = str(org or "").strip().lower()
    for b in _extract_declared_base_models(m):
        if "/" in b and b.split("/", 1)[0].strip().lower() != org_low:
            return True
    return False


def is_official_step_companion(m, verified_base_id):
    """Verify m is an official same-org SFT/Instruct companion of a verified step-level base model (excludes Teacher-*)."""
    mid = str(m.get("id") or "")
    if "/" not in mid or "/" not in str(verified_base_id or ""):
        return False
    org, short = mid.split("/", 1)
    b_org, b_short = verified_base_id.split("/", 1)
    if org.lower() != b_org.lower():
        return False
    if COMPANION_EXCLUDE_RE.search(short):
        return False
    base_stem = re.sub(r"[-_](?:base|pt|pretrain)$", "", b_short, flags=re.I)
    if not base_stem:
        return False
    if not re.fullmatch(re.escape(base_stem) + r"[-_](?:sft|instruct|chat|it)", short, re.I):
        return False
    declared = {b.lower() for b in _extract_declared_base_models(m)}
    return verified_base_id.lower() in declared


def admit_discovered_model(
    m, seen_lower, official_orgs, trusted_posttrain_orgs, org_counts,
    recent_cutoff, year_cutoff="2026-01-01", min_cutoff="2025-01-01",
    max_per_org=MAX_AUTO_MODELS_PER_ORG, verified_step=False,
    companion_of_verified_step=False, arena_matched=False, check_org_cap=True,
    parent_lookup=None, paper_confirmed=False,
):
    """Strict layered admission check for auto-discovered models (v3.6-r4).
    Order: (1) Tier-0 Hard rejects (NEVER waived by likes, downloads, org, stepBranches, or Arena)
           -> (2) Unified license & access classification (open vs recognized first-party research/gated)
           -> (3) Cross-org provenance (v2 manifest evidence + exact verified permissive parents)
           -> (4) Multi-signal thresholds & optional org diversity cap."""
    mid = m.get("id", "")
    if not mid or mid.lower() in seen_lower or "/" not in mid:
        return False, "duplicate_or_bad_id"
    org, short = mid.split("/", 1)
    # 1. Hard rejects (NEVER waived by likes, downloads, org, stepBranches, or Arena)
    if m.get("pipeline_tag") not in ("text-generation", "image-text-to-text", "any-to-any"):
        return False, "bad_pipeline"
    if MODEL_EXCLUDE_RE.search(short):
        return False, "excluded_name"
    if _has_hard_rejected_tag(m):
        return False, "hard_rejected_tag"
    has_disq_file, bm_rels = inspect_model_manifest(m)
    if any(r in ("merge", "quantized", "adapter") for r in bm_rels):
        return False, "hard_rejected_tag"
    # Unified license & access classification (separates license from gating; canonical org derived from mid)
    _, access_state, is_open, is_research = classify_model_license_access(m)
    if not (is_open or is_research):
        return False, "unverified_license"
    # Require full-checkpoint weight evidence (>= 100 MB or >= 50M params; rejects 2 MB fakes, empty, 0-byte, sizeless repos)
    if not has_full_checkpoint_weight_evidence(m) or extract_param_b(m, "", mid) is None:
        return False, "missing_weight_evidence"
    if has_disq_file:
        return False, "disqualifying_file"

    # 2. Cross-org derivative provenance check across BOTH tags and cardData.base_model
    is_cross_org = _has_cross_org_base_model(m, org)
    mid_low = mid.lower()
    is_reviewed_release = mid_low in REVIEWED_POSTTRAIN_RELEASES
    if is_cross_org:
        # Cross-org models MUST be strict non-gated open licenses, MUST belong to a vetted route,
        # MUST carry v2 authoritative manifest evidence (never list-only rows!),
        # AND EVERY declared parent MUST be affirmatively verified permissive!
        if not is_open:
            return False, "third_party_finetune"
        if not (is_reviewed_release or org in trusted_posttrain_orgs or paper_confirmed):
            return False, "third_party_finetune"
        if not (m.get("_authoritative") and int(m.get("evidenceVersion") or 0) >= DETAIL_EVIDENCE_VERSION):
            return False, "missing_v2_evidence"
        # Reject malformed siblings directly if present on an incoming dict (e.g. siblings=1, [None], ["adapter_config.json"], [{"rfilename": ""}])
        if "siblings" in m and m["siblings"] is not None:
            sibs_m = m["siblings"]
            if not isinstance(sibs_m, list) or any(
                not isinstance(s, dict)
                or not isinstance(s.get("rfilename") if s.get("rfilename") is not None else s.get("path"), str)
                or not str(s.get("rfilename") if s.get("rfilename") is not None else s.get("path")).strip()
                for s in sibs_m
            ):
                return False, "missing_v2_evidence"
        if not has_verified_permissive_parents(m, parent_lookup=parent_lookup):
            return False, "unverified_parent_license"
        if is_reviewed_release:
            expected_base = REVIEWED_POSTTRAIN_RELEASES[mid_low]
            declared_low = {b.strip().lower() for b in _extract_declared_base_models(m)}
            if expected_base not in declared_low:
                return False, "parent_mismatch"

    # 3. Recency & multi-signal admission thresholds
    likes = _safe_int(m.get("likes"))
    downloads = _safe_int(m.get("downloads"))
    created = str(m.get("createdAt") or m.get("lastModified") or "")[:10]
    if created < min_cutoff:
        return False, "too_old"

    if verified_step or companion_of_verified_step or is_reviewed_release or paper_confirmed:
        pass
    else:
        is_tracked = org in official_orgs or org in trusted_posttrain_orgs
        if is_tracked:
            if created >= recent_cutoff:
                if not (likes >= 15 or (likes >= 5 and downloads >= 2_000)):
                    return False, "low_signal_recent"
            elif created >= year_cutoff:
                if not (likes >= 45 or (likes >= 10 and downloads >= 5_000) or (access_state == "gated" and likes >= 20)):
                    return False, "low_signal_year"
            else:
                if not (likes >= 150 or (likes >= 25 and downloads >= 25_000)):
                    return False, "low_signal_old"
        else:
            # Emerging non-tracked labs: original weights (no cross-org finetune), >= 2026
            if created < year_cutoff or not (
                likes >= 100
                or (likes >= 25 and downloads >= 15_000)
                or (arena_matched and likes >= 20)
            ):
                return False, "below_untracked_bar"

    if check_org_cap and org_counts.get(org.lower(), 0) >= max_per_org:
        return False, "org_diversity_cap"
    return True, "ok"


def _infer_model_stages(short_name, tier):
    if tier == "step":
        return ["Pretrain(步长)"]
    low = short_name.lower()
    stages = []
    if re.search(r"\bbase\b|-pt\b|pretrain", low):
        stages.append("Base")
    if re.search(r"think|reason|r1\b|qwq", low):
        stages.append("Think/RL")
    elif re.search(r"-rl\b|rlvr|dpo|grpo|evolve", low):
        stages.append("RL")
    elif re.search(r"instruct|-it\b|chat|flash|pro\b", low):
        stages.append("Instruct")
    elif re.search(r"[-_]sft\b", low):
        stages.append("SFT")
    return stages[:2] if stages else ["Open Weights"]


def _merge_raw_model(existing, incoming):
    """Merge duplicate raw HF model dicts by canonical ID.
    Authoritative detail payloads (_authoritative=True) always take precedence so rejection evidence
    (private, gated, license:other, cardData.base_model, 0-byte weights) overrides cached/list positives."""
    if existing is None:
        return dict(incoming)
    ex_auth = bool(existing.get("_authoritative"))
    in_auth = bool(incoming.get("_authoritative"))
    if in_auth and not ex_auth:
        primary, secondary = incoming, existing
    elif ex_auth and not in_auth:
        primary, secondary = existing, incoming
    else:
        ex_score = (bool(existing.get("cardData")), bool(existing.get("safetensors")), "downloads" in existing, _safe_int(existing.get("likes")))
        in_score = (bool(incoming.get("cardData")), bool(incoming.get("safetensors")), "downloads" in incoming, _safe_int(incoming.get("likes")))
        primary, secondary = (incoming, existing) if in_score >= ex_score else (existing, incoming)

    merged = dict(primary)
    # Never let a non-authoritative secondary overwrite authoritative provenance/access/weight fields!
    if not merged.get("_authoritative"):
        for k in ("cardData", "safetensors", "siblings", "pipeline_tag", "createdAt", "lastModified"):
            if not merged.get(k) and secondary.get(k):
                merged[k] = secondary[k]
        if "downloads" not in merged and "downloads" in secondary:
            merged["downloads"] = secondary["downloads"]
        if _safe_int(secondary.get("likes")) > _safe_int(merged.get("likes")):
            merged["likes"] = secondary["likes"]
    return merged


def _fetch_authoritative_model_detail(
    mid, detail_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=None, http_budget=None,
    require_v2=False,
):
    """Fetch /api/models/{mid}?blobs=true with 24h status-aware caching (v3.6-r4).
    - Separates 'private' (401/403/private/disabled) from 'ok' (public metadata, EVEN WHEN gated!).
    - Verifies Hub response info['id'] matches requested mid case-insensitively.
    - Scans complete siblings & cardData.base_model_relation BEFORE compacting and stores evidenceVersion=2.
    - Charges EVERY live HTTP attempt BEFORE dispatch regardless of outcome."""
    ck = "m:" + mid.lower()
    req_org = mid.split("/", 1)[0] if "/" in mid else ""
    if isinstance(detail_cache, dict):
        if cache_lock:
            with cache_lock:
                ent = detail_cache.get(ck)
        else:
            ent = detail_cache.get(ck)
        if (
            isinstance(ent, dict)
            and ent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and ent.get("status") in ("ok", "not_found", "private", "private_or_gated")
            and (now_ts - float(ent.get("ts") or 0)) < 86400.0
        ):
            st = ent["status"]
            if st == "ok" and isinstance(ent.get("data"), dict):
                data_d = ent["data"]
                if (not require_v2) or int(data_d.get("evidenceVersion") or 0) >= DETAIL_EVIDENCE_VERSION:
                    return {**data_d, "_authoritative": True}, "ok"
            elif st in ("not_found", "private"):
                return None, st
            elif st == "private_or_gated" and req_org not in RESEARCH_OPEN_WEIGHT_ORGS:
                # Non-research orgs retain 24h negative cache; allowlisted research labs migrate lazily
                return None, "private_or_gated"

    if SCHEDULER.phase_remaining(min_remaining) < 2.5:
        return None, "budget_skipped"

    if isinstance(http_budget, dict):
        if cache_lock:
            with cache_lock:
                if http_budget.get("used", 0) >= http_budget.get("limit", 999):
                    return None, "budget_skipped"
                http_budget["used"] = http_budget.get("used", 0) + 1
        else:
            if http_budget.get("used", 0) >= http_budget.get("limit", 999):
                return None, "budget_skipped"
            http_budget["used"] = http_budget.get("used", 0) + 1

    try:
        with SCHEDULER.active_subcap(http_budget, cache_lock):
            info = fetch_json(
                f"https://huggingface.co/api/models/{mid}?blobs=true",
                timeout=8, min_remaining=min_remaining, optional=True,
            )
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            status = "not_found"
        elif exc.code in (401, 403):
            status = "private"
        else:
            return None, "transient_err"
        if isinstance(detail_cache, dict):
            entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": status}
            if cache_lock:
                with cache_lock:
                    detail_cache[ck] = entry
            else:
                detail_cache[ck] = entry
        return None, status
    except RateLimitPausedError:
        return None, "rate_limited"
    except Exception:
        return None, "transient_err"

    if not isinstance(info, dict) or not info.get("id"):
        return None, "transient_err"
    # Verify Hub response ID matches requested repo ID (reject mismatched/redirected repos)
    if str(info.get("id") or "").strip().lower() != str(mid).strip().lower():
        return None, "not_found"
    if info.get("private") or info.get("disabled"):
        if isinstance(detail_cache, dict):
            entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "private"}
            if cache_lock:
                with cache_lock:
                    detail_cache[ck] = entry
            else:
                detail_cache[ck] = entry
        return {**info, "_authoritative": True}, "private"

    # Scan COMPLETE siblings manifest & cardData.base_model_relation BEFORE compacting!
    # ONLY stamp evidenceVersion=2 when the Hub response actually included a well-formed non-empty list of file dicts!
    has_complete_siblings = _is_valid_siblings_manifest(info.get("siblings"))
    has_disq_file, bm_rels = inspect_model_manifest(info)
    gated_raw = info.get("gated")
    siblings_list = info.get("siblings") if isinstance(info.get("siblings"), list) else []
    compact = {
        "id": info.get("id"),
        "evidenceVersion": DETAIL_EVIDENCE_VERSION if has_complete_siblings else 1,
        "pipeline_tag": info.get("pipeline_tag"),
        "tags": info.get("tags") if isinstance(info.get("tags"), list) else [],
        "likes": _safe_int(info.get("likes")),
        "downloads": _safe_int(info.get("downloads")),
        "createdAt": info.get("createdAt"),
        "lastModified": info.get("lastModified"),
        "gated": bool(gated_raw),
        "gatedMode": str(gated_raw) if isinstance(gated_raw, str) else ("gated" if gated_raw else ""),
        "private": False,
        "hasDisqualifyingFile": bool(has_disq_file),
        "baseModelRelation": bm_rels,
        "safetensors": info.get("safetensors") if isinstance(info.get("safetensors"), dict) else None,
        "cardData": {
            k: v for k, v in (info.get("cardData") or {}).items()
            if k in ("license", "license_name", "base_model", "base_model_relation", "datasets", "pipeline_tag")
        } if isinstance(info.get("cardData"), dict) else {},
        "siblings": [
            {"rfilename": s.get("rfilename"), "size": s.get("size")}
            for s in siblings_list
            if isinstance(s, dict) and is_real_weight_filename(s.get("rfilename", "")) and _is_valid_finite_size(s.get("size"), 1)
        ][:12],
    }
    if isinstance(detail_cache, dict):
        entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "ok", "data": compact}
        if cache_lock:
            with cache_lock:
                detail_cache[ck] = entry
        else:
            detail_cache[ck] = entry
    return {**compact, "_authoritative": True}, "ok"


def _build_discovered_model(m, arena_rows, step_proof=None):
    mid = m.get("id", "")
    org, short = mid.split("/", 1)
    tags = m.get("tags") if isinstance(m.get("tags"), list) else []
    lic, m_access, is_open, is_research = classify_model_license_access(m)
    if not (is_open or is_research):
        return None
    arxiv_tags = sorted([t.replace("arxiv:", "") for t in tags if isinstance(t, str) and re.fullmatch(r"arxiv:(?:1[5-9]|2[0-9])(?:0[1-9]|1[0-2])\.\d{4,5}", t)], reverse=True)
    param_b = extract_param_b(m, "", mid)
    step_branches = 0
    step_verified_commits = 0
    step_status = str(step_proof.get("status") or "") if isinstance(step_proof, dict) else ""
    checkpoint_url = ""
    if isinstance(step_proof, dict) and step_proof.get("verified"):
        step_branches = _safe_int(step_proof.get("candidateStepCommits"))
        step_verified_commits = _safe_int(step_proof.get("verifiedStepCommits"))
        checkpoint_url = step_proof.get("checkpointUrl") or ""
    tier = "step" if step_branches >= 5 and step_verified_commits >= 2 else "stage"
    rec = {
        "id": mid,
        "slug": "m-" + norm_key(mid)[:28],
        "name": short,
        "org": org,
        "tier": tier,
        "params": format_param_b(param_b) or "LLM / VLM",
        "paramB": param_b,
        "sizeBucket": classify_size_bucket(param_b),
        "stages": _infer_model_stages(short, tier),
        "releaseDate": str(m.get("createdAt") or m.get("lastModified") or "")[:10],
        "license": lic,
        "access": m_access,
        "licenseVerified": bool(is_open),
        "researchOpenWeight": bool(is_research),
        "weightVerified": True,
        "provenanceVerified": True,
        "likes": _safe_int(m.get("likes")),
        "downloads": _safe_int(m.get("downloads")),
        "stepBranches": step_branches,
        "stepVerifiedCommits": step_verified_commits,
        "stepStatus": step_status,
        "hfUrl": f"https://huggingface.co/{mid}",
        "hfVerified": True,
        "checkpointUrl": checkpoint_url if tier == "step" else "",
        "reportUrl": f"https://arxiv.org/abs/{arxiv_tags[0]}" if arxiv_tags else f"https://huggingface.co/{mid}",
        "reportLabel": f"arXiv:{arxiv_tags[0]}" if arxiv_tags else "HF Card",
        "arenaElo": None,
        "arenaRank": None,
        "arenaModel": "",
    }
    ar = match_arena(rec, arena_rows)
    if ar:
        rec["arenaElo"] = ar["elo"]
        rec["arenaRank"] = ar["rank"]
        rec["arenaModel"] = ar["modelName"]
    return rec


def _date_desc_key(date_str):
    s = str(date_str or "")[:10]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return -int(s.replace("-", ""))
    return 0


def warm_transparent_suite_seeds(step_cache, backtrace_cache, seeded_step_budget, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=None):
    """Run TRANSPARENT_SUITE_SEEDS (domyn FIRST!) BEFORE curated fan-out so cold-cache curated quotas or 429s can NEVER starve Domyn."""
    for seed in TRANSPARENT_SUITE_SEEDS:
        base_id = seed["baseId"]
        ckpt_id = seed["checkpointRepo"]
        comp_id = seed.get("companionId")
        s_org = seed["org"]
        base_info, b_st = _fetch_authoritative_model_detail(base_id, backtrace_cache, now_ts, min_remaining=min_remaining, cache_lock=cache_lock)
        if not base_info or b_st != "ok":
            continue
        proof = verify_checkpoint_repo(ckpt_id, s_org, step_cache, seeded_step_budget, now_ts, min_remaining=min_remaining, cache_lock=cache_lock)
        if proof.get("verified") and comp_id:
            _fetch_authoritative_model_detail(comp_id, backtrace_cache, now_ts, min_remaining=min_remaining, cache_lock=cache_lock)


def discover_trending_models(
    existing_ids, arena_rows, health=None, step_cache=None,
    seeded_step_budget=None, curated_models=None, return_meta=False,
    backtrace_cache=None, rejected_ids=None, paper_model_nominations=None,
):
    """Multi-channel open model discovery (v3.6-r4):
    1. First-claim TRANSPARENT_SUITE_SEEDS (domyn first) with dedicated 12-call step verification pool
    2. Global trendingScore / likes / downloads / any-to-any + dual-lane 24h org cache (unfiltered + text-gen) + 6h rotating createdAt within 24-call model-list budget
    3. Channel B: GGUF/quant parent nomination + bounded ?blobs=true authoritative detail fetch
    4. Channel C: LMArena official-org nomination via ARENA_ORG_TO_HF_ORGS
    5. Channel D (pre-selection!): author-controlled paper-released models + reviewed cross-org / OLMo .bin ?blobs=true inside shared 8-call detail budget
    6. Canonical ID merge -> layered admission (open + recognized first-party research/gated + verified-parent cross-org) -> priority ranking -> per-org (24) & global (320) caps."""
    t0 = time.time()
    seen_existing = {x.lower() for x in existing_ids}
    official_orgs = set(TRACKED_MODEL_ORGS) | {"LLM360"}
    now_utc = datetime.now(timezone.utc)
    recent_cutoff = (now_utc - timedelta(days=30)).strftime("%Y-%m-%d")
    max_valid_date = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    year_cutoff = "2026-01-01"
    min_cutoff = "2025-01-01"
    now_ts = time.time()

    if step_cache is None:
        step_cache = load_ttl_cache(HF_STEP_SUITES_CACHE)
    if seeded_step_budget is None:
        seeded_step_budget = {"used": 0, "limit": MAX_SEEDED_STEP_HTTP}
    if backtrace_cache is None:
        backtrace_cache = load_ttl_cache(HF_BACKTRACE_CACHE)
    arena_seed_cache = load_ttl_cache(HF_ARENA_SEED_CACHE)
    cache_lock = threading.Lock()

    tel_step = {"nominated": 0, "verified": 0, "rejected": 0, "budgetSkipped": 0, "transientErrors": 0, "admitted": 0}
    tel_gguf = {"nominated": 0, "verified": 0, "rejected": 0, "budgetSkipped": 0, "transientErrors": 0, "admitted": 0}
    tel_arena = {"nominated": 0, "verified": 0, "rejected": 0, "budgetSkipped": 0, "transientErrors": 0, "admitted": 0}
    tel_paper = {"nominated": 0, "verified": 0, "rejected": 0, "budgetSkipped": 0, "transientErrors": 0, "admitted": 0}

    raw_by_id = {}
    errors = []
    verified_step_proofs = {}  # base_id.lower() -> proof dict
    verified_companions = {}   # comp_id.lower() -> base_id.lower()
    seeded_linked_ds = []      # ordered list of dataset IDs (TRANSPARENT_SUITE_SEEDS order, domyn first!)
    other_linked_ds = []
    step_orgs = set()
    # Authoritative negative set + cached authoritative HTTP-200 details (v3.6-r4: separate private from gated!)
    authoritative_rejected_ids = {str(x).lower() for x in (rejected_ids or ()) if isinstance(x, str)}
    cached_auth_models = {}
    if isinstance(backtrace_cache, dict):
        for bck, bent in backtrace_cache.items():
            if (
                isinstance(bck, str) and bck.startswith("m:")
                and isinstance(bent, dict)
                and bent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(bent.get("ts") or 0)) < 86400.0
            ):
                mk = bck[2:].lower()
                m_org_orig = (bent.get("data") or {}).get("id", mk).split("/", 1)[0] if isinstance(bent.get("data"), dict) else mk.split("/", 1)[0]
                st = bent.get("status")
                if st in ("not_found", "private"):
                    authoritative_rejected_ids.add(mk)
                elif st == "private_or_gated":
                    # Preserve negative cache for non-research orgs; allowlisted research labs re-verify lazily
                    if m_org_orig.lower() not in {o.lower() for o in RESEARCH_OPEN_WEIGHT_ORGS}:
                        authoritative_rejected_ids.add(mk)
                elif st == "ok" and isinstance(bent.get("data"), dict):
                    cached_auth_models[mk] = {**bent["data"], "_authoritative": True}

    def _add_raw(row, authoritative=False):
        if not isinstance(row, dict):
            return
        mid = row.get("id")
        if not isinstance(mid, str) or "/" not in mid:
            return
        if not authoritative:
            # Never trust spoofed _authoritative or evidenceVersion fields from list-endpoint/cache rows!
            if "_authoritative" in row or "evidenceVersion" in row:
                row = {k_r: v_r for k_r, v_r in row.items() if k_r not in ("_authoritative", "evidenceVersion")}
        k = mid.lower()
        if k in authoritative_rejected_ids and not authoritative:
            return
        base = raw_by_id.get(k)
        if base is None and k in cached_auth_models and not authoritative:
            base = cached_auth_models[k]
        raw_by_id[k] = _merge_raw_model(base, row)

    def _extract_card_datasets(info_dict, same_org):
        out_ds = []
        cd = info_dict.get("cardData") if isinstance(info_dict.get("cardData"), dict) else {}
        ds_val = cd.get("datasets")
        items = [ds_val] if isinstance(ds_val, str) else (ds_val if isinstance(ds_val, list) else [])
        for it in items:
            if isinstance(it, str) and "/" in it:
                did = it.strip()
                if did.split("/", 1)[0].lower() == same_org.lower():
                    out_ds.append(did)
        return out_ds

    # ---- PHASE A0: STRICT FIRST-CLAIM TRANSPARENT SUITE SEEDS (domyn FIRST before any other suite!) ----
    for seed in TRANSPARENT_SUITE_SEEDS:
        base_id = seed["baseId"]
        ckpt_id = seed["checkpointRepo"]
        comp_id = seed.get("companionId")
        s_org = seed["org"]
        tel_step["nominated"] += 1
        base_info, b_st = _fetch_authoritative_model_detail(base_id, backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock)
        if b_st in ("not_found", "private"):
            authoritative_rejected_ids.add(base_id.lower())
            if base_info:
                _add_raw(base_info, authoritative=True)
            tel_step["rejected"] += 1
            continue
        elif b_st == "budget_skipped":
            tel_step["budgetSkipped"] += 1
            continue
        elif b_st in ("rate_limited", "transient_err") or not base_info:
            tel_step["transientErrors"] += 1
            continue
        else:
            _add_raw(base_info, authoritative=True)

        proof = verify_checkpoint_repo(ckpt_id, s_org, step_cache, seeded_step_budget, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock)
        if proof.get("verified"):
            verified_step_proofs[base_id.lower()] = proof
            step_orgs.add(s_org)
            tel_step["verified"] += 1
            for did in _extract_card_datasets(base_info, s_org):
                if did not in seeded_linked_ds:
                    seeded_linked_ds.append(did)
            if comp_id:
                comp_info, c_st = _fetch_authoritative_model_detail(comp_id, backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock)
                if c_st in ("not_found", "private"):
                    authoritative_rejected_ids.add(comp_id.lower())
                    if comp_info:
                        _add_raw(comp_info, authoritative=True)
                elif comp_info and c_st == "ok":
                    _add_raw(comp_info, authoritative=True)
                    if is_official_step_companion(comp_info, base_id):
                        verified_companions[comp_id.lower()] = base_id.lower()
        elif proof.get("status") == "budget_skipped":
            tel_step["budgetSkipped"] += 1
        elif proof.get("status") == "transient_err":
            tel_step["transientErrors"] += 1
        else:
            tel_step["rejected"] += 1

    # ---- GLOBAL & ORG SCANS (with downloads & cardData expanded!) ----
    expand = (
        "&expand[]=createdAt&expand[]=lastModified&expand[]=likes&expand[]=downloads"
        "&expand[]=tags&expand[]=pipeline_tag&expand[]=gated&expand[]=private"
        "&expand[]=safetensors&expand[]=cardData"
    )
    global_urls = (
        (f"https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=100{expand}", False, None),
        (f"https://huggingface.co/api/models?pipeline_tag=text-generation&sort=likes&direction=-1&limit=80{expand}", False, None),
        (f"https://huggingface.co/api/models?pipeline_tag=image-text-to-text&sort=trendingScore&direction=-1&limit=40{expand}", False, None),
        (f"https://huggingface.co/api/models?pipeline_tag=any-to-any&sort=trendingScore&direction=-1&limit=40{expand}", True, None),
        (f"https://huggingface.co/api/models?pipeline_tag=text-generation&sort=downloads&direction=-1&limit=100{expand}", True, "global:textgen_downloads"),
    )
    likes_cache = load_ttl_cache(HF_MODEL_LIKES_CACHE)
    likes_cache_dirty = False
    gguf_quant_rows = []
    # Atomic list subcap covering BOTH global and per-org model list HTTP dispatches (<= MAX_MODEL_LIST_HTTP = 24)!
    model_list_budget = {"used": 0, "limit": MAX_MODEL_LIST_HTTP}

    def _charge_list_slot():
        with cache_lock:
            if model_list_budget["used"] >= model_list_budget["limit"]:
                return False
            model_list_budget["used"] += 1
            return True

    for u, is_opt, cache_key in global_urls:
        if cache_key:
            cent = likes_cache.get(cache_key)
            if (
                isinstance(cent, dict)
                and cent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(cent.get("ts") or 0)) < 86400.0
                and isinstance(cent.get("rows"), list)
            ):
                for r in cent["rows"]:
                    _add_raw(r)
                    gguf_quant_rows.append(r)
                continue
        if SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) < 2.5 or not _charge_list_slot():
            break
        try:
            with SCHEDULER.active_subcap(model_list_budget, cache_lock):
                rows_g = fetch_json(u, timeout=10, min_remaining=MODELS_MIN_REMAINING_S, optional=is_opt)
            if isinstance(rows_g, list):
                for r in rows_g:
                    _add_raw(r)
                    gguf_quant_rows.append(r)
                if cache_key:
                    likes_cache[cache_key] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_g}
                    likes_cache_dirty = True
        except Exception as exc:
            if not is_opt:
                errors.append(f"global:{exc}")

    # Load 24h cache for per-org likes (unfiltered + separate text-generation lane for multimodal-heavy labs)
    # and 6h-cached rotating createdAt refreshes, ALL sharing model_list_budget (<= MAX_MODEL_LIST_HTTP = 24)!
    scan_orgs = list(dict.fromkeys(list(TRACKED_MODEL_ORGS) + sorted(TRUSTED_POSTTRAIN_ORGS)))
    mm_heavy_set = set(MULTIMODAL_HEAVY_ORGS)

    def _org_staleness(org):
        nk = f"{org}:tgnew:v5" if org in mm_heavy_set else f"{org}:new"
        c_new = likes_cache.get(nk)
        ts_new = float(c_new.get("ts") or 0) if isinstance(c_new, dict) and c_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION else 0.0
        c_lik = likes_cache.get(org)
        has_lik = isinstance(c_lik, dict) and c_lik.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION and (now_ts - float(c_lik.get("ts") or 0)) < 86400.0
        c_tg = likes_cache.get(f"{org}:tg:v5") if org in mm_heavy_set else {"ts": now_ts}
        has_tg = (org not in mm_heavy_set) or (isinstance(c_tg, dict) and c_tg.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION and (now_ts - float(c_tg.get("ts") or 0)) < 86400.0)
        return (0 if not has_lik else (1 if not has_tg else 2), ts_new, org.lower())

    ordered_scan_orgs = sorted(scan_orgs, key=_org_staleness)

    def scan_org(org):
        nonlocal likes_cache_dirty
        out = []
        # Lane 1: Unfiltered top-by-likes (24h TTL — preserves all multimodal VLMs & tagless checkpoint repos!)
        cached = likes_cache.get(org)
        if (
            isinstance(cached, dict)
            and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(cached.get("ts") or 0)) < 86400.0
            and isinstance(cached.get("rows"), list)
        ):
            out.extend(cached["rows"])
        elif SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) > 5.0 and _charge_list_slot():
            try:
                with SCHEDULER.active_subcap(model_list_budget, cache_lock):
                    rows_l = fetch_json(
                        f"https://huggingface.co/api/models?author={quote(org)}&sort=likes&direction=-1&limit=25{expand}",
                        timeout=8, min_remaining=MODELS_MIN_REMAINING_S, optional=True,
                    )
                if isinstance(rows_l, list):
                    out.extend(rows_l)
                    with cache_lock:
                        likes_cache[org] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_l}
                        likes_cache_dirty = True
            except Exception:
                if (
                    isinstance(cached, dict)
                    and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                    and isinstance(cached.get("rows"), list)
                ):
                    out.extend(cached["rows"])
        elif (
            isinstance(cached, dict)
            and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and isinstance(cached.get("rows"), list)
        ):
            out.extend(cached["rows"])

        # Lane 2: Dedicated text-generation top-by-likes (24h TTL, keyed separately as org:tg:v5) for multimodal-heavy labs
        if org in mm_heavy_set:
            tg_key = f"{org}:tg:v5"
            cached_tg = likes_cache.get(tg_key)
            if (
                isinstance(cached_tg, dict)
                and cached_tg.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(cached_tg.get("ts") or 0)) < 86400.0
                and isinstance(cached_tg.get("rows"), list)
            ):
                out.extend(cached_tg["rows"])
            elif SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) > 5.0 and _charge_list_slot():
                try:
                    with SCHEDULER.active_subcap(model_list_budget, cache_lock):
                        rows_tg = fetch_json(
                            f"https://huggingface.co/api/models?author={quote(org)}&pipeline_tag=text-generation&sort=likes&direction=-1&limit=25{expand}",
                            timeout=8, min_remaining=MODELS_MIN_REMAINING_S, optional=True,
                        )
                    if isinstance(rows_tg, list):
                        out.extend(rows_tg)
                        with cache_lock:
                            likes_cache[tg_key] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_tg}
                            likes_cache_dirty = True
                except Exception:
                    if (
                        isinstance(cached_tg, dict)
                        and cached_tg.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                        and isinstance(cached_tg.get("rows"), list)
                    ):
                        out.extend(cached_tg["rows"])
            elif (
                isinstance(cached_tg, dict)
                and cached_tg.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and isinstance(cached_tg.get("rows"), list)
            ):
                out.extend(cached_tg["rows"])

        # Lane 3: 6h-cached rotating newest releases (for multimodal-heavy labs filter to text-generation so ASR/vision/SAM repos don't crowd out MobileLLM/MiniCPM-SFT/Phi!)
        new_key = f"{org}:tgnew:v5" if org in mm_heavy_set else f"{org}:new"
        cached_new = likes_cache.get(new_key)
        if (
            isinstance(cached_new, dict)
            and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(cached_new.get("ts") or 0)) < 6 * 3600.0
            and isinstance(cached_new.get("rows"), list)
        ):
            out.extend(cached_new["rows"])
        elif SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) > 3.0 and _charge_list_slot():
            try:
                new_url = (
                    f"https://huggingface.co/api/models?author={quote(org)}&pipeline_tag=text-generation&sort=createdAt&direction=-1&limit=40{expand}"
                    if org in mm_heavy_set
                    else f"https://huggingface.co/api/models?author={quote(org)}&sort=createdAt&direction=-1&limit=16{expand}"
                )
                with SCHEDULER.active_subcap(model_list_budget, cache_lock):
                    rows_c = fetch_json(
                        new_url,
                        timeout=8, min_remaining=MODELS_MIN_REMAINING_S, optional=True,
                    )
                if isinstance(rows_c, list):
                    out.extend(rows_c)
                    with cache_lock:
                        likes_cache[new_key] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_c}
                        likes_cache_dirty = True
            except Exception:
                if (
                    isinstance(cached_new, dict)
                    and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                    and isinstance(cached_new.get("rows"), list)
                ):
                    out.extend(cached_new["rows"])
        elif (
            isinstance(cached_new, dict)
            and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and isinstance(cached_new.get("rows"), list)
        ):
            out.extend(cached_new["rows"])
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(scan_org, ordered_scan_orgs):
            for r in res:
                _add_raw(r)

    if likes_cache_dirty:
        save_atomic_json(HF_MODEL_LIKES_CACHE, likes_cache)

    # ---- CHANNEL B: GGUF / QUANT PARENT NOMINATION + AUTHORITATIVE DETAIL RE-FETCH ----
    gguf_parents = []
    seen_gp = set()
    for qrow in gguf_quant_rows:
        if not isinstance(qrow, dict):
            continue
        if _safe_int(qrow.get("likes")) < 50 and _safe_int(qrow.get("downloads")) < 50_000:
            continue
        for t in (qrow.get("tags") if isinstance(qrow.get("tags"), list) else []):
            if isinstance(t, str) and t.lower().startswith("base_model:quantized:"):
                parent = t.split(":", 2)[2].strip()
                if "/" not in parent:
                    continue
                pk = parent.lower()
                p_short = parent.split("/", 1)[1]
                if pk in seen_gp or pk in seen_existing or pk in raw_by_id or MODEL_EXCLUDE_RE.search(p_short):
                    continue
                seen_gp.add(pk)
                gguf_parents.append(parent)
    gguf_parents.sort(key=lambda x: x.lower())
    tel_gguf["nominated"] = len(gguf_parents)
    gguf_budget = {"used": 0, "limit": MAX_GGUF_PARENT_FETCHES}
    gguf_nominated_ids = set()
    for parent in gguf_parents:
        detail, dst = _fetch_authoritative_model_detail(
            parent, backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S,
            cache_lock=cache_lock, http_budget=gguf_budget,
        )
        if dst == "budget_skipped":
            tel_gguf["budgetSkipped"] += 1
            continue
        if dst in ("transient_err", "rate_limited"):
            tel_gguf["transientErrors"] += 1
            continue
        if dst in ("not_found", "private", "private_or_gated"):
            authoritative_rejected_ids.add(parent.lower())
            if detail:
                _add_raw(detail, authoritative=True)
            tel_gguf["rejected"] += 1
            continue
        if detail and dst == "ok":
            _add_raw(detail, authoritative=True)
            gguf_nominated_ids.add(parent.lower())
            tel_gguf["verified"] += 1
        else:
            tel_gguf["rejected"] += 1

    # ---- CHANNEL C: LM-ARENA OFFICIAL-ORG NOMINATION (keyed by (mapped_hf_org, norm_name) & exact permissive license!) ----
    existing_arena_keys = set()
    for cm in (curated_models or []):
        if cm.get("arenaModel") and isinstance(cm.get("id"), str) and "/" in cm["id"]:
            existing_arena_keys.add((cm["id"].split("/", 1)[0].strip().lower(), norm_key(cm["arenaModel"])))
    for m_obj in raw_by_id.values():
        m_org_low = m_obj["id"].split("/", 1)[0].strip().lower()
        ar_hit = match_arena({"id": m_obj["id"], "name": m_obj["id"].split("/", 1)[-1]}, arena_rows)
        if ar_hit:
            existing_arena_keys.add((m_org_low, norm_key(ar_hit["modelName"])))

    arena_org_queries = []
    seen_ao = set()
    for ar in sorted(arena_rows or [], key=lambda x: (-(x.get("elo") or 0), str(x.get("modelName") or "").lower())):
        if (ar.get("elo") or 0) < 1380:
            continue
        if not is_arena_permissive_license(ar.get("license")):
            continue
        ak = norm_key(ar.get("modelName", ""))
        if not ak:
            continue
        mapped_orgs = sorted(arena_org_to_hf_orgs(ar.get("org")))
        for hf_o in mapped_orgs:
            if (hf_o, ak) in existing_arena_keys:
                continue
            if hf_o not in seen_ao:
                seen_ao.add(hf_o)
                arena_org_queries.append(hf_o)
    tel_arena["nominated"] = len(arena_org_queries)
    arena_seeded_ids = set()
    arena_budget = {"used": 0, "limit": MAX_ARENA_SEED_QUERIES}
    arena_cache_dirty = False
    for hf_o in arena_org_queries:
        cent = arena_seed_cache.get(hf_o)
        if (
            isinstance(cent, dict)
            and cent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(cent.get("ts") or 0)) < 86400.0
            and isinstance(cent.get("rows"), list)
        ):
            for r in cent["rows"]:
                _add_raw(r)
                if isinstance(r, dict) and isinstance(r.get("id"), str):
                    arena_seeded_ids.add(r["id"].lower())
            tel_arena["verified"] += 1
            continue
        if arena_budget["used"] >= arena_budget["limit"] or SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) < 3.0:
            tel_arena["budgetSkipped"] += 1
            continue
        arena_budget["used"] += 1
        try:
            with SCHEDULER.active_subcap(arena_budget):
                rows_a = fetch_json(
                    f"https://huggingface.co/api/models?author={quote(hf_o)}&sort=likes&direction=-1&limit=15{expand}",
                    timeout=8, min_remaining=MODELS_MIN_REMAINING_S, optional=True,
                )
            if isinstance(rows_a, list):
                for r in rows_a:
                    _add_raw(r)
                    if isinstance(r, dict) and isinstance(r.get("id"), str):
                        arena_seeded_ids.add(r["id"].lower())
                arena_seed_cache[hf_o] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_a}
                arena_cache_dirty = True
                tel_arena["verified"] += 1
        except Exception:
            tel_arena["transientErrors"] += 1
    if arena_cache_dirty:
        save_atomic_json(HF_ARENA_SEED_CACHE, arena_seed_cache)

    # ---- CHANNEL A1: SIBLING CHECKPOINT DISCOVERY FOR OTHER DISCOVERED/CURATED BASE MODELS ----
    # Pairs same-org <org>/<Stem>-checkpoints repos already present in raw_by_id, plus exact lookup for tracked -Base models
    ckpt_pairs = []  # (base_id, ckpt_id, org)
    seen_cp = set(verified_step_proofs.keys())
    for k, row in sorted(raw_by_id.items()):
        mid = row["id"]
        org, short = mid.split("/", 1)
        m_ck = re.match(r"^(.+?)[-_](?:intermediate[-_]?)?checkpoints?$", short, re.I)
        if m_ck:
            cand_base = f"{org}/{m_ck.group(1)}"
            if cand_base.lower() not in seen_cp and cand_base.lower() in raw_by_id:
                seen_cp.add(cand_base.lower())
                ckpt_pairs.append((cand_base, mid, org))
    # Exact sibling checkpoint check for discovered -Base models in tracked orgs (even if checkpoint repo missed top-16)
    for k, row in sorted(raw_by_id.items()):
        mid = row["id"]
        org, short = mid.split("/", 1)
        if k in seen_cp or org not in official_orgs:
            continue
        if re.search(r"(?:^|[-_])base$", short, re.I) and not MODEL_EXCLUDE_RE.search(short):
            _, ok_l = extract_verified_license(row)
            if ok_l and has_verified_weight_evidence(row):
                seen_cp.add(k)
                ckpt_pairs.append((mid, f"{mid}-checkpoints", org))

    for base_id, ckpt_id, org in ckpt_pairs:
        tel_step["nominated"] += 1
        proof = verify_checkpoint_repo(ckpt_id, org, step_cache, seeded_step_budget, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock)
        if proof.get("verified"):
            verified_step_proofs[base_id.lower()] = proof
            step_orgs.add(org)
            tel_step["verified"] += 1
            b_row = raw_by_id.get(base_id.lower())
            if b_row:
                for did in _extract_card_datasets(b_row, org):
                    if did not in seeded_linked_ds and did not in other_linked_ds:
                        other_linked_ds.append(did)
        elif proof.get("status") == "budget_skipped":
            tel_step["budgetSkipped"] += 1
        elif proof.get("status") == "transient_err":
            tel_step["transientErrors"] += 1
        else:
            tel_step["rejected"] += 1

    # Also allow already-curated stage models lacking stepBranches to pick up verified sibling checkpoint proofs
    for cm in (curated_models or []):
        ck_low = str(cm.get("id") or "").lower()
        if cm.get("tier") != "step" and ck_low in verified_step_proofs:
            pr = verified_step_proofs[ck_low]
            cm["tier"] = "step"
            cm["stepBranches"] = _safe_int(pr.get("candidateStepCommits"))
            cm["stepVerifiedCommits"] = _safe_int(pr.get("verifiedStepCommits"))
            cm["checkpointUrl"] = pr.get("checkpointUrl") or ""
            cm["stages"] = ["Pretrain(步长)"]

    # Match at most ONE official companion SFT/Instruct per verified step base (prefers -SFT / -Instruct, excludes Teacher-*)
    for base_low in sorted(verified_step_proofs.keys()):
        if any(v == base_low for v in verified_companions.values()):
            continue
        b_row = raw_by_id.get(base_low)
        if not b_row:
            continue
        base_id = b_row["id"]
        b_org, b_short = base_id.split("/", 1)
        base_stem = re.sub(r"[-_](?:base|pt|pretrain)$", "", b_short, flags=re.I)
        # Check already-fetched raw_by_id first
        comp_cands = [
            r for r in raw_by_id.values()
            if is_official_step_companion(r, base_id)
        ]
        if not comp_cands and base_stem:
            for sfx in ("SFT", "Instruct"):
                probe_id = f"{b_org}/{base_stem}-{sfx}"
                if probe_id.lower() in raw_by_id:
                    continue
                c_det, c_st = _fetch_authoritative_model_detail(probe_id, backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S, cache_lock=cache_lock)
                if c_st in ("not_found", "private"):
                    authoritative_rejected_ids.add(probe_id.lower())
                    if c_det:
                        _add_raw(c_det, authoritative=True)
                elif c_det and c_st == "ok":
                    _add_raw(c_det, authoritative=True)
                    if is_official_step_companion(c_det, base_id):
                        comp_cands.append(c_det)
                        break
        if comp_cands:
            comp_cands.sort(key=lambda r: (0 if re.search(r"[-_]sft$", r["id"], re.I) else 1, -_safe_int(r.get("likes")), r["id"].lower()))
            verified_companions[comp_cands[0]["id"].lower()] = base_low

    # ---- SHARED 8-CALL AUTHORITATIVE v2 DETAIL BUDGET: Channel D paper models + reviewed cross-org + OLMo .bin fallback ----
    shared_detail_budget = {"used": 0, "limit": MAX_SHARED_DETAIL_HTTP}
    paper_confirmed_ids = set()

    # 1. Channel D: Author-controlled paper-released model nominations (BEFORE ranking & caps!)
    for p_mid, p_meta in sorted((paper_model_nominations or {}).items()):
        p_low = str(p_mid or "").strip().lower()
        if not p_low or "/" not in p_low or p_low in seen_existing or p_low in authoritative_rejected_ids:
            continue
        tel_paper["nominated"] += 1
        det, dst = _fetch_authoritative_model_detail(
            p_meta.get("id", p_mid), backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S,
            cache_lock=cache_lock, http_budget=shared_detail_budget, require_v2=True,
        )
        if dst == "budget_skipped":
            tel_paper["budgetSkipped"] += 1
            continue
        if dst in ("rate_limited", "transient_err"):
            tel_paper["transientErrors"] += 1
            continue
        if dst in ("not_found", "private") or not det:
            authoritative_rejected_ids.add(p_low)
            tel_paper["rejected"] += 1
            continue
        tel_paper["verified"] += 1
        # Corroborate across ALL nominating papers (official HF Daily Papers linkedModels first, then bidirectional repo->paper arxiv:<id>!)
        det_created = _parse_valid_iso_date(det.get("createdAt") or det.get("lastModified"), max_date=max_valid_date)
        det_tags_low = {t.strip().lower() for t in (det.get("tags") or []) if isinstance(t, str)}
        cand_papers = list(p_meta.get("papers") or [p_meta])
        cand_papers.sort(
            key=lambda x: (1 if x.get("officialDailyPaper") else 0, str(x.get("date") or ""), str(x.get("arxivId") or "")),
            reverse=True,
        )
        matched_paper = None
        for cp in cand_papers:
            p_date = _parse_valid_iso_date(cp.get("date"), max_date=max_valid_date)
            date_ok = False
            if det_created and p_date:
                try:
                    _dd = (datetime.strptime(det_created, "%Y-%m-%d").date() - datetime.strptime(p_date, "%Y-%m-%d").date()).days
                    date_ok = (-90 <= _dd <= 30)
                except ValueError:
                    date_ok = False
            if not date_ok or not _paper_title_matches_repo_name(det["id"].split("/", 1)[1], cp.get("title", "")):
                continue
            cp_ax = str(cp.get("arxivId") or "").strip()
            is_official_dp = bool(cp.get("officialDailyPaper"))
            repo_links_paper = bool(cp_ax and f"arxiv:{cp_ax.lower()}" in det_tags_low)
            if is_official_dp or repo_links_paper:
                matched_paper = cp
                break
        if matched_paper is not None:
            # Attach arXiv tag only if corroborated; never override canonical tags
            det_tags = list(det.get("tags") or [])
            ax_id = str(matched_paper.get("arxivId") or "").strip()
            if ax_id and f"arxiv:{ax_id.lower()}" not in det_tags_low:
                det_tags.append(f"arxiv:{ax_id}")
            det = {**det, "tags": det_tags}
            _add_raw(det, authoritative=True)
            paper_confirmed_ids.add(det["id"].lower())
        else:
            tel_paper["rejected"] += 1

    # 2. Reviewed post-training milestones & trusted cross-org candidates needing v2 full-manifest detail
    cross_org_refresh_cands = []
    for r_mid in sorted(REVIEWED_POSTTRAIN_RELEASES.keys()):
        if r_mid not in seen_existing and r_mid not in authoritative_rejected_ids:
            existing_r = raw_by_id.get(r_mid)
            if not (existing_r and existing_r.get("_authoritative") and int(existing_r.get("evidenceVersion") or 0) >= DETAIL_EVIDENCE_VERSION):
                cross_org_refresh_cands.append((0, existing_r["id"] if existing_r else r_mid))
    for k in sorted(raw_by_id.keys()):
        if k in seen_existing or k in authoritative_rejected_ids:
            continue
        row = raw_by_id[k]
        org_r, short_r = row["id"].split("/", 1)
        if row.get("pipeline_tag") not in ("text-generation", "image-text-to-text", "any-to-any") or MODEL_EXCLUDE_RE.search(short_r):
            continue
        if _has_cross_org_base_model(row, org_r) and org_r in TRUSTED_POSTTRAIN_ORGS and not (row.get("_authoritative") and int(row.get("evidenceVersion") or 0) >= DETAIL_EVIDENCE_VERSION):
            if has_verified_permissive_parents(row, parent_lookup=raw_by_id):
                cross_org_refresh_cands.append((1, row["id"]))
        elif not has_full_checkpoint_weight_evidence(row) and not row.get("_authoritative"):
            # Bounded ?blobs=true fallback for tracked-org models lacking safetensors stats (e.g. OLMo-2 2.97 GB .bin)
            _, _, ok_l, ok_r = classify_model_license_access(row)
            if (ok_l or ok_r) and (org_r in official_orgs or _safe_int(row.get("likes")) >= 45) and (_safe_int(row.get("likes")) >= 25 or _safe_int(row.get("downloads")) >= 1_000):
                cross_org_refresh_cands.append((2, row["id"]))

    cross_org_refresh_cands.sort(key=lambda x: (x[0], x[1].lower()))
    seen_ref = set()
    for _, ref_id in cross_org_refresh_cands:
        rk = ref_id.lower()
        if rk in seen_ref:
            continue
        if SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) < 3.0:
            break
        seen_ref.add(rk)
        det, dst = _fetch_authoritative_model_detail(
            ref_id, backtrace_cache, now_ts, min_remaining=MODELS_MIN_REMAINING_S,
            cache_lock=cache_lock, http_budget=shared_detail_budget, require_v2=True,
        )
        if dst in ("not_found", "private"):
            authoritative_rejected_ids.add(rk)
        if det and dst == "ok":
            _add_raw(det, authoritative=True)

    save_atomic_json(HF_BACKTRACE_CACHE, backtrace_cache)
    save_atomic_json(HF_STEP_SUITES_CACHE, step_cache)

    # ---- ADMIT ALL FIRST -> THEN PRIORITY RANK -> THEN APPLY PER-ORG (24) & GLOBAL (320) CAPS ----
    cutoff_180 = (datetime.now(timezone.utc) - timedelta(days=180)).strftime("%Y-%m-%d")
    admitted_items = []
    for k in sorted(raw_by_id.keys()):
        if k in seen_existing or k in authoritative_rejected_ids:
            continue
        m = raw_by_id[k]
        is_step = k in verified_step_proofs
        is_comp = k in verified_companions
        is_paper = k in paper_confirmed_ids
        ar_hit = match_arena({"id": m["id"], "name": m["id"].split("/", 1)[-1]}, arena_rows)
        ok, _ = admit_discovered_model(
            m, seen_existing, official_orgs, TRUSTED_POSTTRAIN_ORGS, {},
            recent_cutoff=recent_cutoff, year_cutoff=year_cutoff, min_cutoff=min_cutoff,
            verified_step=is_step, companion_of_verified_step=is_comp,
            arena_matched=bool(ar_hit), check_org_cap=False,
            parent_lookup=raw_by_id, paper_confirmed=is_paper,
        )
        if not ok:
            continue
        priority = 3 if is_step else (2 if (is_comp or is_paper or k in REVIEWED_POSTTRAIN_RELEASES) else (1 if ar_hit else 0))
        admitted_items.append((priority, m))

    # Deterministic priority sort (suite priority -> recency -> likes -> downloads -> date -> stable id tie-breaker)
    admitted_items.sort(
        key=lambda item: (
            -item[0],
            0 if str(item[1].get("createdAt") or "")[:10] >= recent_cutoff else 1,
            0 if str(item[1].get("createdAt") or "")[:10] >= cutoff_180 else 1,
            -_safe_int(item[1].get("likes")),
            -_safe_int(item[1].get("downloads")),
            _date_desc_key(item[1].get("createdAt") or item[1].get("lastModified")),
            item[1]["id"].lower(),
        ),
    )

    discovered = []
    org_counts = {}
    for priority, m in admitted_items:
        mid = m["id"]
        org_low = mid.split("/", 1)[0].lower()
        # Apply per-org cap consistently to ALL candidates after priority sorting (suites already claim top slots via priority!)
        if org_counts.get(org_low, 0) >= MAX_AUTO_MODELS_PER_ORG:
            continue
        rec = _build_discovered_model(m, arena_rows, step_proof=verified_step_proofs.get(mid.lower()))
        if not rec:
            continue
        org_counts[org_low] = org_counts.get(org_low, 0) + 1
        discovered.append(rec)
        if mid.lower() in verified_step_proofs or mid.lower() in verified_companions:
            tel_step["admitted"] += 1
        if mid.lower() in gguf_nominated_ids:
            tel_gguf["admitted"] += 1
        if mid.lower() in arena_seeded_ids:
            tel_arena["admitted"] += 1
        if mid.lower() in paper_confirmed_ids:
            tel_paper["admitted"] += 1
        if len(discovered) >= MAX_AUTO_MODELS_TOTAL:
            break

    def _chan_status(tel):
        if tel.get("transientErrors", 0) > 0:
            return "partial" if tel.get("verified", 0) > 0 else "degraded"
        return "ok"

    if health is not None:
        health["hf_models"] = {
            "status": "ok" if discovered else ("degraded" if errors else "empty"),
            "elapsedSec": round(time.time() - t0, 2),
            "rawCount": len(raw_by_id),
            "keptCount": len(discovered),
            "listHttpUsed": model_list_budget.get("used", 0),
            "detailHttpUsed": shared_detail_budget.get("used", 0),
            "error": "; ".join(errors[:2]),
        }
        health["hf_step_suites"] = {"status": _chan_status(tel_step), **tel_step, "httpUsed": seeded_step_budget.get("used", 0), "error": ""}
        health["hf_gguf_backtrace"] = {"status": _chan_status(tel_gguf), **tel_gguf, "httpUsed": gguf_budget.get("used", 0), "error": ""}
        health["hf_arena_seed"] = {"status": _chan_status(tel_arena), **tel_arena, "httpUsed": arena_budget["used"], "error": ""}
        health["hf_paper_models"] = {"status": _chan_status(tel_paper), **tel_paper, "httpUsed": shared_detail_budget.get("used", 0), "error": ""}

    meta = {
        "stepOrgs": sorted(step_orgs),
        "linkedDatasets": seeded_linked_ds + [d for d in other_linked_ds if d not in seeded_linked_ds],
    }
    return (discovered, meta) if return_meta else discovered


def enrich_dataset(spec):
    did = spec["id"]
    info = {}
    verified = False
    definitive_http_reject = False
    try:
        info = fetch_json(f"https://huggingface.co/api/datasets/{did}", timeout=10, min_remaining=CURATED_DS_MIN_REMAINING_S)
        if isinstance(info, dict) and info.get("id"):
            if str(info.get("id") or "").strip().lower() == str(did).strip().lower():
                verified = True
            else:
                info = {}
                verified = False
                definitive_http_reject = True
    except urllib.error.HTTPError as exc:
        info = {}
        definitive_http_reject = exc.code in (401, 403, 404, 410)
    except Exception:
        info = {}
    tags = info.get("tags") or []
    disp_lic, lic_verified = extract_verified_license(info)
    is_gated_or_private = bool(info.get("private") or info.get("gated"))
    if lic_verified:
        lic = disp_lic
    elif is_gated_or_private:
        lic = "需申请授权"
    else:
        # Never fabricate OSI licenses from licenseFallback when HF reports license:other or missing!
        card_lic_name = str((info.get("cardData") or {}).get("license_name") or "").strip()
        raw_tags = [t.strip().split(":", 1)[1].strip() for t in tags if isinstance(t, str) and t.strip().lower().startswith("license:") and t.strip().lower() != "license:other"]
        lic = raw_tags[0] if raw_tags else (card_lic_name if card_lic_name and card_lic_name.lower() != "other" else "未核验")
    public_verified = bool(verified and not is_gated_or_private)
    definitive_reject = bool(definitive_http_reject or (verified and not (public_verified and lic_verified)))
    created = str(info.get("createdAt") or "")[:10]
    modified = str(info.get("lastModified") or "")[:10]
    arxiv_tags = sorted([t.replace("arxiv:", "") for t in tags if re.fullmatch(r"arxiv:(?:1[5-9]|2[0-9])(?:0[1-9]|1[0-2])\.\d{4,5}", t)], reverse=True)
    return {
        "id": did,
        "slug": "d-" + norm_key(did)[:28],
        "name": spec["name"],
        "org": spec["org"],
        "use": spec["use"],
        "scale": spec["scale"],
        "note": spec["note"],
        "releaseDate": created or modified or "2026-01-01",
        "license": lic,
        "licenseVerified": bool(public_verified and lic_verified),
        "definitiveReject": bool(definitive_reject),
        "likes": _safe_int(info.get("likes")),
        "downloads": _safe_int(info.get("downloads")),
        "hfUrl": f"https://huggingface.co/datasets/{did}",
        "hfVerified": public_verified,
        "reportUrl": f"https://arxiv.org/abs/{arxiv_tags[0]}" if arxiv_tags else f"https://huggingface.co/datasets/{did}",
        "reportLabel": f"arXiv:{arxiv_tags[0]}" if arxiv_tags else "HF Dataset",
    }


def extract_benchmark_license(info):
    """3-state honest license & access provenance for benchmarks.
    Preserves real license metadata even when HF uses gated=auto for anti-contamination.
    Returns (display_license, access_state) where access_state in ('open', 'gated', 'unverified')."""
    if not isinstance(info, dict) or not info.get("id"):
        return "", "unverified"
    if info.get("private"):
        return "私有仓库", "gated"
    tags = info.get("tags") or []
    lic_tags = [
        t.replace("license:", "").strip()
        for t in tags
        if isinstance(t, str) and t.startswith("license:") and t not in ("license:other", "license:unknown")
    ]
    raw_lic = lic_tags[0] if lic_tags else ""
    low = raw_lic.lower()
    if low == "apache-2.0":
        disp = "Apache 2.0"
    elif low == "mit":
        disp = "MIT"
    elif low == "odc-by":
        disp = "ODC-BY"
    elif low == "cc-by-4.0":
        disp = "CC-BY-4.0"
    elif low == "cc-by-sa-4.0":
        disp = "CC-BY-SA-4.0"
    elif low == "cc-by-nc-sa-4.0":
        disp = "CC-BY-NC-SA-4.0"
    elif low == "cc":
        disp = "CC (见卡片)"
    else:
        disp = raw_lic

    is_gated = bool(info.get("gated"))
    if is_gated:
        return (f"{disp} · 需HF确认" if disp else "需申请授权"), "gated"
    if not disp or low == "cc":
        return (disp or "未核验 · 见卡片"), "unverified"
    if "-nc" in low or "-nd" in low:
        return disp, "open"
    is_open = low in QUALIFYING_LICENSES or any(
        low.startswith(p) for p in ("apache-", "mit", "bsd-", "odc-", "openmdw-", "gpl-", "lgpl-", "mpl-", "cc-by")
    )
    return disp, ("open" if is_open else "unverified")


def enrich_benchmark(spec, bench_cache=None):
    """Live-verify a curated open-source benchmark against Hugging Face Datasets API,
    with a bounded exact-7-day last-known-good grace fallback ONLY on transient network/5xx/429 errors."""
    bid = spec["id"]
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    info = {}
    verified = False
    transient_err = False
    try:
        info = fetch_json(f"https://huggingface.co/api/datasets/{bid}", timeout=10, min_remaining=CURATED_DS_MIN_REMAINING_S)
        if isinstance(info, dict) and info.get("id"):
            if str(info.get("id") or "").strip().lower() == str(bid).strip().lower() and not info.get("private"):
                verified = True
            else:
                info = {}
                verified = False
    except urllib.error.HTTPError as exc:
        info = {}
        # Never use grace on definitive 4xx (404 deleted, 401/403 private/revoked, 410 gone)
        transient_err = exc.code in (429, 500, 502, 503, 504)
    except (TimeoutError, urllib.error.URLError, OSError):
        info = {}
        transient_err = True
    except Exception:
        info = {}
        transient_err = False

    if not verified and transient_err and isinstance(bench_cache, dict) and bid in bench_cache:
        prev = bench_cache[bid]
        last_v = str(prev.get("lastVerifiedAt") or "")
        try:
            dt_prev = datetime.fromisoformat(last_v.replace("Z", "+00:00"))
            age_s = (now_dt - dt_prev).total_seconds()
            if 0.0 <= age_s <= BENCH_GRACE_DAYS * 86400.0 and prev.get("hfVerified"):
                return {**prev, "verifiedMode": "cached_grace"}
        except Exception:
            pass

    disp_lic, access_state = extract_benchmark_license(info)
    tags = info.get("tags") or []
    created = str(info.get("createdAt") or "")[:10]
    modified = str(info.get("lastModified") or "")[:10]
    arxiv_tags = sorted(
        [t.replace("arxiv:", "") for t in tags if re.fullmatch(r"arxiv:(?:1[5-9]|2[0-9])(?:0[1-9]|1[0-2])\.\d{4,5}", t)],
        reverse=True,
    )
    rec = {
        "id": bid,
        "slug": "b-" + norm_key(bid)[:28],
        "name": spec["name"],
        "org": spec["org"],
        "cat": spec["cat"],
        "scale": spec["scale"],
        "note": spec["note"],
        "releaseDate": created or modified or "",
        "updatedDate": modified or created or "",
        "license": disp_lic or "未核验",
        "access": access_state,
        "likes": _safe_int(info.get("likes")),
        "downloads": _safe_int(info.get("downloads")),
        "hfUrl": f"https://huggingface.co/datasets/{bid}",
        "hfVerified": verified,
        "verifiedMode": "live" if verified else "failed",
        "lastVerifiedAt": now_iso if verified else "",
        "reportUrl": f"https://arxiv.org/abs/{arxiv_tags[0]}" if arxiv_tags else f"https://huggingface.co/datasets/{bid}",
        "reportLabel": f"arXiv:{arxiv_tags[0]}" if arxiv_tags else "HF Card",
    }
    return rec


TRUSTED_DATASET_ORGS = (
    "allenai", "HuggingFaceFW", "HuggingFaceTB", "HuggingFaceH4", "nvidia", "Qwen",
    "deepseek-ai", "open-thoughts", "PrimeIntellect", "EleutherAI", "NousResearch",
    "commoncrawl", "IFM", "common-pile", "open-r1", "agentica-org", "BytedTsinghua-SIA",
    "BAAI", "internlm", "openbmb", "THUDM", "zai-org", "ByteDance-Seed", "SenseTime",
    "Shanghai_AI_Laboratory", "Skywork", "mlfoundations", "swiss-ai", "marin-community",
    "PleIAs", "EssentialAI", "TIGER-Lab", "m-a-p", "bigcode", "lmsys", "harness-hub",
    "NovaSky-AI", "inclusionAI", "XiaomiMiMo", "moonshotai", "MiniMaxAI", "stepfun-ai",
    "meituan-longcat", "Nanbeige", "Kwaipilot",
    # v3.5 transparent open-suite labs
    "domyn", "trillionlabs", "OpenLLM-France",
)

TRUSTED_BENCH_ORGS = {
    "allenai", "openai", "google", "huggingface", "nvidia", "Qwen", "deepseek-ai",
    "TIGER-Lab", "SWE-bench", "ScaleAI", "PrimeIntellect", "BAAI", "THUDM", "zai-org",
    "EleutherAI", "lmarena-ai", "MathArena", "evalplus", "bigcode", "livecodebench",
    "cais", "CohereLabs", "bosonai", "reflection", "opencompass", "gaia-benchmark",
    "gorilla-llm", "ByteDance-Seed", "internlm", "microsoft", "Anthropic", "mistralai",
    "HuggingFaceH4", "HuggingFaceSwarms", "princeton-nlp",
}

DATASET_NOISE_RE = re.compile(
    r"(voice|audio|speech|image|photo|video|robot|tactile|simready|3d|svg|newspaper|"
    r"cyber-security|asr|tts|threejs|glb|ocr|duplex|kawaii|character-voices|ontology|"
    r"mechanical-engineering|medical|clinical|dental|pediatric|orthodontic|"
    r"futures|perpetual|polymarket|usdt|forex|robomocap|stock-?price)",
    re.I,
)

BENCH_NOISE_RE = re.compile(
    r"(image-?bench|speech|audio|voice|video|asr|tts|3d|svg|ocr|robot|embodied|"
    r"medical|clinical|dental|pediatric|orthodontic|drug|gene|healthbench|ontology|cyber)",
    re.I,
)

# Short tokens (cc, rl, sft, cot, env, dpo, grpo, web, chat, code, math, text, r2e) REQUIRE token boundaries so 'Accidents' never matches 'cc'!
DATASET_SIGNAL_RE = re.compile(
    r"(?:(?:^|[-_/0-9])(?:llm|text|code|math|rl|sft|cc|web|cot|env|chat|dpo|grpo|r2e|tulu|stack|dclm)(?:$|[-_/0-9])|"
    r"(?:reason|terminal|agent|pretrain|corpus|corpora|think|instruct|dolma|dolci|fineweb|synthetic|"
    r"preference|nemotron|openr1|trace|distill|midtrain|anneal|ultrafeedback|wildchat|magpie|"
    r"infinity|openhermes|hermes|numina|megascience|naturalthoughts|stratos|txt360|climbmix|"
    r"megamath|swe-?smith|swe-?gym|multi-?swe|ultra-?fineweb|open-?yap|trajector|pretraining-?mix))",
    re.I,
)


def _fetch_linked_dataset_detail(
    did, linked_cache, now_ts, min_remaining=LEDGER_MIN_REMAINING_S, cache_lock=None, http_budget=None,
):
    """Fetch authoritative HF dataset metadata with status-aware 24h caching (never caches transient 429/timeout as empty).
    Charges EVERY actual live HTTP attempt BEFORE dispatch regardless of outcome.
    Returns (detail_dict_or_None, status, cache_mutated)."""
    ck = did.lower()
    if isinstance(linked_cache, dict):
        if cache_lock:
            with cache_lock:
                ent = linked_cache.get(ck)
        else:
            ent = linked_cache.get(ck)
        if (
            isinstance(ent, dict)
            and ent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(ent.get("ts") or 0)) < 86400.0
        ):
            st = ent.get("status")
            if st == "ok" and isinstance(ent.get("data"), dict):
                return {**ent["data"], "_authoritative": True}, "ok", False
            if st in ("not_found", "private_or_gated"):
                return None, st, False

    if SCHEDULER.phase_remaining(min_remaining) < 2.0:
        return None, "budget_skipped", False

    if isinstance(http_budget, dict):
        if cache_lock:
            with cache_lock:
                if http_budget.get("used", 0) >= http_budget.get("limit", 999):
                    return None, "budget_skipped", False
                http_budget["used"] = http_budget.get("used", 0) + 1
        else:
            if http_budget.get("used", 0) >= http_budget.get("limit", 999):
                return None, "budget_skipped", False
            http_budget["used"] = http_budget.get("used", 0) + 1

    try:
        with SCHEDULER.active_subcap(http_budget, cache_lock):
            info = fetch_json(f"https://huggingface.co/api/datasets/{did}", timeout=8, min_remaining=min_remaining, optional=True)
    except RateLimitPausedError:
        return None, "rate_limited", False
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            status = "not_found"
        elif exc.code in (401, 403):
            status = "private_or_gated"
        else:
            return None, "transient_err", False
        if isinstance(linked_cache, dict):
            entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": status}
            if cache_lock:
                with cache_lock:
                    linked_cache[ck] = entry
            else:
                linked_cache[ck] = entry
            return None, status, True
        return None, status, False
    except Exception:
        return None, "transient_err", False

    if not isinstance(info, dict) or not info.get("id"):
        return None, "transient_err", False
    if info.get("private") or info.get("gated"):
        if isinstance(linked_cache, dict):
            entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "private_or_gated"}
            if cache_lock:
                with cache_lock:
                    linked_cache[ck] = entry
            else:
                linked_cache[ck] = entry
            return None, "private_or_gated", True
        return None, "private_or_gated", False

    compact = {
        "id": info.get("id"),
        "tags": info.get("tags") if isinstance(info.get("tags"), list) else [],
        "likes": _safe_int(info.get("likes")),
        "downloads": _safe_int(info.get("downloads")),
        "createdAt": info.get("createdAt"),
        "lastModified": info.get("lastModified"),
        "gated": bool(info.get("gated")),
        "private": bool(info.get("private")),
        "hasDataFiles": _has_dataset_data_files(info),
        "cardData": {
            k: v for k, v in (info.get("cardData") or {}).items()
            if k in ("license", "license_name")
        } if isinstance(info.get("cardData"), dict) else {},
    }
    mutated = False
    if isinstance(linked_cache, dict):
        entry = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "status": "ok", "data": compact}
        if cache_lock:
            with cache_lock:
                linked_cache[ck] = entry
        else:
            linked_cache[ck] = entry
        mutated = True
    return {**compact, "_authoritative": True}, "ok", mutated


def discover_datasets_and_benchmarks(
    existing_ds_ids, existing_bench_ids, health=None, extra_step_orgs=None, linked_datasets=None,
    rejected_ds_ids=None,
):
    """Unified single-source HF org pull ('一源两分流') + v3.5 first-claim linked_datasets lookup & downloads channel:
    1. First-claim linked_datasets lookup (<= 8, deterministic TRANSPARENT_SUITE_SEEDS order with domyn first!)
    2. Propagate extra_step_orgs into BOTH ds_org_set and union_orgs
    3. Global trending / likes / 24h-cached downloads & pretraining-mix + per-org scans
    4. Priority sort (_suiteLinked first) with deterministic id tie-breaker before 80-dataset cap."""
    t0 = time.time()
    seen_ds = {norm_id_key(x) for x in existing_ds_ids}
    seen_bench = {norm_id_key(x) for x in existing_bench_ids}
    step_org_list = [o for o in (extra_step_orgs or []) if isinstance(o, str) and o]
    ds_org_set = set(TRUSTED_DATASET_ORGS) | set(step_org_list)
    union_orgs = list(dict.fromkeys(list(TRUSTED_DATASET_ORGS) + step_org_list + sorted(TRUSTED_BENCH_ORGS)))

    now_utc = datetime.now(timezone.utc)
    now_ts = time.time()
    cutoff_30 = (now_utc - timedelta(days=30)).strftime("%Y-%m-%d")
    cutoff_180 = (now_utc - timedelta(days=180)).strftime("%Y-%m-%d")
    cutoff_ds_min = "2025-01-01"
    cutoff_year = "2026-01-01"
    cutoff_bench_min = "2025-06-01"
    expand = "&expand[]=createdAt&expand[]=lastModified&expand[]=likes&expand[]=downloads&expand[]=tags&expand[]=gated&expand[]=private&expand[]=cardData"

    raw_pool = []
    errors = []
    tel_linked = {"nominated": 0, "verified": 0, "rejected": 0, "budgetSkipped": 0, "transientErrors": 0, "admitted": 0}
    linked_cache = load_ttl_cache(HF_DS_LINKED_CACHE)
    linked_dirty = False
    linked_norm_ids = set()
    # Authoritative negative datasets + cached authoritative HTTP-200 details (prevents list override across runs!)
    auth_rejected_ds = {norm_id_key(x) for x in (rejected_ds_ids or ()) if isinstance(x, str)}
    cached_auth_ds = {}
    if isinstance(linked_cache, dict):
        for lck, lent in linked_cache.items():
            if (
                isinstance(lck, str) and "/" in lck
                and isinstance(lent, dict)
                and lent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(lent.get("ts") or 0)) < 86400.0
            ):
                dnk = norm_id_key(lck)
                st = lent.get("status")
                if st in ("not_found", "private_or_gated"):
                    auth_rejected_ds.add(dnk)
                elif st == "ok" and isinstance(lent.get("data"), dict):
                    cached_auth_ds[dnk] = {**lent["data"], "_authoritative": True}

    # 0. STRICT FIRST-CLAIM linked_datasets lookup (TRANSPARENT_SUITE_SEEDS order -> domyn/Domyn-Edge-Pretraining-Mix-8.4T #1!)
    ordered_linked = []
    seen_lk = set()
    for did in (linked_datasets or []):
        if isinstance(did, str) and "/" in did:
            nk = norm_id_key(did)
            if nk not in seen_lk and nk not in seen_ds and nk not in seen_bench:
                seen_lk.add(nk)
                ordered_linked.append(did.strip())
    tel_linked["nominated"] = len(ordered_linked)
    linked_budget = {"used": 0, "limit": MAX_LINKED_DS_FETCHES}
    for did in ordered_linked:
        info, dst, mutated = _fetch_linked_dataset_detail(
            did, linked_cache, now_ts, min_remaining=LEDGER_MIN_REMAINING_S, http_budget=linked_budget,
        )
        if mutated:
            linked_dirty = True
        if dst == "budget_skipped":
            tel_linked["budgetSkipped"] += 1
            continue
        if dst in ("rate_limited", "transient_err"):
            tel_linked["transientErrors"] += 1
            continue
        if dst in ("not_found", "private_or_gated"):
            auth_rejected_ds.add(norm_id_key(did))
            tel_linked["rejected"] += 1
            continue
        if info and dst == "ok":
            info["_suiteLinked"] = True
            info["_authoritative"] = True
            linked_norm_ids.add(norm_id_key(info["id"]))
            raw_pool.append(info)
            tel_linked["verified"] += 1
        else:
            tel_linked["rejected"] += 1
    if linked_dirty:
        save_atomic_json(HF_DS_LINKED_CACHE, linked_cache)

    ds_likes_cache = load_ttl_cache(HF_DS_LIKES_CACHE)
    cache_dirty = False
    cache_lock = threading.Lock()
    # Atomic list subcap covering BOTH global and per-org dataset list HTTP dispatches (<= MAX_DS_LIST_HTTP = 24)!
    ds_list_budget = {"used": 0, "limit": MAX_DS_LIST_HTTP}

    def _charge_ds_list_slot():
        with cache_lock:
            if ds_list_budget["used"] >= ds_list_budget["limit"]:
                return False
            ds_list_budget["used"] += 1
            return True

    global_ds_urls = (
        (f"https://huggingface.co/api/datasets?sort=trendingScore&direction=-1&limit=100{expand}", False, None),
        (f"https://huggingface.co/api/datasets?sort=likes&direction=-1&limit=60{expand}", False, None),
        (f"https://huggingface.co/api/datasets?sort=downloads&direction=-1&limit=80{expand}", True, "global:ds_downloads"),
        (f"https://huggingface.co/api/datasets?search=pretraining-mix&sort=downloads&direction=-1&limit=20{expand}", True, "global:ds_pretrain_mix"),
    )
    for u, is_opt, cache_key in global_ds_urls:
        if cache_key:
            cent = ds_likes_cache.get(cache_key)
            if (
                isinstance(cent, dict)
                and cent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(cent.get("ts") or 0)) < 86400.0
                and isinstance(cent.get("rows"), list)
            ):
                raw_pool.extend(cent["rows"])
                continue
        if SCHEDULER.phase_remaining(LEDGER_MIN_REMAINING_S) < 2.0 or not _charge_ds_list_slot():
            break
        try:
            with SCHEDULER.active_subcap(ds_list_budget, cache_lock):
                rows_g = fetch_json(u, timeout=10, min_remaining=LEDGER_MIN_REMAINING_S, optional=is_opt)
            if isinstance(rows_g, list):
                raw_pool.extend(rows_g)
                if cache_key:
                    ds_likes_cache[cache_key] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_g}
                    cache_dirty = True
        except Exception as exc:
            if not is_opt:
                errors.append(f"global:{exc}")

    def _ds_org_staleness(org):
        c_new = ds_likes_cache.get(f"{org}:new")
        ts_new = float(c_new.get("ts") or 0) if isinstance(c_new, dict) and c_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION else 0.0
        c_lik = ds_likes_cache.get(org)
        has_lik = isinstance(c_lik, dict) and c_lik.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION and (now_ts - float(c_lik.get("ts") or 0)) < 86400.0
        return (0 if not has_lik else 1, ts_new, org.lower())

    ordered_ds_orgs = sorted(union_orgs, key=_ds_org_staleness)

    def scan_org(org):
        nonlocal cache_dirty
        res = []
        # 1. Top-by-likes cached 24h (bounded atomically by ds_list_budget)
        cached = ds_likes_cache.get(org)
        if (
            isinstance(cached, dict)
            and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(cached.get("ts") or 0)) < 86400.0
            and isinstance(cached.get("rows"), list)
        ):
            res.extend(cached["rows"])
        elif SCHEDULER.phase_remaining(LEDGER_MIN_REMAINING_S) > 4.0 and _charge_ds_list_slot():
            try:
                with SCHEDULER.active_subcap(ds_list_budget, cache_lock):
                    rows_l = fetch_json(
                        f"https://huggingface.co/api/datasets?author={quote(org)}&sort=likes&direction=-1&limit=14{expand}",
                        timeout=8, min_remaining=LEDGER_MIN_REMAINING_S, optional=True,
                    )
                if isinstance(rows_l, list):
                    res.extend(rows_l)
                    with cache_lock:
                        ds_likes_cache[org] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_l}
                        cache_dirty = True
            except Exception:
                if (
                    isinstance(cached, dict)
                    and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                    and isinstance(cached.get("rows"), list)
                ):
                    res.extend(cached["rows"])
        elif (
            isinstance(cached, dict)
            and cached.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and isinstance(cached.get("rows"), list)
        ):
            res.extend(cached["rows"])
        # 2. 6h-cached rotating newest datasets/benchmarks (eliminates 70 uncached createdAt calls every run!)
        new_key = f"{org}:new"
        cached_new = ds_likes_cache.get(new_key)
        if (
            isinstance(cached_new, dict)
            and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(cached_new.get("ts") or 0)) < 6 * 3600.0
            and isinstance(cached_new.get("rows"), list)
        ):
            res.extend(cached_new["rows"])
        elif SCHEDULER.phase_remaining(LEDGER_MIN_REMAINING_S) > 2.0 and _charge_ds_list_slot():
            try:
                with SCHEDULER.active_subcap(ds_list_budget, cache_lock):
                    rows_c = fetch_json(
                        f"https://huggingface.co/api/datasets?author={quote(org)}&sort=createdAt&direction=-1&limit=14{expand}",
                        timeout=8, min_remaining=LEDGER_MIN_REMAINING_S, optional=True,
                    )
                if isinstance(rows_c, list):
                    res.extend(rows_c)
                    with cache_lock:
                        ds_likes_cache[new_key] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rows": rows_c}
                        cache_dirty = True
            except Exception:
                if (
                    isinstance(cached_new, dict)
                    and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                    and isinstance(cached_new.get("rows"), list)
                ):
                    res.extend(cached_new["rows"])
        elif (
            isinstance(cached_new, dict)
            and cached_new.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and isinstance(cached_new.get("rows"), list)
        ):
            res.extend(cached_new["rows"])
        return res

    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(scan_org, ordered_ds_orgs):
            raw_pool.extend(res)

    if cache_dirty:
        save_atomic_json(HF_DS_LIKES_CACHE, ds_likes_cache)

    # Validate & deduplicate raw_pool by normalized repo id before splitting (authoritative metadata ALWAYS wins!)
    dedup_raw = {}
    for d in raw_pool:
        if not isinstance(d, dict):
            continue
        did = d.get("id")
        if not isinstance(did, str) or "/" not in did:
            continue
        nk = norm_id_key(did)
        if nk in auth_rejected_ds:
            continue
        was_linked = bool(d.get("_suiteLinked")) or (nk in linked_norm_ids)
        prev = dedup_raw.get(nk)
        if prev is None and nk in cached_auth_ds and not d.get("_authoritative"):
            prev = dict(cached_auth_ds[nk])
        if prev is None:
            merged = dict(d)
            if was_linked:
                merged["_suiteLinked"] = True
            dedup_raw[nk] = merged
        else:
            prev_auth = bool(prev.get("_authoritative"))
            in_auth = bool(d.get("_authoritative"))
            if in_auth and not prev_auth:
                pick = dict(d)
            elif prev_auth and not in_auth:
                pick = dict(prev)
            else:
                pick = dict(d) if _safe_int(d.get("likes")) > _safe_int(prev.get("likes")) else dict(prev)
                pick["likes"] = max(_safe_int(prev.get("likes")), _safe_int(d.get("likes")))
                pick["downloads"] = max(_safe_int(prev.get("downloads")), _safe_int(d.get("downloads")))
                if not pick.get("cardData") and (d.get("cardData") or prev.get("cardData")):
                    pick["cardData"] = d.get("cardData") or prev.get("cardData")
            if prev.get("_suiteLinked") or was_linked:
                pick["_suiteLinked"] = True
            dedup_raw[nk] = pick

    pool_sorted = sorted(
        dedup_raw.values(),
        key=lambda d: (
            0 if d.get("_suiteLinked") else 1,
            0 if str(d.get("createdAt") or "")[:10] >= cutoff_180 else 1,
            0 if str(d.get("createdAt") or "")[:10] >= cutoff_30 else 1,
            -_safe_int(d.get("likes")),
            -_safe_int(d.get("downloads")),
            _date_desc_key(d.get("createdAt") or d.get("lastModified")),
            d["id"].lower(),
        ),
    )

    out_datasets = []
    out_benchmarks = []
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    for d in pool_sorted:
        did = d["id"]
        nk = norm_id_key(did)
        org, short = did.split("/", 1)
        likes = _safe_int(d.get("likes"))
        downloads = _safe_int(d.get("downloads"))
        is_suite_linked = bool(d.get("_suiteLinked"))
        created = str(d.get("createdAt") or d.get("lastModified") or "")[:10]
        modified = str(d.get("lastModified") or created or "")[:10]
        tags = d.get("tags") if isinstance(d.get("tags"), list) else []

        # Priority 1: Evaluation Benchmark route (strictly trusted orgs only -> zero random spam!)
        if is_benchmark_repo(short, tags):
            if nk in seen_bench or nk in seen_ds:
                continue
            if org not in TRUSTED_BENCH_ORGS:
                continue
            if d.get("private") or created < cutoff_bench_min or likes < 25:
                continue
            if BENCH_NOISE_RE.search(short) or OFF_TOPIC_RE.search(short):
                continue
            disp_lic, access_state = extract_benchmark_license(d)
            if not disp_lic:
                continue
            arxiv_tags = sorted(
                [t.replace("arxiv:", "") for t in tags if re.fullmatch(r"arxiv:(?:1[5-9]|2[0-9])(?:0[1-9]|1[0-2])\.\d{4,5}", t)],
                reverse=True,
            )
            seen_bench.add(nk)
            out_benchmarks.append({
                "id": did,
                "slug": "b-" + norm_key(did)[:28],
                "name": short,
                "org": org,
                "cat": classify_benchmark_cat(short, tags),
                "scale": "HF Auto",
                "note": f"受信任机构新开源评测集（♥ {likes}）",
                "releaseDate": created,
                "updatedDate": modified,
                "license": disp_lic,
                "access": access_state,
                "likes": likes,
                "downloads": downloads,
                "hfUrl": f"https://huggingface.co/datasets/{did}",
                "hfVerified": True,
                "verifiedMode": "live",
                "lastVerifiedAt": now_iso,
                "reportUrl": f"https://arxiv.org/abs/{arxiv_tags[0]}" if arxiv_tags else f"https://huggingface.co/datasets/{did}",
                "reportLabel": f"arXiv:{arxiv_tags[0]}" if arxiv_tags else "HF Card",
            })
            continue

        # Priority 2: Training Dataset route (strictly non-benchmark & verified open license)
        if nk in seen_ds or nk in seen_bench or len(out_datasets) >= 80:
            continue
        if DATASET_NOISE_RE.search(short) or OFF_TOPIC_RE.search(short):
            continue
        if created < cutoff_ds_min:
            continue
        if not is_suite_linked:
            if org in ds_org_set:
                if created >= cutoff_30:
                    if not (likes >= 8 or (likes >= 5 and downloads >= 3000)):
                        continue
                elif created >= cutoff_180:
                    if not (likes >= 15 or (likes >= 5 and downloads >= 3000)):
                        continue
                else:
                    if not (likes >= 35 or (likes >= 5 and downloads >= 10000)):
                        continue
            else:
                if created >= cutoff_year:
                    if not (likes >= 80 or (likes >= 15 and downloads >= 50000)):
                        continue
                elif created >= cutoff_180:
                    if likes < 80:
                        continue
                elif likes < 200:
                    continue
            if not DATASET_SIGNAL_RE.search(short):
                continue
        lic, is_open = extract_verified_license(d)
        if not is_open:
            continue
        seen_ds.add(nk)
        if is_suite_linked:
            tel_linked["admitted"] += 1
        use = (
            "RL / Agent"
            if re.search(r"rl|agent|terminal|env|swe|dpo|grpo|preference|verif|trace|trajector|ultrafeedback", short, re.I)
            else ("SFT / 推理" if re.search(r"reason|cot|sft|instruct|think|code|synthetic|chat|tulu|distill|magpie|hermes|numina|stratos|naturalthoughts|wildchat", short, re.I) else "预训练")
        )
        note_str = (
            f"全透明开源套件配套数据集（♥ {likes} · ↓ {downloads:,}）"
            if is_suite_linked
            else f"Hugging Face 公开开源训练数据集（♥ {likes}）"
        )
        out_datasets.append({
            "id": did,
            "slug": "d-" + norm_key(did)[:28],
            "name": short,
            "org": org,
            "use": use,
            "scale": "HF Auto",
            "note": note_str,
            "releaseDate": created,
            "license": lic,
            "licenseVerified": True,
            "likes": likes,
            "downloads": downloads,
            "hfUrl": f"https://huggingface.co/datasets/{did}",
            "hfVerified": True,
            "reportUrl": f"https://huggingface.co/datasets/{did}",
            "reportLabel": "HF Dataset",
        })

    if health is not None:
        health["hf_datasets_benchmarks"] = {
            "status": "ok" if (out_datasets or out_benchmarks) else ("degraded" if errors else "empty"),
            "elapsedSec": round(time.time() - t0, 2),
            "rawCount": len(dedup_raw),
            "keptDatasets": len(out_datasets),
            "keptBenchmarks": len(out_benchmarks),
            "error": "; ".join(errors[:2]),
        }
        linked_st = ("partial" if tel_linked["verified"] > 0 else "degraded") if tel_linked["transientErrors"] > 0 else "ok"
        health["hf_linked_datasets"] = {"status": linked_st, **tel_linked, "httpUsed": linked_budget.get("used", 0), "error": ""}
    return out_datasets, out_benchmarks[:22]


def _has_dataset_data_files(info):
    """Return True if HF dataset info contains at least one real data file (not just README/config)."""
    if not isinstance(info, dict):
        return False
    if "hasDataFiles" in info and isinstance(info.get("hasDataFiles"), bool):
        return info["hasDataFiles"]
    siblings = info.get("siblings")
    if not isinstance(siblings, list):
        return False
    data_exts = (
        ".parquet", ".jsonl", ".json", ".csv", ".tsv", ".arrow", ".ipc", ".feather",
        ".tar", ".tgz", ".gz", ".zip", ".zst", ".bz2", ".xz", ".bin", ".npy", ".npz",
        ".h5", ".hdf5", ".pkl", ".pickle", ".txt",
    )
    skip_names = {
        "readme.md", ".gitattributes", ".gitignore", "dataset_infos.json",
        "config.json", "tokenizer.json", "tokenizer_config.json", "license", "license.txt",
    }
    for s in siblings:
        if not isinstance(s, dict):
            continue
        fn = str(s.get("rfilename") or "").strip().lower()
        if not fn:
            continue
        base = fn.rsplit("/", 1)[-1]
        if base in skip_names or base.startswith("."):
            continue
        if any(base.endswith(ext) for ext in data_exts):
            return True
    return False


def _is_license_undeclared(info):
    """Return True ONLY when a HF dataset declares zero license tags and zero cardData license fields.
    Explicitly restrictive/non-open licenses (e.g. cc-by-nc, license:other) return False."""
    if not isinstance(info, dict):
        return False
    tags = info.get("tags") if isinstance(info.get("tags"), list) else []
    for t in tags:
        if isinstance(t, str) and t.strip().lower().startswith("license:"):
            return False
    cd = info.get("cardData")
    if isinstance(cd, dict):
        for k in ("license", "license_name"):
            v = cd.get(k)
            if isinstance(v, str) and v.strip():
                return False
            if isinstance(v, list) and any(isinstance(x, str) and x.strip() for x in v):
                return False
    return True


def _format_hf_size_category(tags):
    if not isinstance(tags, list):
        return "HF Auto"
    for t in tags:
        if isinstance(t, str) and t.startswith("size_categories:"):
            raw = t.split(":", 1)[1].strip()
            m = re.fullmatch(r"([0-9]+[KMBT]?)<n<([0-9]+[KMBT]?)", raw, re.I)
            if m:
                return f"{m.group(1)}–{m.group(2)}"
            if raw:
                return raw[:16]
    return "HF Auto"


_HF_DS_URL_RE = re.compile(r"https?://huggingface\.co/datasets/([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)")
_PAPER_DS_GENERIC_TOKENS = {
    "data", "dataset", "datasets", "train", "training", "eval", "evaluation", "test",
    "bench", "benchmark", "suite", "corpus", "model", "models", "open", "base", "main",
    "mix", "pretrain", "pretraining", "post", "finetune", "instruct", "instruction",
    "learning", "continual", "language", "large", "reasoning", "math", "code", "coding",
    "safety", "function", "calling", "translation", "planning", "chat", "synthetic",
}


_HF_MODEL_URL_RE = re.compile(r"https?://huggingface\.co/([A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)")
_HF_NON_MODEL_PREFIXES = {"datasets", "spaces", "papers", "blog", "collections", "docs", "models", "organizations", "settings", "join", "login"}
_PDF_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|neither|nor|none|unavailable|unreleased|unauthorized|unofficial|unverified|"
    r"fail(?:s|ed|ing)?\s+to|withhold(?:s|ing)?|withheld|refuse[ds]?|cannot|can['’]t|won['’]t|"
    r"don['’]t|doesn['’]t|didn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"copy\s+of|re-?upload(?:ed)?|mirror|fake|placeholder|coming\s+soon|will\s+be)\b",
    re.I,
)
_PDF_CITED_TEACHER_RE = re.compile(
    r"\b(?:teacher[s]?|baseline[s]?|judge[s]?|verifier[s]?|evaluator[s]?|critic[s]?|oracle[s]?|"
    r"reward\s+model[s]?|backbone[s]?|competitor[s]?|competing|opponent[s]?|third[- ]party|3rd[- ]party|external|off[- ]the[- ]shelf|"
    r"links?\s+to|related\s+model[s]?|other\s+model[s]?|previous\s+model[s]?|prior\s+model[s]?|top[- ]?\d+|"
    r"another\s+(?:team|group|lab|author|org|paper|model)|other\s+(?:team|group|lab|author|org)[s]?|"
    r"their\s+(?:model[s]?|weights|checkpoint[s]?)|(?:we|and|while)\s+use\b|using|adopt(?:s|ed|ing)?|employ(?:s|ed|ing)?|"
    r"compare[ds]?|comparing|comparison|versus|vs|outperform(?:s|ed|ing)?|beat(?:s|ing)?|"
    r"evaluate[ds]?|evaluating|benchmark(?:s|ed|ing)?|test(?:s|ed|ing)?\s+(?:on|against|with|the)|"
    r"distill(?:ed|ing)?\s+from|reference[sd]?|prior\s+work|existing\s+model[s]?|"
    r"pretrained\s+from|initialized\s+from|built\s+on|based\s+on|adapted\s+from|derived\s+from|fine-?tuned\s+from|"
    r"use[ds]?\s+(?:it|this|that|them)?\s*as\b|as\s+(?:a|an|the|one\s+of\s+(?:our|the))\s+(?:teacher|judge|baseline|verifier|evaluator|critic|backbone|reward))\b",
    re.I,
)
_PDF_RELEASE_CTX_RE = re.compile(
    r"^\s*(?:"
    r"we\s+(?:hereby\s+)?(?:release|open[- ]source|publish)\s+"
    r"(?:our\s+(?:(?:pretrain(?:ed)?|base|sft|instruct|chat|code\s+and|[A-Za-z][\w.-]*\d[\w.-]*)\s+)?(?:model[s]?|model\s+weights|weights|checkpoint[s]?)"
    r"|the\s+(?:(?:pretrain(?:ed)?|base|sft|instruct|chat|[A-Za-z][\w.-]*\d[\w.-]*)\s+)?(?:model|model\s+weights|weights|checkpoint))"
    r"|our\s+(?:(?:pretrain(?:ed)?|base|sft|instruct|chat|[A-Za-z][\w.-]*\d[\w.-]*)\s+)?(?:model[s]?|model\s+weights|weights|checkpoint[s]?)"
    r"(?:\s+and\s+(?:code|data|datasets))?\s+(?:are|is)\s+(?:now\s+)?(?:publicly\s+|openly\s+|freely\s+)?(?:available|released|hosted)"
    r")\s*(?:(?:at|on|via|here|on\s+hugging\s*face)\s*[:(\[]?|[:(\[]\s*)\s*$",
    re.I,
)
_PDF_REFERENCES_HEADING_RE = re.compile(r"\b(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY)\b")
_PDF_DISAVOWAL_PREFIX_RE = re.compile(
    r"\b(?:falsely|false(?:hood)?|false\s+claim|someone\s+(?:falsely\s+)?claims?|claims?\s+that|allegedly|"
    r"according\s+to|unauthorized|unofficial|unverified|hoax|counterfeit|rumor|misattributed|erroneous(?:ly)?|"
    r"fabricat(?:ed|ing|ion)|fake[ds]?|forged|fraudulent|"
    r"(?:statement|sentence|claim|quote|link|url|release|announcement)\s+(?:has\s+been|was|is)\s+(?:[a-z]+\s+){0,2}(?:retracted|withdrawn)|"
    r"bogus|spurious|fictitious|fictional|untrue|inaccurate|misleading|unfounded|unsubstantiated|disputed|"
    r"disavow(?:s|ed|ing)?|den(?:y|ies|ied)|invalid(?:ated)?|hypothetical|satirical|parody|counterexample|"
    r"mock|dummy|placeholder|spoof(?:ed|ing)?|not\s+(?:true|real|ours|released|available|endorsed|affiliated)|"
    r"do(?:es)?\s+not\s+(?:trust|believe|endorse|release)|never\s+released|"
    r"(?:the\s+following|this\s+following|below|next)\s+(?:statement|sentence|claim|quote|excerpt|example|line|text|link|url))\b",
    re.I,
)
_LOWER_ABBREV_WORDS = frozenset({
    "abbr", "abst", "acad", "acct", "admin", "aero", "agcy", "agric", "airp", "anth", "approx",
    "arch", "args", "assess", "assn", "assoc", "auth", "auto", "biol", "bldg", "blvd", "bsmt",
    "chap", "chem", "clin", "comm", "commn", "comte", "concl", "conf", "cons", "const", "cont",
    "corp", "counc", "couns", "crim", "dent", "deps", "dept", "dipl", "dist", "docs", "econ",
    "educ", "elec", "engl", "epil", "excl", "exec", "expwy", "exts", "figs", "funcs", "geog",
    "glos", "govt", "guid", "helip", "hist", "hldg", "hlth", "hosp", "incl", "inst", "intl",
    "intr", "libs", "ling", "maint", "math", "meas", "mech", "meth", "mgmt", "misc", "mktg",
    "mods", "natl", "nurs", "nutr", "opts", "orig", "para", "param", "params", "pent", "pharm",
    "phil", "phys", "pkgs", "pkwy", "pref", "prev", "prob", "proc", "procs", "prof", "prog",
    "proj", "prol", "prov", "prtg", "psych", "publ", "refs", "rehab", "repos", "repr", "resp",
    "rlty", "sect", "sept", "serv", "shpg", "spec", "specs", "stat", "stats", "stor", "subd",
    "subj", "summ", "supp", "supt", "symp", "tech", "theat", "ther", "tour", "trans", "transl",
    "transp", "trav", "trng", "univ", "util", "vals", "vars", "vers", "vill", "ware", "whol",
})
_PAPER_NOUN_RE = r"(?:paper|preprint|work|manuscript|article|submission|study|report)"
_RELEASE_NOUN_RE = r"(?:paper|preprint|work|manuscript|article|submission|study|report|model(?:\s+(?:weights|release|checkpoint[s]?))?|weights|release|checkpoint[s]?)"
_RETRACT_ADV_RE = (
    r"(?:(?!(?:hardly|scarcely|barely|unlikely|falsely|incorrectly|wrongly|allegedly|supposedly|erroneously)\b)[a-z]{2,}ly"
    r"|now|hereby|also|already|just|still|since|then|hence|therefore|thus|again|further)"
)
_ATTRIBUTIVE_AFTER_RE = r"(?!\s+(?:papers|articles|studies|preprints|works|manuscripts|submissions|publications|reports|models|benchmarks|datasets|claims|statements|entries|records|items)\b)"
_ACTIVE_WITHDRAW_VERB_RE = r"(?:withdr(?:ew|aw(?:s|n|ing)?)|retract(?:s|ed|ing)?)"
_DECIDE_TO_RE = (
    rf"(?:(?:decide[ds]?|deciding|chose|chosen|choose[s]?|wish(?:es)?|want[s]?|need[s]?|"
    rf"plan(?:s|ned|ning)?|intend(?:s|ed|ing)?|opt(?:s|ed|ing)?|elect(?:s|ed|ing)?|"
    rf"had|have|has|forced|compelled|obliged)\s+to\s+(?:{_RETRACT_ADV_RE}\s+){{0,2}})"
)
_PAPER_SELF_RETRACT_RES = (
    # 1. Passive retraction/withdrawal of THIS / OUR paper or release (strict adverbs only — rejects "is a study of retracted papers" & "has not been retracted")
    re.compile(
        rf"\b(?:this|our)\s+{_RELEASE_NOUN_RE}\s+"
        rf"(?:(?:has|have)\s+(?:{_RETRACT_ADV_RE}\s+){{0,2}}been|was|were|(?:is|are)(?:\s+being)?|will\s+(?:{_RETRACT_ADV_RE}\s+){{0,1}}be|must\s+be|should\s+be)\s+"
        rf"(?:{_RETRACT_ADV_RE}\s+){{0,3}}(?:retracted|withdrawn)\b{_ATTRIBUTIVE_AFTER_RE}",
        re.I,
    ),
    # 2. Passive retraction/withdrawal of "the <paper>" at clause start OR explicitly attributed to authors / arXiv / error
    re.compile(
        rf"(?:^|[.!?;]\s+|[:\[]\s*)the\s+{_PAPER_NOUN_RE}\s+"
        rf"(?:has\s+(?:{_RETRACT_ADV_RE}\s+){{0,2}}been|was|is(?:\s+being)?|will\s+(?:{_RETRACT_ADV_RE}\s+){{0,1}}be)\s+"
        rf"(?:{_RETRACT_ADV_RE}\s+){{0,3}}(?:retracted|withdrawn)\b{_ATTRIBUTIVE_AFTER_RE}"
        rf"|\bthe\s+{_PAPER_NOUN_RE}\s+"
        rf"(?:has\s+(?:{_RETRACT_ADV_RE}\s+){{0,2}}been|was|is(?:\s+being)?|will\s+(?:{_RETRACT_ADV_RE}\s+){{0,1}}be)\s+"
        rf"(?:{_RETRACT_ADV_RE}\s+){{0,3}}(?:retracted|withdrawn)\s+"
        rf"(?:by\s+(?:the\s+|its\s+)?authors?|from\s+(?:arxiv|consideration|publication|the\s+proceedings)|due\s+to)\b",
        re.I,
    ),
    # 3. Active first-person ("we" / "(the) author(s)") withdrawing/retracting THIS / OUR / THE paper or release (incl. past tense "withdrew", "have since withdrawn", "decided to formally withdraw")
    re.compile(
        rf"\b(?:we|(?:the\s+)?authors?)\s+"
        rf"(?:(?:{_RETRACT_ADV_RE}|must|should|will|shall|is|are|has|have|were|was|been)\s+){{0,4}}"
        rf"(?:{_DECIDE_TO_RE})?"
        rf"{_ACTIVE_WITHDRAW_VERB_RE}\s+"
        rf"(?:this|our|the)\s+{_RELEASE_NOUN_RE}\b",
        re.I,
    ),
    # 4. Active announcement or explicit decision of retraction/withdrawal of THIS / OUR / THE paper or release
    re.compile(
        rf"\b(?:we|(?:the\s+)?authors?)\s+"
        rf"(?:(?:{_RETRACT_ADV_RE}|is|are|has|have|will|must)\s+){{0,3}}"
        rf"(?:announc(?:es?|ed|ing)|issu(?:es?|ed|ing)|request(?:s|ed|ing)?)\s+"
        rf"(?:a\s+|the\s+|this\s+|our\s+)?(?:{_RETRACT_ADV_RE}\s+){{0,1}}(?:retraction|withdrawal)\s+(?:of|for)\s+"
        rf"(?:this|our|the)\s+{_RELEASE_NOUN_RE}\b"
        rf"|\b(?:our|the\s+authors['’]?)\s+(?:{_RETRACT_ADV_RE}\s+){{0,1}}(?:decision|request)\s+to\s+"
        rf"(?:{_RETRACT_ADV_RE}\s+){{0,2}}{_ACTIVE_WITHDRAW_VERB_RE}\s+(?:this|our|the)\s+{_RELEASE_NOUN_RE}\b",
        re.I,
    ),
    # 5. Anchored arXiv/editorial withdrawal or retraction notice (sentence/clause start or bracketed/parenthesized tag; never matches "We study papers withdrawn by the authors")
    re.compile(
        rf"(?:^|[.!?;]\s+|[:\[]\s*)(?:"
        rf"(?:{_RETRACT_ADV_RE}\s+){{0,2}}(?:retracted|withdrawn)(?:\s+by\s+(?:the\s+)?authors?|\s*[:\]\-–—.!?;]|\s+due\s+to|\s+from\s+arxiv|\s*$)"
        rf"|{_PAPER_NOUN_RE}\s+(?:(?:has\s+(?:{_RETRACT_ADV_RE}\s+){{0,2}}been|was|is)\s+)?(?:{_RETRACT_ADV_RE}\s+){{0,2}}(?:retracted|withdrawn)\b{_ATTRIBUTIVE_AFTER_RE}"
        rf"|(?:retraction|withdrawal)\s+notice\b"
        rf"|notice\s+of\s+(?:retraction|withdrawal)\b"
        rf")|[\(\[]\s*(?:{_RETRACT_ADV_RE}\s+){{0,1}}(?:retracted|withdrawn)(?:\s+by\s+(?:the\s+)?authors?)?\s*[\)\]]",
        re.I,
    ),
)
PAPER_PDF_MODELS_CTX_VERSION = 15


def _is_paper_self_retracted(text):
    """Return True iff text contains an explicit self-retraction/withdrawal statement for THIS paper (avoiding false positives on meta-studies of other retracted papers)."""
    norm = re.sub(r"\s+", " ", str(text or "")).strip()
    if not norm:
        return False
    return any(rx.search(norm) for rx in _PAPER_SELF_RETRACT_RES)


def _parse_valid_iso_date(raw, max_date=None):
    """Parse a strict calendar-valid YYYY-MM-DD date or full ISO-8601 timestamp (UTC-normalized when tz-aware); reject invalid dates ('2026-13-40'), trailing junk ('2026-12-25junk'), and far-future bogus dates."""
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            datetime.strptime(s, "%Y-%m-%d").date()
        except ValueError:
            return ""
        d = s
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?", s):
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
        except ValueError:
            return ""
        d = dt.date().isoformat()
    else:
        return ""
    if max_date and d > max_date:
        return ""
    return d


def _is_sentence_end_dot(text, i):
    """Fail-closed allowlist for true sentence-terminating periods.
    ONLY allows '.' preceded by a standalone purely-lowercase word of >=4 letters with a vowel
    (automatically rejecting ALL capitalized abbreviations like Govt., Intl., U.S., Ph.D., Dr., Fig.,
    all 1-3 letter abbreviations like e.g., i.e., vs., al., and all dotted initialisms)
    and followed by end-of-text or whitespace + an uppercase sentence start."""
    if text[i] != ".":
        return False
    n = len(text)
    if i + 1 < n and not text[i + 1].isspace():
        return False
    # Scan back over the contiguous non-whitespace token immediately before '.'
    k = i - 1
    while k >= 0 and not text[k].isspace() and text[k] not in "([{\"'":
        k -= 1
    tok = text[k + 1 : i]
    # Strict allowlist: purely lowercase ASCII letters, len >= 4, contains a vowel, not a known lowercase abbrev
    if len(tok) < 4 or not tok.isascii() or not tok.isalpha() or not tok.islower():
        return False
    if not any(c in "aeiouy" for c in tok) or tok in _LOWER_ABBREV_WORDS:
        return False
    j = i + 1
    while j < n and text[j].isspace():
        j += 1
    if j < n and not text[j].isupper():
        return False
    return True


def _is_sentence_end_punct(text, i):
    ch = text[i]
    if ch == ".":
        return _is_sentence_end_dot(text, i)
    if ch in "!?":
        n = len(text)
        if i + 1 < n and not text[i + 1].isspace():
            return False
        j = i + 1
        while j < n and text[j].isspace():
            j += 1
        if j < n and not text[j].isupper():
            return False
        return True
    return False


def _find_sentence_bounds(text, start_idx, end_idx, max_back=2000, max_fwd=400):
    """Locate the true full sentence [s_start, s_end] containing [start_idx, end_idx].
    Uses fail-closed allowlist punctuation detection (never splits on newlines, semicolons, capitalized abbreviations like Govt./Intl./U.S./Ph.D.,
    short abbreviations, or lowercase continuations); returns (None, None) fail-closed if sentence bounds exceed limits."""
    scan_lo = max(0, start_idx - max_back)
    s_start = None
    for i in range(start_idx - 1, scan_lo - 1, -1):
        if _is_sentence_end_punct(text, i):
            s_start = i + 1
            break
    if s_start is None:
        if scan_lo == 0:
            s_start = 0
        else:
            return None, None

    scan_hi = min(len(text), end_idx + max_fwd)
    s_end = None
    for i in range(end_idx, scan_hi):
        if (i == end_idx and text[i] == "." and (i + 1 >= len(text) or text[i + 1].isspace())) or _is_sentence_end_punct(text, i):
            s_end = i
            break
    if s_end is None:
        if scan_hi == len(text):
            s_end = len(text)
        else:
            return None, None
    return s_start, s_end


def _is_author_release_url_context(text, start_idx, end_idx):
    """Require the ENTIRE verified pre-URL sentence (normalizing line-wraps & spaces, NEVER truncating or splitting on newlines)
    to fullmatch an explicit first-person author-release clause, ZERO false-attribution/disavowal cues in the preceding 320 chars,
    AND zero negation/unauthorized/third-party/comparison/evaluation/teacher/judge framing in the sentence."""
    s_start, s_end = _find_sentence_bounds(text, start_idx, end_idx)
    if s_start is None or s_end is None:
        return False
    if s_start > 0:
        pre_wide = re.sub(r"\s+", " ", text[max(0, start_idx - 320) : s_start])
        if _PDF_DISAVOWAL_PREFIX_RE.search(pre_wide) or _is_paper_self_retracted(pre_wide):
            return False
    pre = re.sub(r"\s+", " ", text[s_start:start_idx]).strip()
    post = re.sub(r"\s+", " ", text[end_idx:s_end]).strip()
    if not pre:
        return False
    pre_for_match = pre + (" " if pre[-1] not in ":([/" else "")
    local_ctx = f"{pre} {post}".strip()
    if _PDF_NEGATION_RE.search(local_ctx) or _PDF_CITED_TEACHER_RE.search(local_ctx):
        return False
    return bool(_PDF_RELEASE_CTX_RE.fullmatch(pre_for_match))


def extract_hf_links_from_pdf_bytes(pdf_bytes):
    """Extract deduplicated HF dataset & author-released model repo IDs from PDF /URI annotations and bounded FlateDecode streams.
    Returns {'datasets': [did, ...], 'models': [mid, ...]}.
    For models, ONLY extracts from pre-References decoded text streams with affirmative author-release context (NEVER context-free /URI or bibliography)."""
    if not isinstance(pdf_bytes, (bytes, bytearray)) or not pdf_bytes:
        return {"datasets": [], "models": [], "retracted": False}
    import zlib
    datasets = []
    models = []
    seen_ds = set()
    seen_m = set()

    def _collect_datasets(text):
        for m in _HF_DS_URL_RE.finditer(text):
            did = m.group(1).rstrip(".,;:)]}>")
            if "/" in did:
                nk = norm_id_key(did)
                if nk not in seen_ds:
                    seen_ds.add(nk)
                    datasets.append(did)

    def _collect_models(text):
        for m in _HF_MODEL_URL_RE.finditer(text):
            rid = m.group(1).rstrip(".,;:)]}>")
            if "/" not in rid:
                continue
            prefix = rid.split("/", 1)[0].lower()
            if prefix in _HF_NON_MODEL_PREFIXES:
                continue
            url_end = m.start(1) + len(rid)
            if not _is_author_release_url_context(text, m.start(), url_end):
                continue
            nk = rid.lower()
            if nk not in seen_m:
                seen_m.add(nk)
                models.append(rid)

    # 1. Direct PDF /URI annotations -> datasets ONLY (bare /URI annotations lack sentence context to distinguish released vs cited models!)
    for m in re.finditer(rb"/URI\s*\(([^)]{1,300})\)", pdf_bytes):
        url_txt = m.group(1).decode("latin1", errors="ignore")
        _collect_datasets(url_txt)

    # 2. Bounded FlateDecode streams (first 60 streams, <= 512 KB decompressed each)
    streams_checked = 0
    seen_references = False
    pdf_retracted = False
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        if streams_checked >= 60:
            break
        raw_s = m.group(1)
        if len(raw_s) > 1024 * 1024:
            continue
        streams_checked += 1
        try:
            dobj = zlib.decompressobj()
            dec = dobj.decompress(raw_s, 512 * 1024)
            dec_txt = dec.decode("latin1", errors="ignore")
            if "huggingface.co/" in dec_txt:
                _collect_datasets(dec_txt)
            if not seen_references:
                ref_m = _PDF_REFERENCES_HEADING_RE.search(dec_txt)
                if ref_m:
                    seen_references = True
                    pre_ref_txt = dec_txt[:ref_m.start()]
                else:
                    pre_ref_txt = dec_txt
                if _is_paper_self_retracted(pre_ref_txt):
                    pdf_retracted = True
                    models.clear()
                    seen_m.clear()
                elif not pdf_retracted and "huggingface.co/" in pre_ref_txt:
                    _collect_models(pre_ref_txt)
        except Exception:
            continue
    return {"datasets": [] if pdf_retracted else datasets, "models": [] if pdf_retracted else models, "retracted": bool(pdf_retracted)}


def extract_hf_datasets_from_pdf_bytes(pdf_bytes):
    """Backward-compatible wrapper returning deduplicated HF dataset repo IDs from PDF bytes."""
    return extract_hf_links_from_pdf_bytes(pdf_bytes)["datasets"]


def _is_valid_pdf_link_cache_entry(ent, now_ts):
    """Shared validator for PAPER_DS_LINK_CACHE entries across model and dataset discovery."""
    return (
        isinstance(ent, dict)
        and ent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
        and (now_ts - float(ent.get("ts") or 0)) < 7 * 86400.0
        and isinstance(ent.get("datasets"), list)
        and isinstance(ent.get("models"), list)
        and isinstance(ent.get("retracted"), bool)
        and int(ent.get("modelsCtxVersion") or 0) >= PAPER_PDF_MODELS_CTX_VERSION
    )


def _build_pdf_link_cache_entry(extracted, now_ts):
    """Shared writer for PAPER_DS_LINK_CACHE so dataset & model scans persist identical versioned retraction/link fields."""
    retracted = bool(extracted.get("retracted"))
    return {
        "ts": now_ts,
        "schemaVersion": HF_CACHE_SCHEMA_VERSION,
        "modelsCtxVersion": PAPER_PDF_MODELS_CTX_VERSION,
        "datasets": [] if retracted else list(extracted.get("datasets") or []),
        "models": [] if retracted else list(extracted.get("models") or []),
        "retracted": retracted,
    }


def nominate_paper_linked_models(methods_history, hf_daily_early, now_ts):
    """Channel D (pre-selection): nominate author-controlled paper-released HF models BEFORE model ranking/caps.
    - Accepts BOTH arXiv URLs and HF Daily Papers URLs (https://huggingface.co/papers/<id>).
    - Reads cached PDF extractions from PAPER_DS_LINK_CACHE (treats legacy entries missing 'models' or modelsCtxVersion<2 as cache miss!).
    - Applies strict author-release context checking on summary URLs and harvests official HF Daily Papers linkedModels.
    - Never uses standalone repo-side arXiv tags as proof (requires an author-controlled paper link)."""
    now_utc = datetime.now(timezone.utc)
    cutoff_30 = (now_utc - timedelta(days=30)).strftime("%Y-%m-%d")
    max_valid_date = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    pdf_cache = load_ttl_cache(PAPER_DS_LINK_CACHE)
    pdf_dirty = False

    papers_by_ax = {}
    # Combine HF Daily Papers (Step 1) + saved rolling methods history (merge duplicate ax_id so linkedModels/summary/title are never dropped!)
    sources = list(hf_daily_early or [])
    if isinstance(methods_history, dict):
        sources.extend(methods_history.values())
    elif isinstance(methods_history, list):
        sources.extend(methods_history)
    for item in sources:
        if not isinstance(item, dict):
            continue
        ax_id = str(item.get("arxivId") or "").strip()
        if not re.fullmatch(r"\d{4}\.\d{4,5}", ax_id):
            link = str(item.get("link") or "")
            am = re.search(r"(?:arxiv\.org/abs/|huggingface\.co/papers/)(\d{4}\.\d{4,5})", link)
            if not am:
                continue
            ax_id = am.group(1)
        pdate = _parse_valid_iso_date(item.get("date"), max_date=max_valid_date)
        linked_models = [
            str(x).strip() for x in (item.get("linkedModels") or [])
            if isinstance(x, str) and "/" in x and x.strip().split("/", 1)[0].lower() not in _HF_NON_MODEL_PREFIXES
        ]
        title_s = str(item.get("title") or "").strip()
        summ_s = str(item.get("summary") or "").strip()
        prev_p = papers_by_ax.get(ax_id)
        if prev_p is None:
            papers_by_ax[ax_id] = {
                "arxivId": ax_id,
                "title": title_s,
                "titles": [title_s] if title_s else [],
                "summary": summ_s,
                "summaries": [summ_s] if summ_s else [],
                "link": f"https://arxiv.org/abs/{ax_id}",
                "date": pdate,
                "linkedModels": list(dict.fromkeys(linked_models)),
            }
        else:
            if title_s and title_s not in prev_p["titles"]:
                prev_p["titles"].append(title_s)
                if not prev_p["title"]:
                    prev_p["title"] = title_s
            if summ_s and summ_s not in prev_p["summaries"]:
                prev_p["summaries"].append(summ_s)
                if not prev_p["summary"]:
                    prev_p["summary"] = summ_s
            if pdate and pdate > prev_p["date"]:
                prev_p["date"] = pdate
            for lm in linked_models:
                if lm not in prev_p["linkedModels"]:
                    prev_p["linkedModels"].append(lm)
    papers = sorted(
        (p for p in papers_by_ax.values() if p["date"] and p["date"] >= cutoff_30),
        key=lambda p: (p["date"], p["arxivId"]),
        reverse=True,
    )

    nominations = {}

    def _matched_paper_title(short, p_item):
        for t in (p_item.get("titles") or ([p_item["title"]] if p_item.get("title") else [])):
            if _paper_title_matches_repo_name(short, t):
                return t
        return None

    def _add_nomination(rid, p_item, official_dp=False, title_override=None):
        rk = rid.lower()
        cand = {
            "id": rid,
            "arxivId": p_item["arxivId"],
            "title": title_override if title_override is not None else p_item["title"],
            "summary": p_item["summary"],
            "link": p_item["link"],
            "date": p_item["date"],
            "officialDailyPaper": bool(official_dp),
        }
        existing = nominations.get(rk)
        if existing is None:
            nominations[rk] = {**cand, "papers": [cand]}
            return
        papers_list = existing.setdefault("papers", [{k: v for k, v in existing.items() if k != "papers"}])
        seen_p = {(x.get("arxivId"), bool(x.get("officialDailyPaper"))) for x in papers_list}
        if (cand["arxivId"], cand["officialDailyPaper"]) not in seen_p:
            papers_list.append(cand)
        if cand["officialDailyPaper"] and not existing.get("officialDailyPaper"):
            existing.update(cand)
            existing["papers"] = papers_list

    pdf_scans_used = 0
    for p in papers:
        ax_id = p["arxivId"]
        summaries_list = p.get("summaries") or ([p["summary"]] if p.get("summary") else [])
        titles_list = p.get("titles") or ([p["title"]] if p.get("title") else [])
        if any(_is_paper_self_retracted(s) for s in summaries_list) or any(_is_paper_self_retracted(t) for t in titles_list):
            continue

        # Resolve cached or bounded PDF scan BEFORE emitting any nomination so PDF-only retraction vetoes linkedModels & summaries too!
        ent = pdf_cache.get(ax_id) if isinstance(pdf_cache, dict) else None
        pdf_retracted = False
        if _is_valid_pdf_link_cache_entry(ent, now_ts):
            cand_models = ent["models"]
            pdf_retracted = bool(ent["retracted"])
        elif pdf_scans_used < MAX_PAPER_PDF_SCANS and SCHEDULER.phase_remaining(MODELS_MIN_REMAINING_S) > 4.0:
            pdf_scans_used += 1
            try:
                pdf_bytes = SCHEDULER.fetch(
                    f"https://arxiv.org/pdf/{ax_id}",
                    timeout=8, use_memo=False, min_remaining=MODELS_MIN_REMAINING_S, optional=True, max_bytes=PAPER_PDF_MAX_BYTES,
                )
                extracted = extract_hf_links_from_pdf_bytes(pdf_bytes)
                entry = _build_pdf_link_cache_entry(extracted, now_ts)
                pdf_cache[ax_id] = entry
                pdf_dirty = True
                pdf_retracted = entry["retracted"]
                cand_models = entry["models"]
            except Exception:
                cand_models = []
        else:
            cand_models = []

        if pdf_retracted:
            continue

        # 0. Official HF Daily Papers linked models (structured Hub linkage, still corroborated by title & date!)
        for rid in p.get("linkedModels") or ():
            short = rid.split("/", 1)[1]
            mt = _matched_paper_title(short, p)
            if mt is not None and not MODEL_EXCLUDE_RE.search(short):
                _add_nomination(rid, p, official_dp=True, title_override=mt)

        # 1. Harvest explicit author-release HF model links independently from EACH distinct summary for this arXiv ID (never concatenating!)
        for summ_txt in summaries_list:
            for m in _HF_MODEL_URL_RE.finditer(summ_txt):
                rid = m.group(1).rstrip(".,;:)]}>")
                if "/" not in rid or rid.split("/", 1)[0].lower() in _HF_NON_MODEL_PREFIXES:
                    continue
                url_end = m.start(1) + len(rid)
                if not _is_author_release_url_context(summ_txt, m.start(), url_end):
                    continue
                short = rid.split("/", 1)[1]
                mt = _matched_paper_title(short, p)
                if mt is not None and not MODEL_EXCLUDE_RE.search(short):
                    _add_nomination(rid, p, official_dp=False, title_override=mt)

        # 2. PDF-extracted models (already verified & non-retracted above)
        for rid in cand_models:
            if "/" not in rid:
                continue
            short = rid.split("/", 1)[1]
            mt = _matched_paper_title(short, p)
            if mt is not None and not MODEL_EXCLUDE_RE.search(short):
                _add_nomination(rid, p, official_dp=False, title_override=mt)

    if pdf_dirty:
        save_atomic_json(PAPER_DS_LINK_CACHE, pdf_cache)
    return nominations


def _paper_title_matches_repo_name(short, paper_title):
    """Return True if a distinctive token from the HF repo name appears in the paper title."""
    title_l = str(paper_title or "").lower()
    candidates = [str(short or "").lower()]
    for tok in re.split(r"[^a-z0-9]+", str(short or "").lower()):
        if len(tok) >= 4 and tok not in _PAPER_DS_GENERIC_TOKENS:
            candidates.append(tok)
    for tok in dict.fromkeys(candidates):
        if len(tok) >= 4 and tok not in _PAPER_DS_GENERIC_TOKENS:
            if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", title_l):
                return True
    return False


def _paper_dataset_matches_paper(did, paper_title, arxiv_id, ds_info, paper_date):
    """Verify a HF dataset found in a paper PDF actually belongs to THIS paper (not an older cited upstream dataset)."""
    if not isinstance(ds_info, dict) or "/" not in str(did or ""):
        return False
    tags = ds_info.get("tags") if isinstance(ds_info.get("tags"), list) else []
    ax_tag = f"arxiv:{str(arxiv_id or '').strip().lower()}"
    has_arxiv_tag = any(isinstance(t, str) and t.strip().lower() == ax_tag for t in tags)
    if has_arxiv_tag:
        return True

    # Require date proximity: createdAt within [paper_date - 90d, paper_date + 30d] and calendar/future-valid
    max_valid_date = (datetime.now(timezone.utc) + timedelta(days=2)).strftime("%Y-%m-%d")
    ds_created = _parse_valid_iso_date(ds_info.get("createdAt") or ds_info.get("lastModified"), max_date=max_valid_date)
    p_date = _parse_valid_iso_date(paper_date, max_date=max_valid_date)
    if not (ds_created and p_date):
        return False
    try:
        dt_ds = datetime.strptime(ds_created, "%Y-%m-%d").date()
        dt_p = datetime.strptime(p_date, "%Y-%m-%d").date()
        delta_days = (dt_ds - dt_p).days
        if not (-90 <= delta_days <= 30):
            return False
    except ValueError:
        return False

    # Require distinctive repo-name token match against paper title
    short = did.split("/", 1)[1]
    return _paper_title_matches_repo_name(short, paper_title)


def discover_paper_linked_datasets(
    methods, existing_ds_ids, existing_bench_ids, health=None, rejected_ds_ids=None,
):
    """Extract and verify Hugging Face datasets explicitly released in recent method-paper arXiv PDFs.
    - Bounded by MAX_PAPER_PDF_SCANS & MAX_PAPER_DS_VERIFY with 7-day PDF scan cache.
    - Admits verified open-license datasets normally; admits genuinely undeclared-license paper datasets
      with license='未声明' & licenseVerified=False; strictly rejects restrictive/non-open licenses and empty repos."""
    t0 = time.time()
    now_ts = time.time()
    now_utc = datetime.now(timezone.utc)
    cutoff_30 = (now_utc - timedelta(days=30)).strftime("%Y-%m-%d")
    max_valid_date = (now_utc + timedelta(days=2)).strftime("%Y-%m-%d")
    seen_ds = {norm_id_key(x) for x in (existing_ds_ids or ())}
    seen_bench = {norm_id_key(x) for x in (existing_bench_ids or ())}
    auth_rejected = {norm_id_key(x) for x in (rejected_ds_ids or ())}

    pdf_cache = load_ttl_cache(PAPER_DS_LINK_CACHE)
    pdf_dirty = False
    linked_cache = load_ttl_cache(HF_DS_LINKED_CACHE)
    linked_dirty = False

    tel = {
        "papersChecked": 0, "pdfScanned": 0, "linksFound": 0,
        "verified": 0, "admitted": 0, "admittedUndeclared": 0, "rejected": 0, "transientErrors": 0,
    }

    # Collect recent arXiv method papers newest-first
    arxiv_papers = []
    seen_ax = set()
    for m in (methods or []):
        if not isinstance(m, dict):
            continue
        link = str(m.get("link") or "")
        am = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", link)
        if not am:
            continue
        ax_id = am.group(1)
        pdate = _parse_valid_iso_date(m.get("date"), max_date=max_valid_date)
        if not pdate or pdate < cutoff_30 or ax_id in seen_ax:
            continue
        title_s = str(m.get("title") or "")
        summ_s = str(m.get("summary") or "")
        if _is_paper_self_retracted(title_s) or _is_paper_self_retracted(summ_s):
            continue
        seen_ax.add(ax_id)
        arxiv_papers.append({
            "arxivId": ax_id,
            "title": title_s,
            "link": f"https://arxiv.org/abs/{ax_id}",
            "date": pdate,
            "stage": str(m.get("stage") or ""),
        })
    arxiv_papers.sort(key=lambda p: (p["date"], p["arxivId"]), reverse=True)

    pdf_scans_used = 0
    verify_budget = {"used": 0, "limit": MAX_PAPER_DS_VERIFY}
    out = []

    for p in arxiv_papers:
        if SCHEDULER.phase_remaining(2.0) < 2.0:
            break
        ax_id = p["arxivId"]
        tel["papersChecked"] += 1
        ent = pdf_cache.get(ax_id) if isinstance(pdf_cache, dict) else None
        if _is_valid_pdf_link_cache_entry(ent, now_ts):
            if ent["retracted"]:
                continue
            cand_dids = ent["datasets"]
        else:
            if pdf_scans_used >= MAX_PAPER_PDF_SCANS:
                continue
            pdf_scans_used += 1
            tel["pdfScanned"] += 1
            try:
                pdf_bytes = SCHEDULER.fetch(
                    f"https://arxiv.org/pdf/{ax_id}",
                    timeout=8, use_memo=False, min_remaining=2.0, optional=True, max_bytes=PAPER_PDF_MAX_BYTES,
                )
                extracted_links = extract_hf_links_from_pdf_bytes(pdf_bytes)
                entry = _build_pdf_link_cache_entry(extracted_links, now_ts)
                pdf_cache[ax_id] = entry
                pdf_dirty = True
                if entry["retracted"]:
                    continue
                cand_dids = entry["datasets"]
            except Exception:
                tel["transientErrors"] += 1
                continue

        if not cand_dids:
            continue
        tel["linksFound"] += len(cand_dids)
        # Prioritize title-matching candidates first & skip obvious benchmark/noise repos BEFORE burning HF API budget
        ordered_cands = sorted(
            cand_dids,
            key=lambda x: 0 if ("/" in x and _paper_title_matches_repo_name(x.split("/", 1)[1], p["title"])) else 1,
        )

        for did in ordered_cands:
            nk = norm_id_key(did)
            if nk in seen_ds or nk in seen_bench or nk in auth_rejected:
                continue
            org, short = did.split("/", 1)
            if is_benchmark_repo(short) or DATASET_NOISE_RE.search(short) or OFF_TOPIC_RE.search(short):
                tel["rejected"] += 1
                continue
            info, dst, mutated = _fetch_linked_dataset_detail(
                did, linked_cache, now_ts, min_remaining=2.0, http_budget=verify_budget,
            )
            if mutated:
                linked_dirty = True
            if dst == "budget_skipped":
                continue
            if dst in ("rate_limited", "transient_err"):
                tel["transientErrors"] += 1
                continue
            if not info or dst != "ok":
                tel["rejected"] += 1
                continue
            tel["verified"] += 1

            tags = info.get("tags") if isinstance(info.get("tags"), list) else []
            if is_benchmark_repo(short, tags):
                tel["rejected"] += 1
                continue
            if not _has_dataset_data_files(info):
                tel["rejected"] += 1
                continue
            if not _paper_dataset_matches_paper(info["id"], p["title"], ax_id, info, p["date"]):
                tel["rejected"] += 1
                continue

            lic, is_open = extract_verified_license(info)
            if is_open:
                lic_verified = True
            elif _is_license_undeclared(info):
                lic = "未声明"
                lic_verified = False
            else:
                # Explicitly declared restrictive/non-open license -> reject!
                tel["rejected"] += 1
                continue

            seen_ds.add(nk)
            tel["admitted"] += 1
            if not lic_verified:
                tel["admittedUndeclared"] += 1
            likes = _safe_int(info.get("likes"))
            downloads = _safe_int(info.get("downloads"))
            created = str(info.get("createdAt") or info.get("lastModified") or p["date"])[:10]
            ctx_text = f"{short} {p['title']}"
            use = (
                "RL / Agent"
                if (p["stage"] == "rl" or re.search(r"\b(?:rl|rlvr|rlhf|grpo|dpo|agent|terminal|swe|preference|verifiable)\b", ctx_text, re.I))
                else ("SFT / 推理" if (p["stage"] in ("sft", "midtrain") or re.search(r"post-training|continual|reason|cot|sft|instruct|think|code|synthetic|chat|distill", ctx_text, re.I)) else "预训练")
            )
            note_str = (
                f"方法论文公开配套数据集（arXiv:{ax_id}）"
                if lic_verified
                else f"方法论文公开配套数据集（arXiv:{ax_id} · 协议未声明）"
            )
            out.append({
                "id": info["id"],
                "slug": "d-" + norm_key(info["id"])[:28],
                "name": info["id"].split("/", 1)[1],
                "org": info["id"].split("/", 1)[0],
                "use": use,
                "scale": _format_hf_size_category(tags),
                "note": note_str,
                "releaseDate": created,
                "license": lic,
                "licenseVerified": lic_verified,
                "paperLinked": True,
                "paperArxivId": ax_id,
                "likes": likes,
                "downloads": downloads,
                "hfUrl": f"https://huggingface.co/datasets/{info['id']}",
                "hfVerified": True,
                "reportUrl": p["link"],
                "reportLabel": f"arXiv:{ax_id}",
            })

    if pdf_dirty:
        save_atomic_json(PAPER_DS_LINK_CACHE, pdf_cache)
    if linked_dirty:
        save_atomic_json(HF_DS_LINKED_CACHE, linked_cache)
    if health is not None:
        st = ("partial" if tel["admitted"] > 0 else "degraded") if (tel["transientErrors"] > 0 and tel["pdfScanned"] > 0) else "ok"
        health["paper_linked_datasets"] = {"status": st, "elapsedSec": round(time.time() - t0, 2), **tel, "error": ""}
    return out


def discover_trending_datasets(existing_ids, benchmark_ids=None):
    """Backward-compatible wrapper returning discovered training datasets."""
    ds, _ = discover_datasets_and_benchmarks(existing_ids, benchmark_ids or ())
    return ds


def fetch_arxiv_query(search_query, now_ts, sort_by="submittedDate", max_results=16, cache_ttl_s=0, cache_dict=None):
    """Unified serialized arXiv Atom query via SCHEDULER (3s start-to-start spacing) with error vs zero-result distinction."""
    ckey = hashlib.sha1(f"{sort_by}|{max_results}|{search_query}".encode("utf-8")).hexdigest()[:16]
    if isinstance(cache_dict, dict) and ckey in cache_dict:
        ent = cache_dict[ckey]
        ttl = 1200 if ent.get("status") == "error" else cache_ttl_s
        if ttl > 0 and (now_ts - float(ent.get("ts") or 0)) < ttl:
            return list(ent.get("rows") or []), ent.get("status", "ok")

    url = "https://export.arxiv.org/api/query?" + urlencode({
        "search_query": search_query,
        "sortBy": sort_by,
        "sortOrder": "descending",
        "max_results": max_results,
    })
    try:
        xml_txt = fetch_text(url, timeout=14)
    except Exception as exc:
        if isinstance(cache_dict, dict):
            cache_dict[ckey] = {"ts": now_ts, "status": "error", "error": str(exc)[:100], "rows": []}
        return [], "error"

    if not xml_txt or "<feed" not in xml_txt.lower():
        if isinstance(cache_dict, dict):
            cache_dict[ckey] = {"ts": now_ts, "status": "error", "error": "empty_or_non_atom_body", "rows": []}
        return [], "error"

    try:
        ET.fromstring(xml_txt.strip().encode("utf-8", errors="ignore"))
    except ET.ParseError:
        if isinstance(cache_dict, dict):
            cache_dict[ckey] = {"ts": now_ts, "status": "error", "error": "xml_parse_error", "rows": []}
        return [], "error"

    rows = parse_xml_feed(xml_txt, "arXiv", now_ts, limit=max_results)
    out = []
    for r in rows:
        link = re.sub(r"^http://arxiv\.org/", "https://arxiv.org/", r.get("link", ""))
        link = re.sub(r"v\d+$", "", link)
        if not safe_url(link):
            continue
        r["link"] = link
        r["sourceKind"] = "paper"
        r["signal"] = 0
        r["signalText"] = ""
        out.append(r)

    status = "ok" if out else "empty_valid"
    if isinstance(cache_dict, dict) and cache_ttl_s > 0:
        cache_dict[ckey] = {"ts": now_ts, "status": status, "rows": out}
    return out, status


def fetch_arxiv_recent_with_status(search_query, explicit_kind, now_ts, max_results=16):
    """Real-time arXiv Atom API search returning (rows, status) so callers distinguish error vs empty_valid."""
    rows, status = fetch_arxiv_query(search_query, now_ts, sort_by="submittedDate", max_results=max_results)
    for r in rows:
        r["explicitKind"] = explicit_kind
    return rows, status


def fetch_arxiv_recent(search_query, explicit_kind, now_ts, max_results=16):
    """Backward-compatible wrapper returning rows only."""
    rows, _ = fetch_arxiv_recent_with_status(search_query, explicit_kind, now_ts, max_results=max_results)
    return rows


ARXIV_STAGE_QUERIES = {
    "data": 'cat:(cs.CL OR cs.LG) AND (ti:"data mixing" OR ti:"data curation" OR ti:"data filtering" OR ti:"synthetic data" OR ti:"deduplication" OR ti:"data selection" OR ti:"data quality" OR ti:"training data" OR ti:"pretraining data" OR ti:"data pruning" OR ti:"data synthesis" OR ti:"corpus") AND (abs:"language model" OR abs:LLM OR abs:pretraining)',
    "midtrain": 'cat:(cs.CL OR cs.LG) AND (ti:"mid-training" OR ti:"midtraining" OR ti:"continued pretraining" OR ti:"continual pretraining" OR ti:"continual learning" OR ti:"context extension" OR ti:"long-context extension" OR ti:"catastrophic forgetting" OR ti:"annealing" OR ti:"RoPE") AND (abs:"language model" OR abs:LLM)',
    "system": 'cat:(cs.CL OR cs.LG OR cs.DC) AND (ti:FP8 OR ti:FP4 OR ti:MXFP4 OR ti:FlashAttention OR ti:"distributed training" OR ti:"asynchronous RL" OR ti:"training-inference" OR ti:"pipeline parallel") AND (abs:"language model" OR abs:LLM OR abs:transformer)',
    "sft": 'cat:(cs.CL OR cs.LG) AND (ti:"supervised fine-tuning" OR ti:"instruction tuning" OR ti:"on-policy distillation" OR ti:"self-distillation" OR ti:"reasoning distillation") AND (abs:"language model" OR abs:LLM)',
    "rl": 'cat:(cs.CL OR cs.LG) AND (ti:GRPO OR ti:RLVR OR ti:DAPO OR ti:GSPO OR ti:"verifiable reward" OR ti:"reward hacking" OR ti:"agentic RL") AND (abs:"language model" OR abs:LLM)',
    "pretrain": 'cat:(cs.CL OR cs.LG) AND (ti:pretraining OR ti:"scaling law" OR ti:"mixture of experts" OR ti:tokenizer OR ti:"muon" OR ti:"sparse attention") AND (abs:"language model" OR abs:LLM)',
}


def compute_methods_matrix(items, today_bjt):
    """Return {stage: [count_0_14, count_15_29, count_30_89, count_90_179]} across all 6 stages."""
    mat = {st: [0, 0, 0, 0] for st in METHOD_STAGES}
    for x in items:
        st = x.get("stage")
        if st not in mat:
            continue
        try:
            age = (today_bjt - datetime.strptime(str(x.get("date") or "")[:10], "%Y-%m-%d").date()).days
        except Exception:
            continue
        if 0 <= age <= 14:
            mat[st][0] += 1
        elif 15 <= age <= 29:
            mat[st][1] += 1
        elif 30 <= age <= 89:
            mat[st][2] += 1
        elif 90 <= age <= 179:
            mat[st][3] += 1
    return mat


def fetch_gap_filling_arxiv_methods(history_dict, now_ts, today_bjt, max_queries=MAX_ARXIV_GAP_QUERIES, min_per_cell=3, cache_path=ARXIV_CACHE_FILE):
    """Adaptively backfill ONLY under-populated (stage, window) cells using serialized cached arXiv date-range queries.
    Bounded by max_queries per run and global deadline so daily runs stay fast and self-heal over 1-2 runs."""
    mat = compute_methods_matrix(history_dict.values(), today_bjt)
    windows = (
        (1, 15, 29),
        (2, 30, 89),
        (3, 90, 179),
    )
    deficits = []
    for st in METHOD_STAGES:
        for w_idx, lo, hi in windows:
            cnt = mat[st][w_idx]
            if cnt < min_per_cell:
                deficits.append((cnt, st, w_idx, lo, hi))
    deficits.sort(key=lambda x: (x[0], x[2]))
    if not deficits:
        return [], {"queriesRun": 0, "queriesOk": 0, "queriesEmpty": 0, "queriesError": 0, "queryStatuses": [], "deficitsBefore": 0, "rowsAdded": 0}

    arxiv_cache = load_ttl_cache(cache_path)
    out = []
    ran = 0
    ok_cnt = 0
    empty_cnt = 0
    err_cnt = 0
    q_statuses = []
    for cnt, st, w_idx, lo, hi in deficits:
        if ran >= max_queries or SCHEDULER.remaining() < 22.0:
            break
        start_d = (today_bjt - timedelta(days=hi)).strftime("%Y%m%d") + "0000"
        end_d = (today_bjt - timedelta(days=lo)).strftime("%Y%m%d") + "2359"
        q = f"{ARXIV_STAGE_QUERIES[st]} AND submittedDate:[{start_d} TO {end_d}]"
        rows, status = fetch_arxiv_query(q, now_ts, sort_by="relevance", max_results=16, cache_ttl_s=7 * 86400, cache_dict=arxiv_cache)
        ran += 1
        q_statuses.append(status)
        if status == "ok":
            ok_cnt += 1
        elif status == "empty_valid":
            empty_cnt += 1
        else:
            err_cnt += 1
        for r in rows:
            if not r.get("date"):
                continue
            out.append({
                "title": r["title"],
                "link": r["link"],
                "summary": r.get("summary", ""),
                "date": r["date"][:10],
                "source": "arXiv",
                "sourceKind": "paper",
                "form": "论文",
                "signal": 0,
            })
    save_atomic_json(cache_path, arxiv_cache)
    return out, {
        "queriesRun": ran,
        "queriesOk": ok_cnt,
        "queriesEmpty": empty_cnt,
        "queriesError": err_cnt,
        "queryStatuses": q_statuses,
        "deficitsBefore": len(deficits),
        "rowsAdded": len(out),
    }


def fetch_framework_releases(now_ts, cache_path=FRAMEWORK_RELEASES_CACHE, health=None):
    """Fetch official LLM training framework releases via public GitHub releases.atom (zero REST API 403 limit, 24h cached)."""
    t0 = time.time()
    cache = load_ttl_cache(cache_path)
    if isinstance(cache.get("rows"), list) and (now_ts - float(cache.get("ts") or 0)) < 86400:
        # Always re-apply prerelease filter on cached rows too
        clean_cached = [r for r in cache["rows"] if isinstance(r, dict) and not is_prerelease_framework(r.get("title", ""), r.get("link", ""))]
        if health is not None:
            health["framework_releases"] = {"status": "cached", "elapsedSec": 0.0, "rawCount": len(cache["rows"]), "keptCount": len(clean_cached), "error": ""}
        return clean_cached

    cutoff = (datetime.now(BJT).date() - timedelta(days=179)).isoformat()
    out = []
    errs = []

    def _one(spec):
        try:
            xml = fetch_text(f"https://github.com/{spec['repo']}/releases.atom", timeout=10)
            rows = parse_xml_feed(xml, spec["name"], now_ts, limit=12)
        except Exception as exc:
            return [], f"{spec['repo']}:{exc}"
        picked = []
        for r in rows:
            t = r.get("title", "").strip()
            d = str(r.get("date") or "")[:10]
            lnk = r.get("link", "")
            if not t or not d or d < cutoff or is_prerelease_framework(t, lnk):
                continue
            picked.append({
                "title": f"{spec['name']} {t} 发布（开源训练框架）",
                "link": lnk,
                "summary": f"{spec['desc']}。官方 Release：{t}。",
                "date": d,
                "stage": spec["stage"],
                "secondaryStage": "",
                "source": "GitHub Releases",
                "sourceKind": "framework",
                "form": "开源框架",
                "signal": 25,
            })
            if len(picked) >= 1:
                break
        return picked, ""

    with ThreadPoolExecutor(max_workers=4) as ex:
        for rows, err in ex.map(_one, FRAMEWORK_RELEASE_FEEDS):
            out.extend(rows)
            if err:
                errs.append(err)

    if out:
        save_atomic_json(cache_path, {"ts": now_ts, "rows": out})
    if health is not None:
        health["framework_releases"] = {
            "status": "ok" if out else ("degraded" if errs else "empty"),
            "elapsedSec": round(time.time() - t0, 2),
            "rawCount": len(out),
            "keptCount": len(out),
            "error": "; ".join(errs[:2]),
        }
    return out


def fetch_hf_daily_papers(now_ts):
    data = fetch_json("https://huggingface.co/api/daily_papers?limit=100", timeout=8, min_remaining=PRE_STAGE_MIN_REMAINING_S)
    out = []
    for it in data:
        paper = it.get("paper") or {}
        pid = paper.get("id")
        if not pid:
            continue
        upvotes = _safe_int(paper.get("upvotes"))
        title = clean_text(it.get("title") or paper.get("title"))
        summary = make_excerpt(it.get("summary") or paper.get("summary") or "")
        if not title:
            continue
        raw_models = it.get("models") if isinstance(it.get("models"), list) else (paper.get("models") if isinstance(paper.get("models"), list) else [])
        linked_models = []
        for rm in raw_models:
            if isinstance(rm, str) and "/" in rm:
                linked_models.append(rm.strip())
            elif isinstance(rm, dict) and isinstance(rm.get("id"), str) and "/" in rm["id"]:
                linked_models.append(rm["id"].strip())
        out.append({
            "title": title,
            "link": f"https://huggingface.co/papers/{pid}",
            "arxivId": str(pid) if re.fullmatch(r"\d{4}\.\d{4,5}", str(pid)) else "",
            "linkedModels": linked_models,
            "summary": summary,
            "date": parse_iso(it.get("publishedAt") or paper.get("publishedAt"), now_ts),
            "source": "HF Daily Papers",
            "sourceKind": "paper",
            "signal": upvotes,
            "rawSignal": upvotes,
            "rawSignalKind": "hf" if upvotes > 0 else "none",
            "signalText": f"HF ↑{upvotes}" if upvotes else "",
        })
    return out


def fetch_hf_papers_months(now_ts, months_back=6):
    """Fetch top upvoted Hugging Face papers across recent calendar months (fast parallel JSON, zero 429).
    Uses full 6-month scan on cold start / missing history, or 2-month incremental scan once history is populated."""
    today = datetime.now(BJT).date()
    months = []
    y, m = today.year, today.month
    for _ in range(max(1, months_back)):
        months.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1

    def _one_month(ym):
        try:
            rows = fetch_json(f"https://huggingface.co/api/daily_papers?month={ym}&limit=100", timeout=14)
        except Exception:
            return []
        res = []
        for it in rows:
            paper = it.get("paper") or {}
            pid = paper.get("id")
            if not pid:
                continue
            title = clean_text(it.get("title") or paper.get("title"))
            summary = make_excerpt(it.get("summary") or paper.get("summary") or "", 260)
            iso = parse_iso(it.get("publishedAt") or paper.get("publishedAt"), now_ts)
            if not title or not iso:
                continue
            upvotes = _safe_int(paper.get("upvotes"))
            res.append({
                "title": title,
                "link": f"https://huggingface.co/papers/{pid}",
                "summary": summary,
                "date": iso[:10],
                "source": "HF Papers",
                "sourceKind": "paper",
                "form": "论文",
                "signal": upvotes,
            })
        return res

    out = []
    with ThreadPoolExecutor(max_workers=min(6, len(months))) as ex:
        for chunk in ex.map(_one_month, months):
            out.extend(chunk)
    return out


def update_methods_history(method_candidates, history_path=METHODS_HISTORY_FILE, today_bjt=None):
    """Atomically merge verified training methods into a rolling 180-day history ledger.
    Preserves earliest verified date and peak upvotes/signal; never wipes history on empty fetch."""
    if today_bjt is None:
        today_bjt = datetime.now(BJT).date()
    cutoff_day = (today_bjt - timedelta(days=179)).isoformat()
    today_str = today_bjt.isoformat()

    history = {}
    if history_path.exists():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                history = loaded
        except Exception:
            history = {}

    for cand in (method_candidates or []):
        link = safe_url(cand.get("link"))
        title = clean_text(cand.get("title"))
        day = str(cand.get("date") or "")[:10]
        if not link or not title or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            continue
        # Never store transient Google News redirect URLs in the permanent methods ledger
        if urlparse(link).netloc.lower() == "news.google.com":
            continue
        if not (cutoff_day <= day <= today_str):
            continue
        form = cand.get("form") or ("论文" if cand.get("sourceKind") == "paper" else "技术博客")
        if form not in ("论文", "技术博客", "开源框架"):
            continue
        if form == "开源框架":
            if is_prerelease_framework(title, link):
                continue
            if cand.get("stage") in METHOD_STAGES:
                stage = cand["stage"]
                secondary = cand.get("secondaryStage", "")
            else:
                continue
        else:
            stage, secondary = classify_method_stage(title, cand.get("summary", ""), cand.get("sourceKind", ""))
        if stage not in METHOD_STAGES:
            continue
        ckey = canonical_key(link)
        uid = cand.get("uid") or hashlib.sha1((ckey + "|" + title).encode("utf-8")).hexdigest()[:12]
        sig = _safe_int(cand.get("signal"))
        if ckey in history:
            ex = history[ckey]
            if day < (ex.get("date") or "9999-99-99"):
                ex["date"] = day
            ex["signal"] = max(_safe_int(ex.get("signal")), sig)
            ex["stage"] = stage
            ex["title"] = title
            if len(cand.get("summary") or "") > len(ex.get("summary") or ""):
                ex["summary"] = make_excerpt(cand["summary"], 260)
            if not ex.get("secondaryStage") and secondary:
                ex["secondaryStage"] = secondary
            if cand.get("uid"):
                ex["uid"] = cand["uid"]
        else:
            history[ckey] = {
                "uid": uid,
                "ckey": ckey,
                "title": title,
                "link": link,
                "date": day,
                "stage": stage,
                "secondaryStage": secondary,
                "source": cand.get("source", "HF Papers"),
                "form": form,
                "signal": sig,
                "summary": make_excerpt(cand.get("summary") or "", 260),
            }

    # Re-validate ALL retained entries (even on empty refresh!) against noise, LLM-context & prerelease rules
    pruned = {}
    fw_by_repo = {}
    for k, v in history.items():
        if not isinstance(v, dict):
            continue
        if not (cutoff_day <= str(v.get("date") or "")[:10] <= today_str):
            continue
        lnk = str(v.get("link") or "")
        if urlparse(lnk).netloc.lower() == "news.google.com":
            continue
        clean_t = clean_title_tex(str(v.get("title") or ""))
        if v.get("form") == "开源框架":
            if v.get("stage") in METHOD_STAGES and not is_prerelease_framework(clean_t, lnk):
                # Keep only the single latest stable release per GitHub repo so point releases don't clutter the table
                m_repo = re.match(r"github\.com/([^/]+/[^/]+)/", k, re.I)
                repo_key = m_repo.group(1).lower() if m_repo else k
                prev = fw_by_repo.get(repo_key)
                if prev is None or (str(v.get("date") or ""), k) > (str(prev[1].get("date") or ""), prev[0]):
                    fw_by_repo[repo_key] = (k, {**v, "title": clean_t})
            continue
        st_check, sec_check = classify_method_stage(clean_t, v.get("summary", ""), "paper")
        if st_check in METHOD_STAGES:
            pruned[k] = {**v, "title": clean_t, "stage": st_check, "secondaryStage": v.get("secondaryStage") or sec_check}
    for k, v in fw_by_repo.values():
        pruned[k] = v

    if method_candidates or pruned != history:
        save_atomic_json(history_path, pruned)
    return pruned


def select_balanced_methods(history_dict, today_bjt=None, per_stage_cap=24):
    """Per-stage time-stratified selection across 15d / 1m / 3m / 6m buckets with round-robin historical backfill."""
    if today_bjt is None:
        today_bjt = datetime.now(BJT).date()

    by_stage = {st: [] for st in METHOD_STAGES}
    for v in (history_dict or {}).values():
        st = v.get("stage")
        if st not in by_stage:
            continue
        d = str(v.get("date") or "")[:10]
        try:
            age = (today_bjt - datetime.strptime(d, "%Y-%m-%d").date()).days
        except Exception:
            continue
        if age < 0 or age >= 180:
            continue
        by_stage[st].append((age, v))

    selected = []
    # Time-stratified targets inside each stage: <=14d (7), 15..29d (5), 30..89d (6), 90..179d (6)
    bucket_specs = ((0, 14, 7), (15, 29, 5), (30, 89, 6), (90, 179, 6))
    for st in METHOD_STAGES:
        pool = by_stage[st]
        if not pool:
            continue
        picked_keys = set()
        stage_picked = []
        bucket_rem = []
        # 1. Fill each time window bucket prioritizing high signal & framework milestones & recency
        for lo, hi, quota in bucket_specs:
            b_items = [v for age, v in pool if lo <= age <= hi]
            b_items.sort(key=lambda x: (1 if x.get("form") == "开源框架" else 0, int(x.get("signal") or 0), x.get("date", "")), reverse=True)
            for it in b_items[:quota]:
                k = it.get("ckey") or it["link"]
                if k not in picked_keys:
                    picked_keys.add(k)
                    stage_picked.append(it)
            bucket_rem.append([it for it in b_items[quota:] if (it.get("ckey") or it["link"]) not in picked_keys])

        # 2. Round-robin backfill prioritizing older/underrepresented historical buckets before 0-14d bursts
        rr_order = [3, 2, 1, 0]
        while len(stage_picked) < per_stage_cap:
            progressed = False
            for idx in rr_order:
                if len(stage_picked) >= per_stage_cap:
                    break
                while bucket_rem[idx]:
                    cand = bucket_rem[idx].pop(0)
                    k = cand.get("ckey") or cand["link"]
                    if k not in picked_keys:
                        picked_keys.add(k)
                        stage_picked.append(cand)
                        progressed = True
                        break
            if not progressed:
                break
        stage_picked.sort(key=lambda x: (x.get("date", ""), int(x.get("signal") or 0)), reverse=True)
        selected.extend(stage_picked[:per_stage_cap])

    selected.sort(key=lambda x: (x.get("date", ""), int(x.get("signal") or 0)), reverse=True)
    return selected


def fetch_openalex(query, explicit_kind, now_ts, days=14, per_page=15):
    today = datetime.now(timezone.utc).date()
    since = today - timedelta(days=days)
    url = "https://api.openalex.org/works?" + urlencode({
        "search": query,
        "filter": f"from_publication_date:{since.isoformat()},to_publication_date:{today.isoformat()}",
        "sort": "publication_date:desc",
        "per-page": per_page,
        "select": "id,title,publication_date,primary_location,cited_by_count,doi,abstract_inverted_index",
    })
    d = fetch_json(url, timeout=14)
    out = []
    for w in d.get("results", []):
        title = clean_text(w.get("title"))
        loc = w.get("primary_location") or {}
        link = safe_url(loc.get("landing_page_url") or w.get("doi") or w.get("id"))
        if not title or not link:
            continue
        inv = w.get("abstract_inverted_index") or {}
        words = {}
        for word, pos_list in inv.items():
            for pos in pos_list[:3]:
                if pos < 50:
                    words[pos] = word
        abstract = " ".join(words[k] for k in sorted(words))
        src = (loc.get("source") or {}).get("display_name") or "arXiv"
        out.append({
            "title": title,
            "link": link,
            "summary": make_excerpt(abstract),
            "date": parse_iso(w.get("publication_date"), now_ts),
            "source": src if len(src) <= 24 else "arXiv / 文献",
            "sourceKind": "paper",
            "explicitKind": explicit_kind,
            "signal": int(w.get("cited_by_count") or 0),
            "signalText": "",
        })
    return out


def fetch_hn_community(now_ts):
    """Topic-agnostic HN top-AI frontpage scan + targeted LLM training/RL technical queries."""
    out = []
    seen_oids = set()

    def _collect(hits):
        for h in hits:
            oid = str(h.get("objectID", ""))
            if not oid.isdigit() or oid in seen_oids:
                continue
            title = clean_text(h.get("title"))
            link = safe_url(h.get("url")) or f"https://news.ycombinator.com/item?id={oid}"
            pts = int(h.get("points") or 0)
            cmts = int(h.get("num_comments") or 0)
            if not title or not LLM_CONTEXT_RE.search(title) or OFF_TOPIC_RE.search(title):
                continue
            seen_oids.add(oid)
            is_x_link = bool(re.search(r"^https://(?:x\.com|twitter\.com)/", link, re.I))
            out.append({
                "title": title,
                "link": link,
                "discussion": f"https://news.ycombinator.com/item?id={oid}",
                "summary": f"{'X (Twitter) 推文 · ' if is_x_link else ''}HN 社区热议（{pts} 分 · {cmts} 评论）",
                "date": parse_iso(h.get("created_at"), now_ts),
                "source": "X · HN" if is_x_link else "Hacker News",
                "sourceKind": "community",
                "signal": pts,
                "rawSignal": pts,
                "rawSignalKind": "hn" if pts > 0 else "none",
                "signalText": f"X · HN {pts}" if is_x_link else f"HN {pts}",
            })

    # 1. Topic-agnostic: top high-point stories from the last 15 days + last 7 days (catches ANY viral AI topic!)
    for days_win, min_p, lim in ((15, 120, 80), (7, 100, 45)):
        try:
            cut = int(now_ts - days_win * 86400)
            url = (
                f"https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage={lim}&"
                + urlencode({"numericFilters": f"points>{min_p},created_at_i>{cut}"})
            )
            _collect(fetch_json(url, timeout=12).get("hits", []))
        except Exception:
            pass

    # 2. Focused technical queries for niche LLM training/RL & viral X/Twitter discussions below 100pts
    queries = (
        ("LLM", 60, 7),
        ("open weights", 45, 10),
        ("post-training", 35, 14),
        ("RLHF", 35, 14),
        ("RLVR", 35, 21),
        ("GRPO", 35, 21),
        ("reinforcement learning LLM", 40, 14),
        ("pretraining", 35, 14),
        ("x.com", 35, 14),
        ("twitter.com", 35, 14),
        ("reddit.com", 35, 14),
    )
    for q, min_pts, days in queries:
        cutoff = int(now_ts - days * 86400)
        try:
            url = (
                "https://hn.algolia.com/api/v1/search_by_date?tags=story&hitsPerPage=18&"
                + urlencode({"query": q, "numericFilters": f"points>{min_pts},created_at_i>{cutoff}"})
            )
            _collect(fetch_json(url, timeout=12).get("hits", []))
        except Exception:
            continue
    return out


NEWS_PUBLISHER_BLOCK_RE = re.compile(
    r"CSDN|东方财富|新浪|搜狐|网易|腾讯网|百度|Baidu\s+AI\s+Cloud|知乎|Wccftech|India\s+Today|"
    r"PR\s*Newswire|Globe\s*Newswire|Business\s*Wire|MarketWatch|Yahoo|Forbes|Benzinga|Investing|Seeking\s+Alpha|"
    r"StockTitan|Barchart|MSN|AOL|每日经济新闻|金融界|证券|同花顺|雪球|博客园|UF\s+Health|Pharma\s+Letter",
    re.I,
)


def fetch_hot_news_radar(now_ts):
    """Topic-agnostic breaking AI research & community news radar (EN frontier labs/trends + RL + ZH tech media)."""
    queries = (
        ('(OpenAI OR Anthropic OR DeepMind OR DeepSeek OR Qwen OR Mistral OR "Thinking Machines" OR "Hugging Face") (model OR paper OR research OR training OR open) when:5d', "en-US", "US", "US:en", "community", 4),
        ('("AI model" OR "language model" OR "open weights" OR "foundation model" OR "AI research" OR "world model") (paper OR benchmark OR release OR breakthrough OR debate) when:5d', "en-US", "US", "US:en", "community", 4),
        ('("reinforcement learning" OR "post-training" OR "GRPO" OR "RLVR" OR "pretraining") (LLM OR "language model" OR reasoning OR DeepSeek OR Qwen OR NVIDIA) when:10d', "en-US", "US", "US:en", "rl", 4),
        ('(site:36kr.com OR site:infoq.cn OR site:qbitai.com OR site:jiqizhixin.com OR site:leiphone.com) (大模型 OR 开源模型 OR 强化学习 OR 论文 OR 世界模型 OR AI模型) when:5d', "zh-CN", "CN", "CN:zh-Hans", "community", 5),
    )
    out = []
    for q, hl, gl, ceid, exp_kind, cap in queries:
        url = "https://news.google.com/rss/search?" + urlencode({"q": q, "hl": hl, "gl": gl, "ceid": ceid})
        try:
            xml_txt = fetch_text(url, timeout=12)
            rows = parse_xml_feed(xml_txt, "AI 热议", now_ts, limit=18)
        except Exception:
            continue
        picked_q = []
        for r in rows:
            raw_title = r["title"]
            # Google News RSS appends " - Publisher Name"
            pub_name = "AI 热议"
            m = re.match(r"^(.*)\s+-\s+([^-\n]{2,42})$", raw_title)
            if m:
                clean_t, pub_name = m.group(1).strip(), m.group(2).strip()
            else:
                clean_t = raw_title
            if NEWS_PUBLISHER_BLOCK_RE.search(pub_name) or NEWS_PUBLISHER_BLOCK_RE.search(clean_t):
                continue
            if not is_clean_candidate(clean_t, r.get("summary", ""), "community"):
                continue
            # Deduplicate near-identical coverage of the exact same event within this query
            if any(title_sim(clean_t, prev["title"]) >= 0.45 for prev in picked_q):
                continue
            item = {
                "title": clean_t,
                "link": r["link"],
                "summary": make_excerpt(r.get("summary") or f"{pub_name} 报道近期 AI 前沿热点讨论。", 260),
                "date": r["date"],
                "source": pub_name[:22],
                "sourceKind": "community",
                "explicitKind": exp_kind if exp_kind == "community" else None,
                "signal": 75,
                "signalText": f"热议 · {pub_name[:12]}",
            }
            picked_q.append(item)
            if len(picked_q) >= cap:
                break
        out.extend(picked_q)
        time.sleep(0.8)
    # Also fetch live public X (Twitter) AI/LLM posts via sanctioned Google News site:x.com RSS
    out.extend(fetch_twitter_x(now_ts))
    # Official frontier lab site-radar for labs without working direct RSS (serialized via SCHEDULER)
    out.extend(fetch_frontier_lab_radar(now_ts))
    # Run Reddit collector sequentially after GNews queries so fallback never bursts Google News concurrently
    out.extend(fetch_reddit(now_ts))
    return out


def fetch_frontier_lab_radar(now_ts):
    """Sanctioned Google News site: radar covering frontier labs/leaders without working direct RSS.
    Entries remain short-term stream items (never written to permanent methods ledger with redirect links)."""
    queries = (
        ('(site:anthropic.com/research OR site:anthropic.com/engineering OR site:mistral.ai/news OR site:allenai.org/blog OR site:thinkingmachines.ai OR site:primeintellect.ai/blog OR site:lmsys.org/blog OR site:blog.vllm.ai) when:14d', 6),
        ('(site:qwen.ai OR site:deepseek.com OR site:karpathy.bearblog.dev OR site:dwarkesh.com) (model OR AI OR LLM OR RL OR research OR training) when:14d', 4),
    )
    out = []
    seen_titles = []
    for q, cap in queries:
        url = "https://news.google.com/rss/search?" + urlencode({"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
        try:
            xml_txt = fetch_text(url, timeout=12)
            rows = parse_xml_feed(xml_txt, "官方实验室", now_ts, limit=16)
        except Exception:
            continue
        added = 0
        for r in rows:
            raw_title = r["title"]
            pub_name = "官方实验室"
            m = re.match(r"^(.*)\s+-\s+([^-\n]{2,42})$", raw_title)
            if m:
                clean_t, pub_name = m.group(1).strip(), m.group(2).strip()
            else:
                clean_t = raw_title
            if NEWS_PUBLISHER_BLOCK_RE.search(pub_name) or not is_clean_candidate(clean_t, r.get("summary", ""), "lab"):
                continue
            if any(title_sim(clean_t, prev) >= 0.50 for prev in seen_titles):
                continue
            seen_titles.append(clean_t)
            out.append({
                "title": clean_t,
                "link": r["link"],
                "summary": make_excerpt(r.get("summary") or f"{pub_name} 官方发布（via Google News）。", 260),
                "date": r["date"],
                "source": f"{pub_name[:18]}",
                "sourceKind": "lab_gnews",
                "signal": 85,
                "signalText": "",
            })
            added += 1
            if added >= cap:
                break
    return out


def fetch_twitter_x(now_ts):
    """Fetch recent public AI/LLM posts from X (Twitter) via sanctioned Google News RSS site:x.com (zero proxy/API key)."""
    queries = (
        ('site:x.com (LLM OR "open weights" OR "open source" OR pretraining OR "post-training" OR RLVR OR GRPO OR DeepSeek OR Qwen OR Mistral OR OpenAI OR Anthropic OR DeepMind) when:5d', 5),
        ('site:x.com ("world model" OR "reasoning model" OR "reinforcement learning" OR "scaling law" OR Karpathy OR LeCun OR "Nathan Lambert" OR Raschka OR Chollet OR "Thinking Machines" OR "Hugging Face") when:7d', 4),
    )
    out = []
    seen_titles = []
    entity_counts = {}
    for q, cap in queries:
        url = "https://news.google.com/rss/search?" + urlencode({"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
        try:
            xml_txt = fetch_text(url, timeout=12)
            rows = parse_xml_feed(xml_txt, "X (Twitter)", now_ts, limit=24)
        except Exception:
            continue
        added = 0
        for r in rows:
            raw_title = re.sub(r"\s+-\s+X\s*$", "", r["title"]).strip()
            raw_title = re.sub(r"\s*https?://t\.co/\S*", "", raw_title).strip()
            if len(raw_title) < 42 or TWEET_NOISE_RE.search(raw_title):
                continue
            if not is_clean_candidate(raw_title, r.get("summary", ""), "community"):
                continue
            if any(title_sim(raw_title, prev) >= 0.40 for prev in seen_titles):
                continue
            low_t = raw_title.lower()
            ent = next((k for k in ("mistral", "nemochonk", "claude", "deepseek", "qwen", "gemini", "openai", "kimi", "lecun", "karpathy") if k in low_t), None)
            ent_key = "mistral" if ent in ("mistral", "nemochonk") else ent
            if ent_key and entity_counts.get(ent_key, 0) >= 1:
                continue
            if ent_key:
                entity_counts[ent_key] = entity_counts.get(ent_key, 0) + 1
            seen_titles.append(raw_title)
            out.append({
                "title": raw_title[:165],
                "link": r["link"],
                "summary": make_excerpt(raw_title, 260),
                "date": r["date"],
                "source": "X (Twitter)",
                "sourceKind": "community",
                "signal": 90,
                "signalText": "X 推文",
            })
            added += 1
            if added >= cap:
                break
        time.sleep(0.8)
    return out


def fetch_github_trending_research(now_ts):
    """Topic-agnostic GitHub Search radar for viral newly created AI/LLM repos + active RL/post-training repos."""
    out = []
    since_14 = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
    since_21 = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y-%m-%d")
    queries = (
        (f"created:>{since_14} stars:>300", 300, "community", 5),
        (f'("GRPO" OR "RLVR" OR "DAPO" OR "post-training") ("LLM" OR "reasoning" OR "reinforcement learning") in:name,description pushed:>{since_21}', 200, "rl", 4),
    )
    seen = set()
    for q, min_stars, exp_kind, cap in queries:
        url = "https://api.github.com/search/repositories?" + urlencode({
            "q": q, "sort": "stars", "order": "desc", "per_page": 20,
        })
        try:
            d = fetch_json(url, timeout=12)
        except Exception:
            continue
        added = 0
        for repo in d.get("items") or []:
            full_name = repo.get("full_name") or ""
            stars = int(repo.get("stargazers_count") or 0)
            link = safe_url(repo.get("html_url"))
            desc = clean_text(repo.get("description") or "")
            if not full_name or not link or stars < min_stars or full_name.lower() in seen:
                continue
            title = f"{full_name}: {desc}" if desc else f"{full_name} (GitHub)"
            if not is_clean_candidate(title, desc, "community"):
                continue
            seen.add(full_name.lower())
            out.append({
                "title": title[:170],
                "link": link,
                "summary": f"GitHub 近期热门开源项目（★{stars}）：{desc or full_name}",
                "date": parse_iso(repo.get("created_at") or repo.get("pushed_at"), now_ts),
                "source": "GitHub",
                "sourceKind": "community",
                "explicitKind": exp_kind,
                "isOpen": bool(repo.get("license") and (repo["license"].get("spdx_id") or "").lower() in ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "mpl-2.0")),
                "signal": min(600, stars),
                "rawSignal": stars,
                "rawSignalKind": "gh" if stars > 0 else "none",
                "signalText": f"GH ★{stars}",
            })
            added += 1
            if added >= cap:
                break
    return out


def fetch_reddit(now_ts):
    """Fetch weekly top r/LocalLLaMA & r/MachineLearning via rss2json with polite pacing,
    falling back automatically to Google News site:reddit.com/r/MachineLearning when rss2json hits 429."""
    out = []
    got_sources = set()
    for rf in REDDIT_FEEDS:
        try:
            d = fetch_json(rf["url"], timeout=14)
            if d.get("status") == "ok":
                for it in d.get("items", [])[:12]:
                    title = clean_text(it.get("title"))
                    link = safe_url(it.get("link"))
                    if not title or not link:
                        continue
                    if not is_clean_candidate(title, it.get("description", ""), "community"):
                        continue
                    iso = parse_iso(it.get("pubDate"), now_ts)
                    if not iso:
                        continue
                    got_sources.add(rf["name"])
                    out.append({
                        "title": title,
                        "link": link,
                        "summary": make_excerpt(it.get("description") or ""),
                        "date": iso,
                        "source": rf["name"],
                        "sourceKind": "community",
                        "signal": 110,
                        "signalText": f"{rf['name']} 周榜",
                    })
        except Exception:
            pass
        time.sleep(1.2)

    # Automatic fallback when rss2json rate-limits (HTTP 429): Google News indexes r/MachineLearning directly
    if "r/MachineLearning" not in got_sources:
        try:
            url = "https://news.google.com/rss/search?" + urlencode({
                "q": "site:reddit.com/r/MachineLearning when:7d",
                "hl": "en-US", "gl": "US", "ceid": "US:en",
            })
            xml_txt = fetch_text(url, timeout=12)
            rows = parse_xml_feed(xml_txt, "r/MachineLearning", now_ts, limit=24)
            added = 0
            seen_t = []
            for r in rows:
                t = re.sub(r"\s+-\s+Reddit\s*$", "", r["title"]).strip()
                if not t or not r.get("date") or not is_clean_candidate(t, r.get("summary", ""), "community"):
                    continue
                if any(title_sim(t, prev) >= 0.45 for prev in seen_t):
                    continue
                seen_t.append(t)
                out.append({
                    "title": t,
                    "link": r["link"],
                    "summary": make_excerpt(r.get("summary") or f"Reddit r/MachineLearning 近期热议：{t}", 260),
                    "date": r["date"],
                    "source": "r/MachineLearning",
                    "sourceKind": "community",
                    "signal": 95,
                    "signalText": "r/MachineLearning",
                })
                added += 1
                if added >= 6:
                    break
        except Exception:
            pass
    return out


def build_ledger_stream_events(models, datasets, now_ts):
    """Turn top recent (<=21d) open models & datasets into stream candidates (capped so stream stays balanced while ledger stays comprehensive)."""
    events = []
    cutoff_date = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y-%m-%d")
    recent_models = [m for m in models if (m.get("releaseDate") or "") >= cutoff_date]
    recent_models.sort(key=lambda m: (m["releaseDate"], m.get("likes", 0)), reverse=True)
    org_stream_count = {}
    added_models = 0
    for m in recent_models:
        org_k = (m.get("org") or "").lower()
        if org_stream_count.get(org_k, 0) >= 2:
            continue
        org_stream_count[org_k] = org_stream_count.get(org_k, 0) + 1
        step_str = f"，开放 {m['stepBranches']} 个步长级中间权重分支" if m.get("stepBranches", 0) >= 5 else f"，开放阶段：{' / '.join(m.get('stages', []))}"
        elo_str = f"；LMArena ELO {m['arenaElo']}" if m.get("arenaElo") else ""
        events.append({
            "title": f"{m['org']} 开源 {m['name']}（{m['params']}，{m['license']}）",
            "link": m["reportUrl"] if m["reportUrl"] != m["hfUrl"] else m["hfUrl"],
            "summary": f"{m['name']} 由 {m['org']} 发布于 {m['releaseDate']}{step_str}{elo_str}。",
            "date": m["releaseDate"] + "T08:00:00Z",
            "source": "Hugging Face",
            "sourceKind": "ledger_model",
            "explicitKind": "model",
            "isOpen": bool(m.get("hfVerified") and m.get("licenseVerified")),
            "ledgerRef": m["slug"],
            "signal": max(80, min(260, m.get("likes", 0) // 15)),
            "signalText": f"HF ♥{m['likes']}" if m.get("likes") else "开源模型",
        })
        added_models += 1
        if added_models >= 16:
            break

    recent_ds = [ds for ds in datasets if (ds.get("releaseDate") or "") >= cutoff_date]
    recent_ds.sort(key=lambda d: (d["releaseDate"], d.get("likes", 0)), reverse=True)
    for ds in recent_ds[:10]:
        events.append({
            "title": f"{ds['org']} 开源数据集 {ds['name']}（{ds['use']}）",
            "link": ds["hfUrl"],
            "summary": f"{ds['note']} 规模/形态：{ds['scale']}，协议：{ds['license']}。",
            "date": ds["releaseDate"] + "T08:00:00Z",
            "source": "HF Datasets",
            "sourceKind": "ledger_dataset",
            "explicitKind": "dataset",
            "isOpen": bool(ds.get("hfVerified") and ds.get("licenseVerified")),
            "ledgerRef": ds["slug"],
            "signal": max(65, min(200, ds.get("likes", 0) // 10)),
            "signalText": f"HF ♥{ds['likes']}" if ds.get("likes") else "开源数据",
        })
    return events


def cluster_also_seen(candidates, now_ts, limit=150):
    """Deduplicate and collapse secondary mentions into alsoSeen[] (Techmeme style)."""
    cutoff = now_ts - 21 * 86400
    clusters = []
    by_key = {}

    for raw in candidates:
        link = safe_url(raw.get("link"))
        title = clean_text(raw.get("title"))
        if not link or not title:
            continue
        if not is_clean_candidate(title, raw.get("summary", ""), raw.get("sourceKind", "")):
            continue
        iso = raw.get("date") or ""
        if iso:
            ts = datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
            if ts < cutoff or ts > now_ts + 3600:
                continue
        else:
            continue

        kind, is_rl = deterministic_classify(
            title,
            raw.get("summary", ""),
            raw.get("sourceKind", ""),
            raw.get("explicitKind"),
        )
        if not kind:
            continue

        key = canonical_key(link)
        hit = by_key.get(key)
        if not hit:
            for existing in clusters:
                if title_sim(existing["title"], title) >= 0.78:
                    hit = existing
                    break

        if hit:
            # Prefer direct official URL over Google News redirect link when merging duplicate coverage
            hit_is_gnews = urlparse(hit["link"]).netloc.lower() == "news.google.com"
            new_is_gnews = urlparse(link).netloc.lower() == "news.google.com"
            if hit_is_gnews and not new_is_gnews:
                old_src, old_link = hit["source"], hit["link"]
                hit["link"] = link
                hit["source"] = raw["source"]
                if raw.get("sourceKind"):
                    hit["sourceKind"] = raw["sourceKind"]
                if old_src != hit["source"] and all(a["source"] != old_src for a in hit["alsoSeen"]):
                    hit["alsoSeen"].append({"source": old_src, "link": old_link})
            elif raw["source"] != hit["source"] and all(a["source"] != raw["source"] for a in hit["alsoSeen"]):
                hit["alsoSeen"].append({"source": raw["source"], "link": link})
            if raw.get("discussion") and not hit.get("discussion"):
                hit["discussion"] = safe_url(raw["discussion"])
            if is_rl:
                hit["isRl"] = True
            if raw.get("isOpen"):
                hit["isOpen"] = True
            if raw.get("ledgerRef") and not hit.get("ledgerRef"):
                hit["ledgerRef"] = raw["ledgerRef"]
            # Upgrade authentic platform engagement cleanly (never mix placeholder signals with real HN/HF/GH metrics)
            new_rk = raw.get("rawSignalKind") or "none"
            new_rs = int(raw.get("rawSignal") or 0)
            old_rk = hit.get("rawSignalKind") or "none"
            old_rs = int(hit.get("rawSignal") or 0)
            rank_pri = {"hn": 3, "hf": 2, "gh": 1, "none": 0}
            if (rank_pri.get(new_rk, 0), new_rs) > (rank_pri.get(old_rk, 0), old_rs):
                hit["rawSignal"] = new_rs
                hit["rawSignalKind"] = new_rk
                if raw.get("signalText"):
                    hit["signalText"] = raw["signalText"]
            hit["signal"] = max(hit["signal"], int(raw.get("signal") or 0))
            # Preserve earliest verified event date so later reposts do not artificially refresh age
            if iso and hit["date"] and iso < hit["date"]:
                hit["date"] = iso
        else:
            rec = {
                "uid": hashlib.sha1((key + "|" + title).encode("utf-8")).hexdigest()[:12],
                "title": title,
                "link": link,
                "discussion": safe_url(raw.get("discussion") or ""),
                "summary": make_excerpt(raw.get("summary") or "", 300),
                "date": iso,
                "source": raw["source"],
                "sourceKind": raw.get("sourceKind", ""),
                "kind": kind,
                "isRl": is_rl,
                "isOpen": bool(raw.get("isOpen")),
                "ledgerRef": raw.get("ledgerRef", ""),
                "signal": int(raw.get("signal") or 0),
                "rawSignal": int(raw.get("rawSignal") or 0),
                "rawSignalKind": raw.get("rawSignalKind") or "none",
                "signalText": raw.get("signalText", ""),
                "alsoSeen": [],
            }
            by_key[key] = rec
            clusters.append(rec)

    # Sort candidates by recency + signal + cross-source corroboration
    clusters.sort(
        key=lambda c: (
            c["date"][:10],
            len(c["alsoSeen"]),
            c["signal"],
            c["date"],
        ),
        reverse=True,
    )
    return clusters if limit is None else clusters[:limit]


def main():
    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    SCHEDULER.reset_deadline(FETCH_DEADLINE_S)
    now_ts = time.time()
    today_bjt = datetime.now(BJT).date()
    run_id = f"{datetime.now(BJT).strftime('%Y%m%d-%H%M%S')}-{hashlib.sha1(str(now_ts).encode()).hexdigest()[:6]}"
    health_channels = {}
    print(f"[fetch_sources] Starting run={run_id} at {datetime.now(BJT).strftime('%Y-%m-%d %H:%M:%S BJT')}")

    # 0-1. Pre-stage (HF Daily Papers + LMArena) bounded strictly to PRE_STAGE_MIN_REMAINING_S (115s) & Hub reserve=110
    with SCHEDULER.phase_reserve(PRE_STAGE_MIN_REMAINING_S), SCHEDULER.host_request_reserve("huggingface.co", 110):
        t_hfp = time.time()
        hf_daily_early = []
        hf_daily_err = ""
        try:
            hf_daily_early = fetch_hf_daily_papers(now_ts)
        except Exception as exc:
            hf_daily_err = str(exc)[:100]
        health_channels["hf_daily_papers"] = {
            "status": "ok" if hf_daily_early else ("degraded" if hf_daily_err else "empty"),
            "elapsedSec": round(time.time() - t_hfp, 2),
            "rawCount": len(hf_daily_early),
            "keptCount": len(hf_daily_early),
            "error": hf_daily_err,
        }

        t_a = time.time()
        arena = fetch_lmarena_open()
        health_channels["lmarena"] = {
            "status": "ok" if arena["rows"] else "empty",
            "elapsedSec": round(time.time() - t_a, 2),
            "rawCount": len(arena["rows"]),
            "keptCount": len(arena["rows"]),
            "error": "",
        }
    print(f"[1/6] LMArena open rows: {len(arena['rows'])} (publishDate={arena['publishDate']}) | HF Daily Papers: {len(hf_daily_early)}")

    # 2. Enrich curated open models + multi-channel discovery (strictly bounded to MODELS_MIN_REMAINING_S = 90s)
    curated_cache = load_ttl_cache(HF_CURATED_CACHE)
    curated_cache_dirty = False
    curated_lock = threading.Lock()
    step_cache = load_ttl_cache(HF_STEP_SUITES_CACHE)
    backtrace_cache = load_ttl_cache(HF_BACKTRACE_CACHE)
    step_cache_lock = threading.Lock()
    seeded_step_budget = {"used": 0, "limit": MAX_SEEDED_STEP_HTTP}
    curated_step_budget = {"used": 0, "limit": MAX_CURATED_STEP_HTTP}

    def _cached_model(spec):
        nonlocal curated_cache_dirty
        ck = "m:" + spec["id"]
        ent = curated_cache.get(ck)
        if (
            isinstance(ent, dict)
            and ent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
            and (now_ts - float(ent.get("ts") or 0)) < 86400.0
            and isinstance(ent.get("rec"), dict)
        ):
            rec = dict(ent["rec"])
            if rec.get("hfVerified") and (rec.get("licenseVerified") or rec.get("researchOpenWeight")) and rec.get("weightVerified") and rec.get("provenanceVerified"):
                rec.setdefault("access", "open" if rec.get("licenseVerified") else "research")
                rec.setdefault("researchOpenWeight", False)
                # Always reset Arena fields BEFORE re-matching so stale Elo never persists when re-match fails!
                rec["arenaElo"] = None
                rec["arenaRank"] = None
                rec["arenaModel"] = ""
                ar = match_arena(spec, arena["rows"])
                if ar:
                    rec["arenaElo"] = ar["elo"]
                    rec["arenaRank"] = ar["rank"]
                    rec["arenaModel"] = ar["modelName"]
                # If a curated step model was previously downgraded due to budget_skipped/transient_err, retry verification!
                if not (spec.get("tier") == "step" and rec.get("tier") != "step" and rec.get("stepStatus") in ("budget_skipped", "transient_err")):
                    return rec
        rec = enrich_model(
            spec, arena["rows"],
            step_cache=step_cache, step_budget=curated_step_budget,
            now_ts=now_ts, cache_lock=step_cache_lock,
        )
        if rec.get("hfVerified") and (rec.get("licenseVerified") or rec.get("researchOpenWeight")) and rec.get("weightVerified") and rec.get("provenanceVerified"):
            # Persist in 24h curated_cache unless a step model was only transiently budget_skipped
            if not (spec.get("tier") == "step" and rec.get("tier") != "step" and rec.get("stepStatus") in ("budget_skipped", "transient_err")):
                with curated_lock:
                    curated_cache[ck] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rec": rec}
                    curated_cache_dirty = True
        else:
            # Evict stale/invalid cached record on live re-verification failure
            with curated_lock:
                if ck in curated_cache:
                    del curated_cache[ck]
                    curated_cache_dirty = True
        return rec

    with SCHEDULER.phase_reserve(MODELS_MIN_REMAINING_S), SCHEDULER.host_request_reserve("huggingface.co", 55):
        # Step 2A: Strictly reserve & execute TRANSPARENT_SUITE_SEEDS (domyn FIRST!) BEFORE curated fan-out!
        warm_transparent_suite_seeds(
            step_cache, backtrace_cache, seeded_step_budget, now_ts,
            min_remaining=MODELS_MIN_REMAINING_S, cache_lock=step_cache_lock,
        )

        # Step 2B: Curated models (separate 24-call curated_step_budget; propagate definitive rejects to auto-discovery!)
        models = []
        curated_rejected_model_ids = set()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_cached_model, spec) for spec in CURATED_MODELS]
            for fut in as_completed(futs):
                rec = fut.result()
                # Fail-closed: require public HF repo, open or recognized first-party research license, verified weights AND provenance!
                if rec.get("hfVerified") and (rec.get("licenseVerified") or rec.get("researchOpenWeight")) and rec.get("weightVerified") and rec.get("provenanceVerified"):
                    rec.setdefault("access", "open" if rec.get("licenseVerified") else "research")
                    rec.setdefault("researchOpenWeight", False)
                    models.append(rec)
                elif rec.get("definitiveReject"):
                    curated_rejected_model_ids.add(rec["id"].lower())

        # Step 2C: Channel D paper-linked model nominations (from saved rolling methods history + Step 1 HF Daily Papers)
        saved_mh = load_ttl_cache(METHODS_HISTORY_FILE) if METHODS_HISTORY_FILE.exists() else {}
        paper_model_noms = nominate_paper_linked_models(saved_mh, hf_daily_early, now_ts)

        # Step 2D: Multi-channel discovery (Channels A/B/C/D + dual-lane org scans)
        disc_models, disc_meta = discover_trending_models(
            {m["id"] for m in models}, arena["rows"],
            health=health_channels, step_cache=step_cache,
            seeded_step_budget=seeded_step_budget, curated_models=models,
            return_meta=True, backtrace_cache=backtrace_cache,
            rejected_ids=curated_rejected_model_ids,
            paper_model_nominations=paper_model_noms,
        )
        models.extend(disc_models)
        save_atomic_json(HF_STEP_SUITES_CACHE, step_cache)
        save_atomic_json(HF_BACKTRACE_CACHE, backtrace_cache)
        models.sort(
            key=lambda m: (
                0 if m["arenaElo"] is not None else 1,
                -(m["arenaElo"] or 0),
                _date_desc_key(m["releaseDate"]),
                -_safe_int(m.get("likes")),
                m["id"].lower(),
            ),
        )
        print(f"[2/6] Open models: {len(models)} ({sum(m['tier']=='step' for m in models)} step / {sum(m['tier']=='stage' for m in models)} stage)")

    # Collect step-verified orgs & linked datasets (TRANSPARENT_SUITE_SEEDS order strictly FIRST, then curated step models!)
    all_step_orgs = list(disc_meta.get("stepOrgs") or [])
    all_linked_ds = list(disc_meta.get("linkedDatasets") or [])
    for m in sorted(models, key=lambda x: x["id"].lower()):
        if m.get("tier") == "step":
            m_org = m["id"].split("/", 1)[0]
            if m_org not in all_step_orgs:
                all_step_orgs.append(m_org)
            for did in (m.get("cardDatasets") or []):
                if isinstance(did, str) and "/" in did and did.split("/", 1)[0].lower() == m_org.lower() and did not in all_linked_ds:
                    all_linked_ds.append(did)

    # 3. Curated Benchmarks (nested Hub reserve=35 -> protects Curated/Auto Datasets + Step 5-6!)
    with SCHEDULER.phase_reserve(CURATED_DS_MIN_REMAINING_S), SCHEDULER.host_request_reserve("huggingface.co", 35):
        bench_cache = load_ttl_cache(BENCH_CACHE_FILE)

        def _cached_benchmark(spec):
            prev = bench_cache.get(spec["id"])
            if isinstance(prev, dict) and prev.get("hfVerified") and prev.get("lastVerifiedAt"):
                try:
                    dt_p = datetime.fromisoformat(str(prev["lastVerifiedAt"]).replace("Z", "+00:00"))
                    if 0.0 <= (datetime.now(timezone.utc) - dt_p).total_seconds() < 86400.0:
                        return {**prev, "verifiedMode": "cached_24h"}
                except Exception:
                    pass
            return enrich_benchmark(spec, bench_cache)

        benchmarks = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_cached_benchmark, spec) for spec in CURATED_BENCHMARKS]
            for fut in as_completed(futs):
                b = fut.result()
                if b.get("hfVerified"):
                    benchmarks.append(b)
                    if b.get("verifiedMode") == "live":
                        bench_cache[b["id"]] = b
        save_atomic_json(BENCH_CACHE_FILE, bench_cache)

    # 3b. Curated Datasets (Hub reserve=15 -> protects Step 5-6 HF Papers & Step 6b!)
    with SCHEDULER.phase_reserve(CURATED_DS_MIN_REMAINING_S), SCHEDULER.host_request_reserve("huggingface.co", 15):
        def _cached_dataset(spec):
            nonlocal curated_cache_dirty
            ck = "d:" + spec["id"]
            ent = curated_cache.get(ck)
            if (
                isinstance(ent, dict)
                and ent.get("schemaVersion") == HF_CACHE_SCHEMA_VERSION
                and (now_ts - float(ent.get("ts") or 0)) < 86400.0
                and isinstance(ent.get("rec"), dict)
            ):
                rec = dict(ent["rec"])
                if rec.get("hfVerified") and rec.get("licenseVerified"):
                    return rec
            rec = enrich_dataset(spec)
            if rec.get("hfVerified") and rec.get("licenseVerified"):
                with curated_lock:
                    curated_cache[ck] = {"ts": now_ts, "schemaVersion": HF_CACHE_SCHEMA_VERSION, "rec": rec}
                    curated_cache_dirty = True
            else:
                with curated_lock:
                    if ck in curated_cache:
                        del curated_cache[ck]
                        curated_cache_dirty = True
            return rec

        datasets = []
        curated_rejected_ds_ids = set()
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_cached_dataset, spec) for spec in CURATED_DATASETS]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec.get("hfVerified") and rec.get("licenseVerified"):
                    datasets.append(rec)
                elif rec.get("definitiveReject"):
                    curated_rejected_ds_ids.add(rec["id"].lower())
        if curated_cache_dirty:
            save_atomic_json(HF_CURATED_CACHE, curated_cache)

    # 4. Auto-discover training datasets + trusted-org new benchmarks (strictly bounded to LEDGER_MIN_REMAINING_S = 65s & Hub reserve=15!)
    with SCHEDULER.phase_reserve(LEDGER_MIN_REMAINING_S), SCHEDULER.host_request_reserve("huggingface.co", 15):
        disc_ds, disc_bench = discover_datasets_and_benchmarks(
            {d["id"] for d in datasets},
            {b["id"] for b in benchmarks},
            health=health_channels,
            extra_step_orgs=all_step_orgs,
            linked_datasets=all_linked_ds,
            rejected_ds_ids=curated_rejected_ds_ids,
        )
        benchmarks.extend(disc_bench)
        benchmarks.sort(key=lambda b: (-_safe_int(b.get("likes")), _date_desc_key(b["releaseDate"]), b["id"].lower()))
        bench_norm_ids = {norm_id_key(b["id"]) for b in benchmarks}
        datasets.extend(disc_ds)
        datasets = [d for d in datasets if norm_id_key(d["id"]) not in bench_norm_ids]
        datasets.sort(key=lambda d: (_date_desc_key(d["releaseDate"]), -_safe_int(d.get("likes")), d["id"].lower()))
        print(f"[3/6] Open benchmarks: {len(benchmarks)} ({sum(b['hfVerified'] for b in benchmarks)} HF verified, {len(disc_bench)} auto-discovered)")
        print(f"[4/6] Open datasets: {len(datasets)} ({len(disc_ds)} auto-discovered)")

    # 5. Collect daily frontier stream candidates (papers, leaders, labs, community, ledger events)
    raw_candidates = list(hf_daily_early)
    raw_candidates.extend(build_ledger_stream_events(models, datasets, now_ts))

    def fetch_direct(src):
        ts0 = time.time()
        try:
            xml_txt = fetch_text(src["url"], timeout=6)
            rows = parse_xml_feed(xml_txt, src["name"], now_ts, limit=8)
            for r in rows:
                r["sourceKind"] = src["kind"]
            return src["id"], rows, round(time.time() - ts0, 2), ""
        except Exception as exc:
            return src["id"], [], round(time.time() - ts0, 2), str(exc)[:100]

    # Determine whether 6-month HF Papers bootstrap is needed (incremental 2m once history is populated!)
    need_full_6m = True
    if METHODS_HISTORY_FILE.exists():
        try:
            existing_mh = json.loads(METHODS_HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(existing_mh, dict):
                older_cnt = sum(
                    1 for v in existing_mh.values()
                    if isinstance(v, dict)
                    and (today_bjt - timedelta(days=179)).isoformat() <= str(v.get("date") or "")[:10] <= (today_bjt - timedelta(days=16)).isoformat()
                )
                stages_present = {v.get("stage") for v in existing_mh.values() if isinstance(v, dict) and v.get("stage") in METHOD_STAGES}
                if older_cnt >= 30 and len(stages_present) == len(METHOD_STAGES):
                    need_full_6m = False
        except Exception:
            need_full_6m = True

    def run_stream_arxiv_batch():
        """All recent arXiv queries executed sequentially through SCHEDULER (zero concurrent arXiv bursts!)."""
        queries = (
            ('cat:(cs.CL OR cs.LG OR cs.AI) AND (ti:GRPO OR ti:RLVR OR ti:DAPO OR ti:GSPO OR ti:RLHF OR ti:RLOO OR ti:PPO OR ti:"verifiable reward" OR ti:"verifiable RL" OR ti:"reward hacking" OR ti:"post-training" OR ti:"policy optimization" OR ti:"credit assignment" OR ti:"self-distillation" OR ti:"on-policy distillation")', "rl", 26),
            ('cat:(cs.CL OR cs.LG) AND (ti:pretraining OR ti:"pre-training" OR ti:"scaling law" OR ti:tokenizer OR ti:"mixture of experts" OR ti:"mid-training" OR ti:optimizer)', "pretrain", 16),
            ('cat:(cs.CL OR cs.LG) AND (ti:"supervised fine-tuning" OR ti:"instruction tuning" OR ti:"distillation" OR ti:"long-context" OR ti:"annealing" OR ti:"synthetic data" OR ti:"data curation" OR ti:"data filtering")', "pretrain", 18),
            ('cat:(cs.CL OR cs.LG OR cs.DC) AND (ti:FP8 OR ti:FP4 OR ti:MXFP4 OR ti:"FlashAttention" OR ti:"distributed training" OR ti:"asynchronous RL" OR ti:"training-inference" OR ti:"diffusion language" OR ti:"world model" OR ti:JEPA)', "pretrain", 16),
        )
        t_ax = time.time()
        rows_all = []
        ok_cnt = 0
        empty_cnt = 0
        err_cnt = 0
        q_statuses = []
        for q, kind, lim in queries:
            rows, qst = fetch_arxiv_recent_with_status(q, kind, now_ts, max_results=lim)
            q_statuses.append(qst)
            if qst == "ok":
                ok_cnt += 1
            elif qst == "empty_valid":
                empty_cnt += 1
            else:
                err_cnt += 1
            rows_all.extend(rows)
        if err_cnt > 0 and not rows_all:
            batch_status = "degraded"
        elif err_cnt > 0:
            batch_status = "partial"
        elif rows_all:
            batch_status = "ok"
        else:
            batch_status = "empty_valid"
        return rows_all, {
            "status": batch_status,
            "elapsedSec": round(time.time() - t_ax, 2),
            "rawCount": len(rows_all),
            "keptCount": len(rows_all),
            "queriesOk": ok_cnt,
            "queriesEmpty": empty_cnt,
            "queriesError": err_cnt,
            "queryStatuses": q_statuses,
            "error": f"{err_cnt}/{len(queries)} arXiv queries failed" if err_cnt else "",
        }

    def _timed_call(name, fn, *args):
        ts0 = time.time()
        try:
            res = fn(*args)
            return name, res, round(time.time() - ts0, 2), ""
        except Exception as exc:
            return name, [], round(time.time() - ts0, 2), str(exc)[:100]

    extra_method_papers = []
    with SCHEDULER.phase_reserve(PAPER_DS_MIN_REMAINING_S), ThreadPoolExecutor(max_workers=12) as ex:
        named_futs = [
            ex.submit(_timed_call, "openalex_rl", fetch_openalex, "reinforcement learning large language model GRPO RLVR DAPO policy optimization verifiable reward", "rl", now_ts, 18, 22),
            ex.submit(_timed_call, "openalex_pretrain", fetch_openalex, "large language model pretraining scaling law architecture reasoning world model", "pretrain", now_ts, 14, 18),
            ex.submit(_timed_call, "hn_community", fetch_hn_community, now_ts),
            ex.submit(_timed_call, "gnews_x_reddit_labs", fetch_hot_news_radar, now_ts),
            ex.submit(_timed_call, "github_trending", fetch_github_trending_research, now_ts),
        ]
        arxiv_fut = ex.submit(run_stream_arxiv_batch)
        hf_hist_fut = ex.submit(_timed_call, "hf_papers_months", fetch_hf_papers_months, now_ts, 6 if need_full_6m else 2)
        fw_fut = ex.submit(fetch_framework_releases, now_ts, FRAMEWORK_RELEASES_CACHE, health_channels)
        direct_futs = [ex.submit(fetch_direct, src) for src in DIRECT_FEEDS]

        for fut in as_completed(named_futs):
            cname, res, sec, err = fut.result()
            health_channels[cname] = {
                "status": "ok" if res else ("degraded" if err else "empty"),
                "elapsedSec": sec,
                "rawCount": len(res),
                "keptCount": len(res),
                "error": err,
            }
            raw_candidates.extend(res)

        direct_ok = 0
        direct_degraded = []
        for fut in as_completed(direct_futs):
            fid, rows, sec, err = fut.result()
            health_channels[f"rss:{fid}"] = {
                "status": "ok" if rows else ("degraded" if err else "empty"),
                "elapsedSec": sec,
                "rawCount": len(rows),
                "keptCount": len(rows),
                "error": err,
            }
            if rows:
                direct_ok += 1
            elif err:
                direct_degraded.append(fid)
            raw_candidates.extend(rows)

        arxiv_rows, arxiv_stat = arxiv_fut.result()
        health_channels["arxiv_recent"] = arxiv_stat
        raw_candidates.extend(arxiv_rows)
        # Also route ALL recent arXiv papers into extra_method_papers (bypassing 21d stream cutoff)
        for r in arxiv_rows:
            if r.get("date"):
                extra_method_papers.append({
                    "title": r["title"],
                    "link": r["link"],
                    "summary": r.get("summary", ""),
                    "date": r["date"][:10],
                    "source": "arXiv",
                    "sourceKind": "paper",
                    "form": "论文",
                    "signal": 0,
                })

        _, hf_m_rows, hf_m_sec, hf_m_err = hf_hist_fut.result()
        health_channels["hf_papers_months"] = {
            "status": "ok" if hf_m_rows else ("degraded" if hf_m_err else "empty"),
            "elapsedSec": hf_m_sec,
            "rawCount": len(hf_m_rows),
            "keptCount": len(hf_m_rows),
            "monthsScanned": 6 if need_full_6m else 2,
            "samplingNote": "Top-100 upvoted/month sample",
            "error": hf_m_err,
        }
        extra_method_papers.extend(hf_m_rows)
        extra_method_papers.extend(fw_fut.result())

    all_clusters = cluster_also_seen(raw_candidates, now_ts, limit=None)
    clustered = all_clusters[:150]
    print(f"[5/6] Clustered stream candidates: {len(clustered)} / {len(all_clusters)} total (from {len(raw_candidates)} raw | RSS ok={direct_ok}/{len(DIRECT_FEEDS)})")

    # 6. Build 6-stage, 6-month balanced training methods & algorithms ledger via atomic rolling history + adaptive gap-filling
    method_feed = []
    for c in all_clusters:
        if c.get("sourceKind") in ("community", "ledger_model", "ledger_dataset", "lab_gnews"):
            continue
        if urlparse(c["link"]).netloc.lower() == "news.google.com":
            continue
        stage, sec = classify_method_stage(c["title"], c.get("summary", ""), c.get("sourceKind", ""))
        if not stage:
            continue
        form = "论文" if c.get("sourceKind") == "paper" else "技术博客"
        method_feed.append({
            "uid": c["uid"],
            "title": c["title"],
            "link": c["link"],
            "date": c["date"][:10],
            "stage": stage,
            "secondaryStage": sec,
            "source": c["source"],
            "sourceKind": c.get("sourceKind", "paper"),
            "form": form,
            "signal": int(c.get("rawSignal") or c.get("signal") or 0),
            "summary": c.get("summary", ""),
        })
    for p in extra_method_papers:
        if p.get("form") == "开源框架":
            method_feed.append(p)
            continue
        stage, sec = classify_method_stage(p["title"], p.get("summary", ""), "paper")
        if not stage:
            continue
        method_feed.append({**p, "stage": stage, "secondaryStage": sec})

    methods_history = update_methods_history(method_feed, history_path=METHODS_HISTORY_FILE, today_bjt=today_bjt)
    # Adaptive gap-filling ONLY for under-populated (stage, window) cells (bounded & serialized & cached!)
    gap_rows, gap_stats = fetch_gap_filling_arxiv_methods(methods_history, now_ts, today_bjt)
    gap_status = "degraded" if (gap_stats.get("queriesError", 0) > 0 and gap_stats.get("rowsAdded", 0) == 0) else ("partial" if gap_stats.get("queriesError", 0) > 0 else "ok")
    health_channels["arxiv_gap_fill"] = {
        "status": gap_status,
        **gap_stats,
        "error": f"{gap_stats.get('queriesError', 0)}/{gap_stats.get('queriesRun', 0)} gap queries failed" if gap_stats.get("queriesError", 0) else "",
    }
    if gap_rows:
        methods_history = update_methods_history(gap_rows, history_path=METHODS_HISTORY_FILE, today_bjt=today_bjt)

    # Provide a deeper balanced pool (per_stage_cap=32) so curate_qoder.py can re-balance cleanly AFTER Qoder drops!
    methods_pool = select_balanced_methods(methods_history, today_bjt=today_bjt, per_stage_cap=32)
    methods = select_balanced_methods(methods_history, today_bjt=today_bjt, per_stage_cap=24)
    methods_matrix = compute_methods_matrix(methods, today_bjt)
    history_matrix = compute_methods_matrix(methods_history.values(), today_bjt)
    stage_counts = {st: sum(1 for m in methods if m["stage"] == st) for st in METHOD_STAGES}
    print(
        f"[6/6] Methods ledger: {len(methods)} selected (pool={len(methods_pool)}, 180d_hist={len(methods_history)}, "
        f"hf_scan={'6m' if need_full_6m else '2m'}, gap_arxiv={gap_stats['queriesRun']}q/+{gap_stats['rowsAdded']}) | stages={stage_counts}"
    )

    # 6b. Extract & verify HF datasets released by recent arXiv method papers (e.g. CoLES)
    paper_ds = discover_paper_linked_datasets(
        methods,
        {d["id"] for d in datasets},
        {b["id"] for b in benchmarks},
        health=health_channels,
        rejected_ds_ids=curated_rejected_ds_ids,
    )
    if paper_ds:
        datasets.extend(paper_ds)
        datasets = [d for d in datasets if norm_id_key(d["id"]) not in bench_norm_ids]
        datasets.sort(key=lambda d: (_date_desc_key(d["releaseDate"]), -_safe_int(d.get("likes")), d["id"].lower()))
        print(f"[6b/6] Paper-linked datasets: +{len(paper_ds)} ({', '.join(d['id'] for d in paper_ds[:5])})")

    hot_cutoff = (datetime.now(BJT) - timedelta(days=14)).strftime("%Y-%m-%d")
    hot_candidates = [
        c for c in all_clusters
        if (c.get("date") or "")[:10] >= hot_cutoff
        and (c.get("rawSignalKind", "none") != "none" or len(c.get("alsoSeen") or []) > 0 or c.get("sourceKind") in ("community", "opinion", "paper"))
    ]
    hot_candidates.sort(
        key=lambda c: (
            1 if c.get("rawSignalKind", "none") != "none" else 0,
            int(c.get("rawSignal") or 0),
            len(c.get("alsoSeen") or []),
            c.get("date", "")[:10],
        ),
        reverse=True,
    )

    degraded_list = [k for k, v in health_channels.items() if v.get("status") == "degraded"]
    source_health = {
        "runId": run_id,
        "atBJT": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "elapsedSec": round(time.time() - t0, 2),
        "totals": {
            "models": len(models),
            "datasets": len(datasets),
            "benchmarks": len(benchmarks),
            "methodsSelected": len(methods),
            "methodsHistory": len(methods_history),
            "streamCandidates": len(clustered),
        },
        "methodsMatrixSelected": methods_matrix,
        "methodsMatrixHistory": history_matrix,
        "degradedChannels": degraded_list,
        "hostStats": SCHEDULER.host_stats,
        "channels": health_channels,
    }
    save_atomic_json(SOURCE_HEALTH_FILE, source_health)
    print(
        f"[health] run={run_id} | elapsed={source_health['elapsedSec']}s | "
        f"degraded={len(degraded_list)} ({', '.join(degraded_list[:6]) or 'none'}) | "
        f"hosts={ {h: s['requests'] for h, s in SCHEDULER.host_stats.items()} }"
    )

    payload = {
        "runId": run_id,
        "fetchedAt": int(now_ts * 1000),
        "fetchedAtBJT": datetime.now(BJT).strftime("%Y-%m-%d %H:%M"),
        "arenaPublishDate": arena["publishDate"],
        "models": models,
        "datasets": datasets,
        "benchmarks": benchmarks,
        "candidates": clustered,
        "hotCandidates": hot_candidates[:120],
        "methods": methods[:144],
        "methodsPool": methods_pool[:240],
    }
    save_atomic_json(OUT_FILE, payload)
    print(f"[fetch_sources] Done in {time.time() - t0:.1f}s -> {OUT_FILE}")


if __name__ == "__main__":
    main()
