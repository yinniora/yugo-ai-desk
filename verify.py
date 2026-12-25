#!/usr/bin/env python3
"""
Comprehensive deterministic verification suite for YuGoAI Reading Desk v3.0.
Used both standalone and as a mandatory pre-commit/pre-push gate in publish.py.

Covers:
  1. Anti-noise counterexample test set (0 off-topic/hype items allowed through)
  2. Hallucination & grounding validator tests (numeric boundary, unit/scale, benchmark, superlative, brief)
  3. Qoder sequential orchestration, partial failure, monotonic deadline, auth fail-fast,
     honest provenance, and bad-cache rejection tests
  4. Open-source license & public access verification tests
  5. publish.py access, remote/pipeline binding, failed-deploy retry, and CI receipt verification tests
  6. Real built artifact (site/index.html, version.json, curated.json, curation-log.json, qoder-cache.json) audit
"""
from collections import Counter
from pathlib import Path
from unittest import mock
from urllib.parse import urlparse
import gzip
import json
import re
import subprocess
import sys
import tempfile
import urllib.error

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import fetch_sources as fs
import curate_qoder as cq
import publish as pub

# ==================== 1. ANTI-NOISE COUNTEREXAMPLE TEST SET ====================
NOISE_COUNTEREXAMPLES = [
    ("Company announces global rollout of new HR portal", "Phased rollout to users starts next week", "lab"),
    ("Reinforcement Learning for Quadruped Locomotion on Rough Terrain", "Bipedal and quadruped robot walking controller", "paper"),
    ("DesignAgent: Efficient Search Framework for Robot Morphology", "Automated robotic arm morphology design", "paper"),
    ("Sponsored: Best Enterprise Cloud Backup Solution 2026", "Advertisement and promo code inside", "lab"),
    ("SHOCKING: GPT-6 leak reveals AGI achieved internally!", "Unverified leaked weights rumor", "community"),
    ("PyTorch Foundation Ambassador Community Highlights December 2026", "Meet our community ambassadors", "lab"),
    ("3D Gaussian Splatting for Real-Time MRI Segmentation", "Clinical trial medical imaging benchmark", "paper"),
    ("Stock Price Prediction with Federated IoT Smart Grid", "Crypto and blockchain forecasting", "paper"),
    ("Arabic ASR with NVIDIA Nemotron Transcribe", "Speech recognition prompt language", "lab"),
    ("A GPU for Biology — Drug Discovery & Protein Folding", "Biotech therapeutics podcast", "opinion"),
    ("MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning", "Robotic planning benchmark", "paper"),
]
for title, summary, skind in NOISE_COUNTEREXAMPLES:
    assert not fs.is_clean_candidate(title, summary, skind), f"Noise counterexample slipped through: {title}"

REAL_POSITIVES = [
    ("Learned Rotations for Low-Bandwidth Pipeline-Parallel GRPO", "LLM RLVR post-training", "paper", "rl"),
    ("APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR", "Policy optimization for LLM reasoning", "paper", "rl"),
    ("BytePiece 1.0.0：通往高阶分词之路", "苏剑林开源分词器与语言模型预训练", "opinion", "opinion"),
    ("Qwen4-35B-A3B Open-Weight MoE Model Released", "Apache 2.0 base and thinking model", "lab", "model"),
    ("Common Crawl releases Atlantic-CC v1.0 pretraining dataset", "Filtered web corpus for LLM pretraining", "lab", "dataset"),
    ("Scaling Laws for Muon Optimizer in Pretraining", "Large language model optimizer study", "paper", "pretrain"),
    ("360-JEPA: Latent Prediction Is All You Need", "Joint-embedding predictive architecture world model", "paper", "pretrain"),
    ("「彻底解决JEPA」刷屏 24 小时后：流量引爆还是 AI 范式转折？", "杨立昆 JEPA 世界模型引发社区热议", "community", "community"),
]
for title, summary, skind, expected_kind in REAL_POSITIVES:
    assert fs.is_clean_candidate(title, summary, skind), f"Real positive wrongly dropped: {title}"
    k, _ = fs.deterministic_classify(title, summary, skind)
    assert k == expected_kind, f"Misclassified {title}: got {k}, expected {expected_kind}"
assert fs.parse_iso("2026-12-15 14:23:11", 1797600000) == "2026-12-15T14:23:11Z", "parse_iso broken on rss2json space-separated timestamps"
print(f"[PASS] 1. Anti-noise filter: 0/{len(NOISE_COUNTEREXAMPLES)} noise leaked; {len(REAL_POSITIVES)}/{len(REAL_POSITIVES)} positives kept")

# ==================== 2. HALLUCINATION & GROUNDING GUARDRAIL TESTS ====================
BASE_RAW = {
    "uid": "abc123def456",
    "title": "Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry",
    "summary": "We study reward hacking dynamics across 128 examples in verifiable reinforcement learning for reasoning LLMs.",
    "source": "arXiv",
    "kind": "rl",
    "signalText": "",
}
TRAPS = [
    ("fake_percentage", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 防御使奖励作弊下降 42.5%", "why": "显著提升推理稳定性"}),
    ("substring_28_in_128", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 梯度分析", "why": "准确率提升 28%"}),
    ("unit_mismatch_128x", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 梯度分析", "why": "推理提速 128 倍"}),
    ("unit_mismatch_128pts", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 梯度分析", "why": "评测得分高达 128 分"}),
    ("unsupported_first_place", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 新方法排名第一", "why": "研究梯度几何对奖励作弊的影响"}),
    ("fake_benchmark_mmlu", {"keep": True, "kind": "rl", "score": 3, "zh_title": "梯度几何预测 RLVR 奖励作弊", "why": "在 MMLU-Pro 上验证了该方法"}),
    ("fake_benchmark_gpqa", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 奖励作弊分析", "why": "显著提升 GPQA 推理表现"}),
    ("fake_scale_70b", {"keep": True, "kind": "rl", "score": 3, "zh_title": "70B 模型上的 RLVR 奖励作弊", "why": "分析梯度几何对 RLVR 的影响"}),
    ("fake_elo", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 新发现", "why": "Arena ELO 提升明显"}),
    ("injected_https_url", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 分析 https://evil.example/x", "why": "研究梯度几何"}),
    ("injected_js_url", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 分析", "why": "详见 javascript:alert(1)"}),
    ("fake_speedup_3x", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 梯度几何分析", "why": "带来 3.5x 训练加速"}),
    ("empty_why", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 分析", "why": ""}),
    ("fake_count_100k", {"keep": True, "kind": "rl", "score": 3, "zh_title": "RLVR 梯度分析", "why": "在 100K 样本上完成验证"}),
]
for name, trap in TRAPS:
    ok, _, reason = cq.validate_item_curation(BASE_RAW, trap)
    assert not ok, f"Hallucination trap NOT caught: {name}"

ok_clean, cleaned, reason = cq.validate_item_curation(
    BASE_RAW,
    {"keep": True, "kind": "rl", "score": 3, "zh_title": "从梯度几何视角预测 RLVR 奖励作弊", "why": "揭示可验证强化学习中奖励作弊的梯度动力学机制。"},
)
assert ok_clean and cleaned["kind"] == "rl", f"Clean grounded entry wrongly rejected: {reason}"

# Calibration checks: real Chinese & English wording without false positives (claimed!=AIME, athlete!=HLE)
assert cq.check_grounded_text(
    "vLLM 为 Molmo 3 加入分割与免文本指点",
    "Adding segmentation and text-free pointing to vLLM for Molmo 3",
) == ""
assert cq.check_grounded_text(
    "用 230 万条线索与最高 1 亿美元检验假设",
    "Claude Conjectures — up to $100M to test hypotheses from 2.3 million AI-generated leads",
) == ""
assert cq.check_grounded_text("作者 claimed 该方案面向 athlete 级推理评测", "A paper about reasoning benchmarks") == ""

kept_map = {
    "abc123def456": {
        "uid": "abc123def456",
        "title": BASE_RAW["title"],
        "zhTitle": "从梯度几何视角预测 RLVR 奖励作弊",
        "summary": BASE_RAW["summary"],
        "source": "arXiv",
        "link": "https://arxiv.org/abs/2612.00001",
    }
}
brief_res = cq.validate_daily_brief(
    [
        {"text": "编造的不存在引用", "refs": ["deadbeef9999"]},
        {"text": "RLVR 奖励作弊下降 28% [#abc123def456]", "refs": ["abc123def456"]},
        {"text": "该方法在 GPQA 上取得突破 [#abc123def456]", "refs": ["abc123def456"]},
        {"text": "模型排名第一领跑开源社区 [#abc123def456]", "refs": ["abc123def456"]},
        {"text": "新论文指出预测 RLVR 奖励作弊需纳入梯度几何分析 [#abc123def456]", "refs": ["abc123def456"]},
    ],
    kept_map,
)
assert len(brief_res) == 1 and brief_res[0]["refs"][0]["uid"] == "abc123def456", f"Brief validation failed: {brief_res}"
# Test flexible brief limit (up to 10 bullets) and primary-ref deduplication
many_kept = {
    f"uid00000000{i}": {
        "uid": f"uid00000000{i}",
        "title": f"Method {i} improves RLVR reasoning stability",
        "zhTitle": f"方法 {i} 提升 RLVR 推理稳定性",
        "summary": f"Method {i} studies RLVR reasoning stability across tasks.",
        "source": "arXiv",
        "link": f"https://arxiv.org/abs/2612.000{i:02d}",
    }
    for i in range(8)
}
many_bullets = [{"text": f"方法 {i} 提升 RLVR 推理稳定性", "refs": [f"uid00000000{i}"]} for i in range(8)]
many_bullets.append({"text": "重复主引用应去重", "refs": ["uid000000000"]})
res_many = cq.validate_daily_brief(many_bullets, many_kept)
assert len(res_many) == 8, f"Expected 8 deduplicated brief bullets, got {len(res_many)}"
print(f"[PASS] 2. Grounding guardrails: {len(TRAPS)}/{len(TRAPS)} traps caught + brief 8-item/dedup & GPQA/28%/superlative checks passed")

# ==================== 3. QODER DEADLINE, PARTIAL FAILURE, PROVENANCE & CACHE HYGIENE ====================
# 3a-0. Open-source defaults MUST stay empty (no hardcoded models or personal publish targets)
assert cq.FILTER_MODEL == "" and cq.SYNTH_MODEL == "", f"Hardcoded models leaked in curate_qoder.py: {cq.FILTER_MODEL!r}, {cq.SYNTH_MODEL!r}"

# 3a. Monotonic deadline caps attempts when only 1s remains
tight_runner = cq.QoderRunner(disabled=False, max_total_s=1.0, binary="qodercli")
with mock.patch("curate_qoder.subprocess.run") as m_run:
    res = tight_runner.call("hello", "test-filter-model", stage="pass1", effort="none", timeout=55)
    assert res is None and m_run.call_count == 0, f"Tight deadline should skip spawn: calls={m_run.call_count}"

# 3b. Auth/EPERM fails fast (<=2 attempts, sets auth_failed & tripped, redacts secrets)
auth_runner = cq.QoderRunner(disabled=False, max_total_s=60.0, binary="qodercli")
fake_eperm = subprocess.CompletedProcess(
    ["qodercli"], 1, stdout="", stderr="Login failed: EPERM open machine_id access_token=secret123"
)
with mock.patch("curate_qoder.subprocess.run", return_value=fake_eperm) as m_run, mock.patch("curate_qoder.time.sleep"):
    res = auth_runner.call("hello", "test-filter-model", stage="pass1", effort="none")
    assert res is None and m_run.call_count == 2
    assert auth_runner.auth_failed is True and auth_runner.tripped is True
    assert all("secret123" not in e for e in auth_runner.errors), "Token leaked in runner errors"

# 3c. Strict sequential Pass 1 -> Pass 2 + partial failure + bad-cache rejection + manual import isolation
with tempfile.TemporaryDirectory(prefix="yugo-verify-state-") as td:
    td_path = Path(td)
    raw_mock = {
        "arenaPublishDate": "2026-12-15",
        "candidates": [
            {"uid": "aaa111111111", "title": "Drop Me Ad", "summary": "noise item", "link": "https://example.com/a", "date": "2026-12-18T01:00:00Z", "source": "Blog", "sourceKind": "lab", "kind": "model", "isRl": False, "isOpen": False, "signal": 10},
            {"uid": "bbb222222222", "title": "Keep Pass1 Fail Pass2", "summary": "GRPO training study", "link": "https://example.com/b", "date": "2026-12-18T02:00:00Z", "source": "arXiv", "sourceKind": "paper", "kind": "rl", "isRl": True, "isOpen": False, "signal": 50},
            {"uid": "ccc333333333", "title": "Omitted From Pass1", "summary": "Muon optimizer pretraining", "link": "https://example.com/c", "date": "2026-12-18T03:00:00Z", "source": "arXiv", "sourceKind": "paper", "kind": "pretrain", "isRl": False, "isOpen": False, "signal": 40},
        ],
        "models": [],
        "datasets": [],
        "methods": [],
    }
    # Seed poisoned legacy v3.0 cache entry -> MUST be rejected!
    poisoned_hash = cq.content_hash(raw_mock["candidates"][1])
    (td_path / "qoder-cache.json").write_text(
        json.dumps({poisoned_hash: {"keep": True, "kind": "rl", "score": 3, "zh_title": "假缓存", "why": "未验证来源", "model": "legacy-model-a+legacy-model-b"}}),
        encoding="utf-8",
    )
    assert not cq.is_valid_qoder_cache_entry({"keep": True, "zh_title": "假缓存", "why": "未验证"})

    # Test 1: Sequential partial failure (Pass 1 drops A, keeps B, omits C; Pass 2 fails -> only B seen by Pass 2, B degrades to fallback_pass1_only, C degrades to fallback)
    seen_pass2_prompts = []

    class PartialMockRunner(cq.QoderRunner):
        def __init__(self):
            super().__init__(disabled=False, max_total_s=60.0, binary="mock")
            self.version = "mock"

        def call(self, prompt, model, stage="unknown", effort="default", timeout=55):
            self.calls += 1
            if stage == "pass1":
                self.succeeded += 1
                return json.dumps([
                    {"id": "aaa111111111", "keep": False, "kind": "model", "score": 0},
                    {"id": "bbb222222222", "keep": True, "kind": "rl", "score": 3},
                ])
            if stage.startswith("pass2"):
                seen_pass2_prompts.append(prompt)
                self.failed += 1
                return None
            return None

    with mock.patch.object(cq, "STATE_DIR", td_path), \
         mock.patch.object(cq, "CACHE_FILE", td_path / "qoder-cache.json"), \
         mock.patch.object(cq, "OUT_FILE", td_path / "curated.json"), \
         mock.patch.object(cq, "LOG_FILE", td_path / "curation-log.json"), \
         mock.patch.object(cq, "LOCK_FILE", td_path / "qoder.lock"):
        out_p, log_p = cq.curate(raw_mock, runner=PartialMockRunner())
        assert log_p["stats"]["cache_rejected_invalid"] == 1, f"Poisoned cache not rejected: {log_p['stats']}"
        assert log_p["stats"]["dropped_qoder"] == 1
        assert log_p["stats"]["fallback_pass1_only"] == 1
        assert log_p["stats"]["fallback"] == 1
        assert log_p["stats"]["live_qoder"] == 0
        assert log_p["briefOrigin"] == "fallback"
        assert seen_pass2_prompts and "bbb222222222" in seen_pass2_prompts[0]
        assert "aaa111111111" not in seen_pass2_prompts[0] and "ccc333333333" not in seen_pass2_prompts[0]

    # Test 2: Manual import NEVER sets live_qoder and NEVER writes into qoder-cache.json
    (td_path / "qoder-cache.json").unlink(missing_ok=True)
    imp_file = td_path / "manual.json"
    imp_file.write_text(json.dumps({
        "author": "human_editor",
        "items": {
            "aaa111111111": {"keep": False, "kind": "model", "score": 0},
            "bbb222222222": {"keep": True, "kind": "rl", "score": 3, "zh_title": "人工标题 GRPO", "why": "GRPO 强化学习训练研究"},
        },
    }), encoding="utf-8")
    with mock.patch.object(cq, "STATE_DIR", td_path), \
         mock.patch.object(cq, "CACHE_FILE", td_path / "qoder-cache.json"), \
         mock.patch.object(cq, "OUT_FILE", td_path / "curated.json"), \
         mock.patch.object(cq, "LOG_FILE", td_path / "curation-log.json"), \
         mock.patch.object(cq, "LOCK_FILE", td_path / "qoder.lock"):
        out_m, log_m = cq.curate(raw_mock, import_path=str(imp_file))
        assert log_m["qoderCalls"] == 0
        assert log_m["stats"]["live_qoder"] == 0 and log_m["stats"]["dropped_qoder"] == 0
        assert log_m["stats"]["imported_manual"] == 1 and log_m["stats"]["dropped_imported_manual"] == 1
        persisted_cache = json.loads((td_path / "qoder-cache.json").read_text(encoding="utf-8"))
        assert persisted_cache == {}, f"Manual import poisoned qoder-cache.json: {persisted_cache}"
    assert cq.BRIEF_RESERVE_S >= 60.0, f"BRIEF_RESERVE_S too tight: {cq.BRIEF_RESERVE_S}"

    # 3d. Hot-topics heatScore hygiene (unpolluted by fake news/reddit signals & single corroboration bonus) + 15-day rolling history persistence
    import datetime as _dt
    tday = _dt.date(2026, 12, 21)
    s_hn = cq.compute_heat_score({"rawSignalKind": "hn", "rawSignal": 1500, "date": "2026-12-18", "alsoSeen": []}, today_bjt=tday)
    s_hf = cq.compute_heat_score({"rawSignalKind": "hf", "rawSignal": 100, "date": "2026-12-18", "alsoSeen": []}, today_bjt=tday)
    s_news = cq.compute_heat_score({"rawSignalKind": "none", "rawSignal": 0, "signal": 75, "signalText": "热议 · Axios", "curationScore": 3, "date": "2026-12-21", "alsoSeen": [{"source": "A"}, {"source": "B"}, {"source": "C"}]}, today_bjt=tday)
    assert s_hn > s_news and s_hf > s_news, f"Unmetered news outranked viral HN/HF: hn={s_hn} hf={s_hf} news={s_news}"
    hist_path = td_path / "hot-history-3d.json"
    h1 = cq.update_hot_history([
        {"uid": "h1", "title": "Old Viral Model", "zhTitle": "旧爆款模型", "link": "https://example.com/h1", "date": "2026-12-10T10:00:00Z", "source": "Hacker News", "sourceKind": "community", "kind": "community", "rawSignalKind": "hn", "rawSignal": 1200, "signalText": "HN 1200"},
        {"uid": "h_old", "title": "Too Old Story", "zhTitle": "超期条目", "link": "https://example.com/old", "date": "2026-12-01T10:00:00Z", "source": "Hacker News", "sourceKind": "community", "kind": "community", "rawSignalKind": "hn", "rawSignal": 2000, "signalText": "HN 2000"},
    ], history_path=hist_path, today_bjt=tday)
    assert len(h1) == 1, f"15d pruning failed: {len(h1)}"
    # Repost on 12-20 must preserve earliest date 12-10 and peak HN 1200; empty fetch must NOT wipe history
    h2 = cq.update_hot_history([
        {"uid": "h1b", "title": "Old Viral Model", "zhTitle": "旧爆款模型", "link": "https://example.com/h1", "date": "2026-12-20T10:00:00Z", "source": "Axios", "sourceKind": "community", "kind": "community", "rawSignalKind": "none", "rawSignal": 0, "signalText": "热议 · Axios"},
    ], history_path=hist_path, today_bjt=tday)
    entry_h1 = next(iter(h2.values()))
    assert entry_h1["date"] == "2026-12-10" and entry_h1["rawSignal"] == 1200 and len(entry_h1["alsoSeen"]) == 1, f"History merge corrupted: {entry_h1}"
    h3 = cq.update_hot_history([], history_path=hist_path, today_bjt=tday)
    assert len(h3) == 1, "Empty fetch wiped hot-history!"
print("[PASS] 3. Qoder deadline, EPERM fail-fast, partial failure, hot-history 15d persistence & heatScore hygiene passed")

# ==================== 4. OPEN-SOURCE LICENSE & PUBLIC ACCESS TESTS ====================
assert fs.extract_verified_license({"id": "org/no-lic", "tags": []}) == ("", False)
assert fs.extract_verified_license({"id": "org/gated", "gated": "manual", "tags": ["license:apache-2.0"]}) == ("需申请授权", False)
assert fs.extract_verified_license({"id": "org/priv", "private": True, "tags": ["license:mit"]}) == ("需申请授权", False)
assert fs.extract_verified_license({"id": "org/cc-nc", "gated": False, "private": False, "tags": ["license:cc-by-nc-4.0"]}) == ("cc-by-nc-4.0", False)
assert fs.extract_verified_license({"id": "org/cc-nd", "gated": False, "private": False, "tags": ["license:cc-by-nd-4.0"]}) == ("cc-by-nd-4.0", False)
assert fs.extract_verified_license({"id": "org/open", "gated": False, "private": False, "tags": ["license:apache-2.0"]}) == ("Apache 2.0", True)
# v3.5 order-independent full-set license checks (mixed restrictive, other+mit, modified, conflicting cardData)
assert fs.extract_verified_license({"id": "stepfun-ai/Step-3.5-Flash-SFT", "gated": False, "private": False, "tags": ["license:apache-2.0", "license:cc-by-nc-2.0"]})[1] is False
assert fs.extract_verified_license({"id": "stepfun-ai/Step-3.5-Flash-SFT", "gated": False, "private": False, "tags": ["license:cc-by-nc-2.0", "license:apache-2.0"]})[1] is False
assert fs.extract_verified_license({"id": "org/mixed-other", "gated": False, "private": False, "tags": ["license:other", "license:mit"]})[1] is False
assert fs.extract_verified_license({"id": "org/mit-mod", "gated": False, "private": False, "tags": ["license:mit-modified"]})[1] is False
assert fs.extract_verified_license({"id": "org/card-conflict", "gated": False, "private": False, "tags": ["license:apache-2.0"], "cardData": {"license": "other"}})[1] is False
assert fs.extract_verified_license({"id": "org/card-nc", "gated": False, "private": False, "tags": ["license:apache-2.0"], "cardData": {"license": ["apache-2.0", "cc-by-nc-4.0"]}})[1] is False
assert fs.extract_verified_license({"id": "org/card-mod", "gated": False, "private": False, "tags": ["license:mit"], "cardData": {"license": "mit-modified"}})[1] is False
# v3.5-r7 Finding #1 probes: missing license:* tag, custom license_name, malformed list element, padded tag
assert fs.extract_verified_license({"id": "x/M", "tags": [], "cardData": {"license": "mit"}})[1] is False, "Missing license:* tag bypassed via cardData!"
assert fs.extract_verified_license({"id": "x/M", "tags": ["license:mit"], "cardData": {"license_name": ["mit", "other"]}})[1] is False
assert fs.extract_verified_license({"id": "x/M", "tags": ["license:mit"], "cardData": {"license": ["mit", 7]}})[1] is False
assert fs.extract_verified_license({"id": "x/M", "tags": ["license:mit", " LICENSE:OTHER "]})[1] is False
assert fs.extract_verified_license({"id": "deepseek-ai/Janus-Pro-7B", "tags": ["license:mit"], "cardData": {"license": "mit", "license_name": "deepseek"}})[1] is False
assert fs.extract_verified_license({"id": "Kwaipilot/KAT-Dev", "tags": ["license:apache-2.0"], "cardData": {"license": "apache-2.0", "license_name": "kwaipilot-license"}})[1] is False
# Explicit empty/whitespace string or empty list in cardData license fields MUST fail closed!
assert fs.extract_verified_license({"id": "x/M", "tags": ["license:mit"], "cardData": {"license_name": " "}})[1] is False
assert fs.extract_verified_license({"id": "x/M", "tags": ["license:mit"], "cardData": {"license": []}})[1] is False
# Model parameter extraction & size bucketing (safetensors priority, never confuses 15T tokens with params)
assert fs.extract_param_b({"safetensors": {"total": 763200000000}}, "MoE Flash", "deepseek-ai/DeepSeek-V4.1-Flash-1214") == 763.2
assert fs.extract_param_b({}, "8B · 15T", "swiss-ai/Apertus-8B-2509") == 8.0
assert fs.classify_size_bucket(7.0) == "small" and fs.classify_size_bucket(32.0) == "medium"
assert fs.classify_size_bucket(70.0) == "large" and fs.classify_size_bucket(763.2) == "xlarge"
assert fs.classify_size_bucket(None) == "unknown"

# 4b. 6-stage training method classifier + noise regression traps (Kimi review counterexamples) + time-stratified balance
assert fs.classify_method_stage("mHC: Manifold-Constrained Hyper-Connections for Pretraining", "LLM transformer architecture", "paper")[0] == "pretrain"
assert fs.classify_method_stage("DataTrove: Large-Scale Web Corpus Filtering and Deduplication", "Pretraining data curation for LLM", "paper")[0] == "data"
assert fs.classify_method_stage("Mid-Training Annealing and Long-Context Extension to 1M Tokens", "Continued pretraining with RoPE for language models", "paper")[0] == "midtrain"
assert fs.classify_method_stage("Self-Distilled Reasoner: On-Policy Self-Distillation for LLMs", "Reasoning distillation", "paper")[0] == "sft"
assert fs.classify_method_stage("DAPO: An Open-Source LLM Reinforcement Learning System at Scale", "GRPO RLVR verifiable reward", "paper")[0] == "rl"
assert fs.classify_method_stage("CertiSum: Bitwise-Identical MXFP4 Training Across Parallelism Layouts", "Low-precision distributed LLM training", "paper")[0] == "system"
# Must REJECT non-LLM scientific/vision/bio/EEG/remote-sensing noise even when title contains 'Pretraining' / 'Self-Distillation' / 'Policy Optimization'
for noisy_t, noisy_s in [
    ("Motion Mamba 2.0: Text-to-Video Humanoid Avatar Generation", "3D video generation"),
    ("Supercharging Visual Generation with Recipes", "Image generation"),
    ("SLA: Scaling Spatial-Language-Action Model via Continual Pre-training", "VLA robotics"),
    ("CyberPlayground: Agentic Vulnerability Benchmark", "Security benchmark"),
    ("BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering", "Foundation models pretrained on large EEG corpora"),
    ("Scaling Hessian Interatomic Potentials via Self-Distillation", "Molecular Hessians for geometry optimization"),
    ("UniColorEdit: Unified Image Color Editing with Task-Routed Experts and Color-Aware Policy Optimization", "Photographic color grading"),
    ("FreeDIA: Search-Free Pretraining for DIA De Novo Peptide Sequencing", "De novo peptide sequencing from tandem mass spectrometry"),
    ("面向遥感的卫星光谱预训练基础模型", "高光谱遥感图像预训练方法"),
]:
    assert fs.classify_method_stage(noisy_t, noisy_s, "paper")[0] is None, f"Non-LLM method noise leaked: {noisy_t}"
assert fs.classify_method_stage("面向大语言模型的长上下文退火中训方法", "大模型中训与上下文扩展", "paper")[0] == "midtrain"
assert fs.classify_method_stage("Random HN discussion about GRPO", "Community post", "community")[0] is None
# Prerelease framework filter (beta45, v1.2.0beta45, v1.0.0-rc.1, v1.2.0-rc1+cu128, preview, snapshot, trailing '/') + inline TeX cleanup
assert fs.is_prerelease_framework("FlashAttention fa4-v4.0.0.beta45 发布", "https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta45") is True
assert fs.is_prerelease_framework("vLLM v1.2.0beta45 发布", "https://github.com/vllm-project/vllm/releases/tag/v1.2.0beta45") is True
assert fs.is_prerelease_framework("vLLM v1.2.0-rc1+cu128 发布", "https://github.com/vllm-project/vllm/releases/tag/v1.2.0-rc1+cu128") is True
assert fs.is_prerelease_framework("vLLM v1.0.0-rc.1 发布", "https://github.com/vllm-project/vllm/releases/tag/v1.0.0-rc.1/") is True
assert fs.is_prerelease_framework("Release 1.0", "https://github.com/org/repo/releases/tag/v1.0.0-beta.2/") is True
assert fs.is_prerelease_framework("Tool preview build", "https://github.com/org/repo/releases/tag/v1.0.0-preview") is True
assert fs.is_prerelease_framework("Tool snapshot", "https://github.com/org/repo/releases/tag/v1.0.0-snapshot") is True
assert fs.is_prerelease_framework("SGLang v1.0.1 发布", "https://github.com/sgl-project/sglang/releases/tag/v1.0.1") is False
assert fs.clean_title_tex("Li$^{2}$SAO: Lifting Light RL") == "Li²SAO: Lifting Light RL"

# 4b-2. CamelCase benchmark detection vs training trajectory routing (explicit trajectory/trace markers ALWAYS win!)
assert fs.is_benchmark_repo("AgentWorldBench") is True, "CamelCase AgentWorldBench missed!"
assert fs.is_benchmark_repo("AutoOntologyBench") is True
assert fs.is_benchmark_repo("hle-diamond") is True
assert fs.is_benchmark_repo("terminal-bench-2-verified") is True
assert fs.is_benchmark_repo("SWE-bench_Verified") is True
assert fs.is_benchmark_repo("BigCodeBench") is True
assert fs.is_benchmark_repo("CC-Bench-trajectories") is False, "Training trajectories wrongly classified as benchmark"
assert fs.is_benchmark_repo("SWE-bench-trajectories") is False, "SWE-bench-trajectories wrongly routed to benchmarks!"
assert fs.is_benchmark_repo("BigCodeBench-traces") is False, "BigCodeBench-traces wrongly routed to benchmarks!"
assert fs.is_benchmark_repo("AgentBench-SFT-Eval") is True, "Explicit -Eval suffix must override weak training word sft!"
assert fs.is_benchmark_repo("AgentBench-Synthetic-Eval") is True, "Explicit -Eval suffix must override weak training word synthetic!"
assert fs.is_benchmark_repo("Math-Mix-Eval") is True, "Explicit -Eval suffix must override weak training word mix!"
assert fs.is_benchmark_repo("Ultra-FineWeb-L1") is False
assert fs.DATASET_SIGNAL_RE.search("Accidents") is None, "Short token 'cc' falsely matched 'Accidents'!"
assert fs.DATASET_SIGNAL_RE.search("Domyn-Edge-Pretraining-Mix-8.4T") is not None
assert fs.DATASET_NOISE_RE.search("binance-btc-futures-usdt-perpetual") is not None

# 4b-3. Layered model admission rules (hard rejects NEVER waived by high likes; empty Placeholder-32B rejected!)
_base_m = {
    "pipeline_tag": "text-generation",
    "createdAt": "2026-12-18T00:00:00Z",
    "gated": False,
    "private": False,
    "safetensors": {"total": 32_000_000_000},
    "tags": ["license:mit"],
}
# High-like community merge MUST be rejected
assert fs.admit_discovered_model({**_base_m, "id": "random/SuperMerge-32B", "likes": 999, "tags": ["license:mit", "base_model:merge:Qwen/Qwen4"]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23")[0] is False
# High-like third-party cross-org finetune from untrusted org MUST be rejected
assert fs.admit_discovered_model({**_base_m, "id": "random/DeepSeek-Finetune-32B", "likes": 500, "tags": ["license:mit", "base_model:finetune:deepseek-ai/DeepSeek-V4"]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23")[0] is False
# Empty repo with no weights/safetensors MUST be rejected EVEN when repo name contains '-32B' and likes=999!
assert fs.admit_discovered_model({**_base_m, "id": "PrimeIntellect/EmptyRepo", "likes": 500, "safetensors": {}}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "missing_weight_evidence")
assert fs.admit_discovered_model({**_base_m, "id": "random/Placeholder-32B", "likes": 999, "safetensors": {}}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "missing_weight_evidence")
# Non-weight files (optimizer.pt, orphaned model.safetensors.index.json, adapter_model.safetensors) MUST NOT bypass weight evidence!
assert fs.admit_discovered_model({**_base_m, "id": "random/Placeholder-32B", "likes": 999, "safetensors": {}, "siblings": [{"rfilename": "optimizer.pt"}]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "missing_weight_evidence")
assert fs.admit_discovered_model({**_base_m, "id": "random/Placeholder-32B", "likes": 999, "safetensors": {}, "siblings": [{"rfilename": "model.safetensors.index.json"}]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "missing_weight_evidence")
assert fs.admit_discovered_model({**_base_m, "id": "random/Placeholder-32B", "likes": 999, "safetensors": {}, "siblings": [{"rfilename": "adapter_model.safetensors", "size": 50_000_000}]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "missing_weight_evidence")
# v3.5 strict non-zero weight size: sizeless, 0-byte, string size, adapter.safetensors & contradictory zero summaries MUST fail closed!
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "model-00001-of-00004.safetensors"}]}) is False, "Sizeless sibling bypassed weight verification!"
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "placeholder.safetensors", "size": 0}]}) is False, "0-byte placeholder bypassed weight verification!"
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "model.safetensors", "size": "999999999"}]}) is False, "String-valued size bypassed weight verification!"
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "adapter.safetensors", "size": 9999999}]}) is False, "adapter.safetensors bypassed weight verification!"
assert fs.has_verified_weight_evidence({"safetensors": {"total": 0, "totalFileSize": 0}}) is False, "Zero safetensors bypassed weight verification!"
assert fs.has_verified_weight_evidence({"safetensors": {"total": 0, "totalFileSize": 0, "parameters": {"BF16": 10_000_000}}}) is False, "Contradictory zero summary bypassed weight verification!"
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "model-00001-of-00004.safetensors", "size": 2_000_000}]}) is True
assert fs.has_verified_weight_evidence({"siblings": [{"rfilename": "pytorch_model-00001-of-00002.bin", "size": 5_000_000}]}) is True
# Real safetensors.parameters evidence (when safetensors.total is non-zero small) MUST pass weight check
assert fs.has_verified_weight_evidence({"safetensors": {"parameters": {"BF16": 10_292_777_472}, "total": 934400}}) is True
# Universal cardData.base_model & tags cross-org finetune check (zero trusted_posttrain_orgs bypasses across ALL channels!)
assert fs.admit_discovered_model({**_base_m, "id": "ornith-ai/Ornith-1.0-35B", "likes": 400, "tags": ["license:apache-2.0"], "cardData": {"base_model": "Qwen/Qwen3-32B"}}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "third_party_finetune")
assert fs.admit_discovered_model({**_base_m, "id": "ornith-ai/Ornith-1.0-35B", "likes": 400, "tags": ["license:apache-2.0"], "cardData": {"base_model": ["google/gemma-3-27b"]}}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "third_party_finetune")
for _ex_kw in ({}, {"verified_step": True}, {"companion_of_verified_step": True}, {"arena_matched": True}):
    assert fs.admit_discovered_model({**_base_m, "id": "allenai/Example-7B", "likes": 400, "tags": ["license:apache-2.0"], "cardData": {"base_model": "Qwen/X"}}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23", **_ex_kw) == (False, "third_party_finetune"), f"Cross-org bypass with {_ex_kw}!"
    # v3.5-r8 B1 probes: padded whitespace tags & uppercase BASE_MODEL:ADAPTER tags MUST fail closed on ALL 4 paths!
    assert fs.admit_discovered_model({**_base_m, "id": "allenai/PadTag-7B", "likes": 400, "tags": ["license:mit", " base_model:finetune:other/X "]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23", **_ex_kw) == (False, "third_party_finetune"), f"Padded cross-org tag bypassed with {_ex_kw}!"
    assert fs.admit_discovered_model({**_base_m, "id": "allenai/UpperAdp-7B", "likes": 400, "tags": ["license:mit", "BASE_MODEL:ADAPTER:other/X"]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23", **_ex_kw) == (False, "hard_rejected_tag"), f"Uppercase adapter tag bypassed with {_ex_kw}!"
# B1 curated parity: enrich_model MUST share provenance check (cross-org curated model gets provenanceVerified=False & definitiveReject=True!)
with mock.patch.object(fs, "fetch_json", return_value={"id": "PrimeIntellect/INTELLECT-4", "gated": False, "private": False, "tags": ["license:mit", "base_model:finetune:deepseek-ai/DeepSeek-V4-Flash-Base"], "safetensors": {"total": 32_000_000_000}}):
    _em_co = fs.enrich_model({"id": "PrimeIntellect/INTELLECT-4", "name": "INTELLECT-4", "org": "Prime Intellect", "tier": "stage", "params": "MoE", "stages": ["RL"], "reportUrl": "https://huggingface.co/PrimeIntellect/INTELLECT-4", "reportLabel": "HF Card"}, [])
    assert _em_co["provenanceVerified"] is False and _em_co["definitiveReject"] is True, f"Curated cross-org provenance bypass: {_em_co}"
# Authoritative detail rejection evidence MUST override cached/list positive fields
_merged_auth = fs._merge_raw_model(
    {"id": "x/M", "likes": 500, "gated": False, "private": False, "tags": ["license:mit"]},
    {"id": "x/M", "likes": 10, "gated": True, "private": False, "tags": ["license:other"], "cardData": {"base_model": "Qwen/Qwen3-8B"}, "_authoritative": True},
)
assert _merged_auth["gated"] is True and _merged_auth["tags"] == ["license:other"] and _merged_auth["cardData"]["base_model"] == "Qwen/Qwen3-8B", f"Authoritative rejection overridden: {_merged_auth}"
# Curated model with HF license:other MUST NOT fabricate 'MIT' and MUST get licenseVerified=False
with mock.patch.object(fs, "fetch_json", return_value={"id": "zai-org/GLM-5.3", "gated": False, "private": False, "tags": ["license:other"], "cardData": {"license": "other", "license_name": "glm-5.3"}}):
    _em = fs.enrich_model({"id": "zai-org/GLM-5.3", "name": "GLM-5.3", "org": "Z.ai", "tier": "stage", "params": "MoE", "stages": ["RL"], "reportUrl": "https://huggingface.co/zai-org/GLM-5.3", "reportLabel": "HF Card", "licenseFallback": "MIT"}, [])
    assert _em["licenseVerified"] is False and _em["license"] != "MIT", f"Fabricated MIT on license:other: {_em}"
# Cross-org post-training derivative is rejected universally in auto-discovery (curated PrimeIntellect/INTELLECT-4 remains in CURATED_MODELS)
assert fs.admit_discovered_model({**_base_m, "id": "PrimeIntellect/INTELLECT-4", "likes": 216, "tags": ["license:mit", "base_model:finetune:deepseek-ai/DeepSeek-V4-Flash-Base"]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23") == (False, "third_party_finetune")
# Official same-org RL derivative MUST be admitted
assert fs.admit_discovered_model({**_base_m, "id": "deepseek-ai/DeepSeek-V4-RL", "likes": 120, "tags": ["license:mit", "base_model:finetune:deepseek-ai/DeepSeek-V4-Base"]}, set(), set(fs.TRACKED_MODEL_ORGS), fs.TRUSTED_POSTTRAIN_ORGS, {}, "2026-11-23")[0] is True

# 4b-3b. v3.5 Unified step-checkpoint verifier, org-anchored LMArena binding, cold-cache Domyn guarantee & concurrent 429 guard
# (1) Step-checkpoint spoofing counterexamples: same-commit OID, README-only same-LFS-OID, vision config.json
_sched_v35 = fs.SCHEDULER
fs.SCHEDULER = fs.HostScheduler(deadline_s=140.0)
try:
    # 5 branches pointing to ONE targetCommit -> MUST reject
    _same_commit_refs = {"branches": [{"name": f"step-{i}000", "targetCommit": "sameoid1"} for i in range(1, 7)], "tags": []}
    with mock.patch.object(fs, "fetch_json", return_value=_same_commit_refs):
        _p1 = fs.verify_checkpoint_repo("domyn/Fake-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
        assert _p1["verified"] is False and _p1["candidateStepCommits"] == 1, f"Same-commit spoof passed: {_p1}"

    # 6 distinct commits, but README-only (identical weight lfs.oid across spot-checked commits) -> MUST reject
    _dist_refs = {"branches": [{"name": f"stage{i}-1000", "targetCommit": f"c{i}"} for i in range(1, 7)], "tags": []}
    _same_tree = [{"path": "config.json", "size": 800}, {"path": "model.safetensors", "size": 5_000_000, "lfs": {"oid": "identical_sha"}}]
    with mock.patch.object(fs, "fetch_json", side_effect=[_dist_refs, _same_tree, _same_tree]):
        _p2 = fs.verify_checkpoint_repo("domyn/ReadmeSpoof-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
        assert _p2["verified"] is False, f"README-only weight OID spoof passed: {_p2}"

    # 6 distinct commits + distinct weight OIDs, but Vision/BERT/Whisper config.json -> ALL MUST reject unconditionally!
    _tree_a = [{"path": "config.json", "size": 800}, {"path": "model.safetensors", "size": 5_000_000, "lfs": {"oid": "sha_a"}}]
    _tree_b = [{"path": "config.json", "size": 800}, {"path": "model.safetensors", "size": 5_000_000, "lfs": {"oid": "sha_b"}}]
    for _spoof_cfg in (
        b'{"architectures":["ViTForImageClassification"],"model_type":"vit"}',
        b'{"architectures":["BertLMHeadModel"],"model_type":"bert"}',
        b'{"architectures":["WhisperForConditionalGeneration"],"model_type":"whisper"}',
        b'{"architectures":["LlamaForCausalLM"],"model_type":"vit"}',
        b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}' + b" " * 100000,
    ):
        with mock.patch.object(fs, "fetch_json", side_effect=[_dist_refs, _tree_a, _tree_b]), \
             mock.patch.object(fs, "fetch_bytes", return_value=_spoof_cfg):
            _p3 = fs.verify_checkpoint_repo("domyn/Spoof-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
            assert _p3["verified"] is False and _p3["status"] == "empty", f"Spoof/oversize config passed: {_p3} for {_spoof_cfg[:60]}"

    # String-valued size in checkpoint tree MUST be rejected!
    _tree_str_sz = [{"path": "config.json", "size": 800}, {"path": "model.safetensors", "size": "999999999", "lfs": {"oid": "sha_s"}}]
    with mock.patch.object(fs, "fetch_json", side_effect=[_dist_refs, _tree_str_sz, _tree_b]):
        _p_str = fs.verify_checkpoint_repo("domyn/StrSz-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
        assert _p_str["verified"] is False, f"String-valued tree size passed: {_p_str}"

    # Numeric-aware ref ordering: step-1, step-2, step-3, step-9, step-10 MUST select step-10 as latest (NOT step-9)!
    _num_refs = {"branches": [{"name": f"step-{n}", "targetCommit": f"nc{n}"} for n in (1, 2, 3, 9, 10)], "tags": []}
    with mock.patch.object(fs, "fetch_json", side_effect=[_num_refs, _tree_a, _tree_b]), \
         mock.patch.object(fs, "fetch_bytes", return_value=b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}'):
        _p_num = fs.verify_checkpoint_repo("domyn/NumRef-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
        assert _p_num["verified"] is True and _p_num["verifiedRef"] == "step-10" and _p_num["checkpointUrl"].endswith("/tree/step-10"), f"Wrong latest ref: {_p_num}"

    # Valid LLM step checkpoint repo -> MUST pass with candidateStepCommits=6, verifiedStepCommits=2
    with mock.patch.object(fs, "fetch_json", side_effect=[_dist_refs, _tree_a, _tree_b]), \
         mock.patch.object(fs, "fetch_bytes", return_value=b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}'):
        _p4 = fs.verify_checkpoint_repo("domyn/Valid-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
        assert _p4["verified"] is True and _p4["candidateStepCommits"] == 6 and _p4["verifiedStepCommits"] == 2, f"Valid LLM step repo failed: {_p4}"

    # Concurrent 8-worker budget reservation test: limit=24 MUST complete 6 full 4-call verifications without mid-flight starvation!
    from concurrent.futures import ThreadPoolExecutor as _TPE
    import threading as _th
    _conc_lock = _th.Lock()
    _conc_budget = {"used": 0, "limit": 24}
    _conc_cache = {}
    def _conc_json(u, **kw):
        if "/refs" in u:
            return _dist_refs
        if "/tree/c1?" in u:
            return _tree_a
        return _tree_b
    with mock.patch.object(fs, "fetch_json", side_effect=_conc_json), \
         mock.patch.object(fs, "fetch_bytes", return_value=b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}'):
        with _TPE(max_workers=8) as _ex:
            _conc_res = list(_ex.map(lambda i: fs.verify_checkpoint_repo(f"domyn/C{i}-checkpoints", "domyn", _conc_cache, _conc_budget, 1800000000, cache_lock=_conc_lock), range(8)))
    assert sum(1 for r in _conc_res if r["verified"]) == 6 and _conc_budget["used"] == 24, f"Concurrent step reservation starved: {_conc_res} budget={_conc_budget}"

    # Curated tier="step" with unverified checkpoint repo MUST downgrade to "stage", clear checkpointUrl, and strip numeric/step annotations!
    with mock.patch.object(fs, "fetch_json", side_effect=[
        {"id": "common-pile/comma-v0.1-2t", "gated": False, "private": False, "tags": ["license:apache-2.0"], "safetensors": {"total": 7_000_000_000}},
        {"branches": [{"name": "main", "targetCommit": "m1"}], "tags": []},
    ]):
        _em_dg = fs.enrich_model(
            {"id": "common-pile/comma-v0.1-2t", "name": "Comma v0.1-2T", "org": "Common Pile", "tier": "step", "params": "7B", "stages": ["Pretrain(步长)", "Pretrain(360步)", "Annealing(154步)"], "reportUrl": "https://huggingface.co/common-pile/comma-v0.1-2t", "reportLabel": "HF Card"},
            [], step_cache={}, step_budget={"used": 0, "limit": 24},
        )
        assert _em_dg["tier"] == "stage" and _em_dg["stepBranches"] == 0 and _em_dg["stepVerifiedCommits"] == 0 and _em_dg["checkpointUrl"] == "", f"Curated step fail-closed downgrade failed: {_em_dg}"
        assert _em_dg["stages"] == ["Pretrain", "Annealing"], f"Numeric/step stage annotations not stripped: {_em_dg['stages']}"

    # (2) Joint (org, name) LMArena matching (reject empty/unknown org & same-name hijacking!)
    _ar_rows = [
        {"modelName": "Beam-1.0-501B-A23B", "org": "reflection", "elo": 1422.8, "rank": 12, "license": "Apache 2.0"},
        {"modelName": "Mystery-70B", "org": "", "elo": 1450.0, "rank": 5, "license": "MIT"},
        {"modelName": "UnknownLab-70B", "org": "unmapped-lab-xyz", "elo": 1440.0, "rank": 6, "license": "MIT"},
    ]
    assert fs.match_arena({"id": "example/Beam-1.0-501B-A23B", "name": "Beam-1.0-501B-A23B"}, _ar_rows) is None, "Same-name hijack matched reflection Elo!"
    assert fs.match_arena({"id": "reflection/Beam-1.0-501B-A23B", "name": "Beam-1.0-501B-A23B"}, _ar_rows)["elo"] == 1422.8
    assert fs.match_arena({"id": "anyorg/Mystery-70B", "name": "Mystery-70B"}, _ar_rows) is None, "Empty Arena org matched!"
    assert fs.match_arena({"id": "unmapped-lab-xyz/UnknownLab-70B", "name": "UnknownLab-70B"}, _ar_rows) is None, "Unmapped Arena org matched!"
    assert fs.is_arena_permissive_license("CC-BY-NC-4.0") is False, "CC-BY-NC-4.0 wrongly treated as permissive in Channel C!"
    assert fs.is_arena_permissive_license("Apache 2.0") is True and fs.is_arena_permissive_license("MIT") is True
    assert fs.arena_org_to_hf_orgs("z..ai!") == set(), "Fuzzy non-approved Arena org alias matched!"

    # (2b) Finding #4/#6/#7/#9 probes: authoritative negative persistence, schema-less stale rejection, Channel C org-keyed dedup, strict 8-call HTTP cap, per-org 18-cap!
    # Cached HTTP 403 negative on Domyn-Edge-Base MUST block a positive ranked list row!
    _neg_bt = {}
    with mock.patch.object(fs, "fetch_json", side_effect=urllib.error.HTTPError("https://hf.co", 403, "Forbidden", {}, None)):
        fs.warm_transparent_suite_seeds({}, _neg_bt, {"used": 0, "limit": 12}, fs.time.time())
    assert _neg_bt["m:domyn/domyn-edge-base"]["status"] == "private_or_gated"
    _pos_domyn_list = [{**_base_m, "id": "domyn/Domyn-Edge-Base", "likes": 500, "downloads": 50000, "tags": ["license:apache-2.0"]}]
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", return_value=_pos_domyn_list):
        _dm_neg = fs.discover_trending_models(set(), [], backtrace_cache=_neg_bt)
        assert all(m["id"] != "domyn/Domyn-Edge-Base" for m in _dm_neg), f"Cached 403 negative bypassed by list row: {_dm_neg}"

    # Schema-less stale likes cache MUST NOT admit Qwen/Stale-7B after refresh timeout!
    _stale_likes = {"Qwen": {"ts": 0, "rows": [{**_base_m, "id": "Qwen/Stale-7B", "likes": 900, "downloads": 90000}]}}
    with mock.patch.object(fs, "load_ttl_cache", side_effect=lambda p: _stale_likes if p == fs.HF_MODEL_LIKES_CACHE else {}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=TimeoutError("timeout")):
        _dm_stale = fs.discover_trending_models(set(), [])
        assert all(m["id"] != "Qwen/Stale-7B" for m in _dm_stale), f"Schema-less stale cache row admitted on timeout: {_dm_stale}"

    # Authoritative linked dataset with license:other MUST NOT be overwritten by higher-liked MIT list row!
    _ds_auth_other = {"id": "domyn/AuthOther-Mix", "likes": 1, "downloads": 100, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:other"], "cardData": {"license": "other"}}
    _ds_list_mit = {"id": "domyn/AuthOther-Mix", "likes": 999, "downloads": 99999, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:mit"], "cardData": {"license": "mit"}}
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=lambda u, **kw: _ds_auth_other if "/api/datasets/domyn/AuthOther-Mix" in u else [_ds_list_mit]):
        _ds_chk, _ = fs.discover_datasets_and_benchmarks(set(), set(), linked_datasets=["domyn/AuthOther-Mix"])
        assert all(d["id"] != "domyn/AuthOther-Mix" for d in _ds_chk), f"Authoritative license:other dataset overwritten by list MIT row: {_ds_chk}"

    # v3.5-r8 B2 cross-run & curated-phase authoritative rejection persistence probes:
    # (a) Cached authoritative HTTP-200 model with license:other MUST block next-round list claiming MIT!
    _now_b2 = fs.time.time()
    _bt_other = {
        "m:allenai/audit-7b": {
            "ts": _now_b2, "schemaVersion": fs.HF_CACHE_SCHEMA_VERSION, "status": "ok",
            "data": {**_base_m, "id": "allenai/Audit-7B", "likes": 5, "tags": ["license:other"], "cardData": {"license": "other"}},
        }
    }
    _list_mit_audit = [{**_base_m, "id": "allenai/Audit-7B", "likes": 500, "tags": ["license:mit"]}]
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=lambda u, **kw: _list_mit_audit if "?" in u else (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "NF", {}, None))):
        _b2_m = fs.discover_trending_models(set(), [], backtrace_cache=_bt_other, step_cache={}, seeded_step_budget={"used": 12, "limit": 12})
        assert all(m["id"] != "allenai/Audit-7B" for m in _b2_m), f"Cached authoritative license:other model overridden by list MIT: {_b2_m}"
    # (b) Cached authoritative HTTP-200 dataset with license:other MUST block next-round list claiming MIT even when NOT re-nominated!
    _lc_other = {
        "domyn/audit-pretraining-mix": {
            "ts": _now_b2, "schemaVersion": fs.HF_CACHE_SCHEMA_VERSION, "status": "ok",
            "data": {"id": "domyn/Audit-Pretraining-Mix", "likes": 5, "downloads": 100, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:other"], "cardData": {"license": "other"}},
        }
    }
    _ds_list_audit = [{"id": "domyn/Audit-Pretraining-Mix", "likes": 500, "downloads": 50000, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:mit"], "cardData": {"license": "mit"}}]
    with mock.patch.object(fs, "load_ttl_cache", side_effect=lambda p: dict(_lc_other) if p == fs.HF_DS_LINKED_CACHE else {}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", return_value=_ds_list_audit):
        _b2_ds, _ = fs.discover_datasets_and_benchmarks(set(), set(), linked_datasets=[])
        assert all(d["id"] != "domyn/Audit-Pretraining-Mix" for d in _b2_ds), f"Cached authoritative license:other dataset overridden by list MIT without re-nomination: {_b2_ds}"
    # (c) Curated HTTP 403 rejection propagated via rejected_ids MUST block same-round public MIT list row!
    with mock.patch.object(fs, "fetch_json", side_effect=urllib.error.HTTPError("https://hf.co", 403, "Forbidden", {}, None)):
        _em_403 = fs.enrich_model({"id": "Qwen/Qwen4-35B-A3B", "name": "Qwen4-35B-A3B", "org": "Qwen", "tier": "stage", "params": "35B", "stages": ["RL"], "reportUrl": "https://huggingface.co/Qwen/Qwen4-35B-A3B", "reportLabel": "HF Card"}, [])
        assert _em_403["definitiveReject"] is True and _em_403["hfVerified"] is False
    _list_q4 = [{**_base_m, "id": "Qwen/Qwen4-35B-A3B", "likes": 900, "tags": ["license:mit"]}]
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=lambda u, **kw: _list_q4 if "?" in u else (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "NF", {}, None))):
        _b2_cur = fs.discover_trending_models(set(), [], rejected_ids={"qwen/qwen4-35b-a3b"}, step_cache={}, seeded_step_budget={"used": 12, "limit": 12})
        assert all(m["id"] != "Qwen/Qwen4-35B-A3B" for m in _b2_cur), f"Curated 403 rejection re-admitted from list: {_b2_cur}"

    # Channel C: existing google/Shared-7B MUST NOT suppress missing reflection/Shared-7B query; CC-BY-NC MUST NOT trigger query!
    _chc_urls = []
    def _mock_chc(u, **kw):
        _chc_urls.append(u)
        if "sort=trendingScore" in u:
            return [{**_base_m, "id": "google/Shared-7B", "likes": 300, "tags": ["license:apache-2.0"]}]
        if "author=reflection&sort=likes&direction=-1&limit=15" in u:
            return [{**_base_m, "id": "reflection/Shared-7B", "likes": 250, "tags": ["license:apache-2.0"]}]
        return []
    _chc_arena = [
        {"modelName": "Shared-7B", "org": "google", "elo": 1410.0, "rank": 20, "license": "Apache 2.0"},
        {"modelName": "Shared-7B", "org": "reflection", "elo": 1415.0, "rank": 18, "license": "Apache 2.0"},
        {"modelName": "NC-Only-70B", "org": "mistral", "elo": 1430.0, "rank": 10, "license": "CC-BY-NC-4.0"},
    ]
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=_mock_chc):
        _chc_res = fs.discover_trending_models(set(), _chc_arena, step_cache={}, seeded_step_budget={"used": 12, "limit": 12})
        assert any("author=reflection&sort=likes&direction=-1&limit=15" in u for u in _chc_urls), f"Channel C suppressed reflection query: {_chc_urls}"
        assert not any("author=mistralai&sort=likes&direction=-1&limit=15" in u for u in _chc_urls), f"CC-BY-NC triggered Channel C query: {_chc_urls}"

    # Finding #7: 12 GGUF timeouts -> exact <= 8 HTTP calls & status='degraded'; 12 linked timeouts/expired -> exact <= 8 HTTP calls & dirty saved!
    _gguf_rows_12 = [
        {"id": f"bartowski/M{i:02d}-GGUF", "likes": 200, "downloads": 90000, "tags": [f"base_model:quantized:orgx/Model-{i:02d}"]}
        for i in range(12)
    ]
    _gguf_calls = {"n": 0}
    def _mock_gguf_timeout(u, **kw):
        if "sort=downloads" in u:
            return _gguf_rows_12
        if "/api/models/orgx/Model-" in u:
            _gguf_calls["n"] += 1
            raise TimeoutError("simulated timeout")
        return []
    _h_gguf = {}
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=_mock_gguf_timeout):
        fs.discover_trending_models(set(), [], health=_h_gguf, step_cache={}, seeded_step_budget={"used": 12, "limit": 12})
    assert _gguf_calls["n"] == 8 and _h_gguf["hf_gguf_backtrace"]["status"] == "degraded" and _h_gguf["hf_gguf_backtrace"]["transientErrors"] == 8 and _h_gguf["hf_gguf_backtrace"]["budgetSkipped"] == 4, f"GGUF timeout quota/telemetry failed: calls={_gguf_calls['n']} tel={_h_gguf['hf_gguf_backtrace']}"

    _lk_12 = [f"orgx/ds-pretrain-{i:02d}" for i in range(12)]
    _lk_calls = {"n": 0}
    def _mock_lk_timeout(u, **kw):
        if "/api/datasets/orgx/" in u:
            _lk_calls["n"] += 1
            raise TimeoutError("timeout")
        return []
    _h_lk = {}
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=_mock_lk_timeout):
        fs.discover_datasets_and_benchmarks(set(), set(), health=_h_lk, linked_datasets=_lk_12)
    assert _lk_calls["n"] == 8 and _h_lk["hf_linked_datasets"]["status"] == "degraded" and _h_lk["hf_linked_datasets"]["transientErrors"] == 8, f"Linked timeout quota failed: calls={_lk_calls['n']} tel={_h_lk['hf_linked_datasets']}"

    # 12 expired linked cache entries -> exact <= 8 HTTP calls AND save_atomic_json called!
    _exp_cache = {d.lower(): {"ts": 1.0, "schemaVersion": fs.HF_CACHE_SCHEMA_VERSION, "status": "ok", "data": {"id": d}} for d in _lk_12}
    _exp_calls = {"n": 0}
    _exp_saved = {"n": 0}
    def _mock_lk_exp(u, **kw):
        if "/api/datasets/orgx/" in u:
            _exp_calls["n"] += 1
            did_u = u.split("/api/datasets/", 1)[1]
            return {"id": did_u, "likes": 10, "downloads": 5000, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"]}
        return []
    with mock.patch.object(fs, "load_ttl_cache", side_effect=lambda p: dict(_exp_cache) if p == fs.HF_DS_LINKED_CACHE else {}), \
         mock.patch.object(fs, "save_atomic_json", side_effect=lambda p, o: _exp_saved.__setitem__("n", _exp_saved["n"] + (1 if p == fs.HF_DS_LINKED_CACHE else 0))), \
         mock.patch.object(fs, "fetch_json", side_effect=_mock_lk_exp):
        fs.discover_datasets_and_benchmarks(set(), set(), linked_datasets=_lk_12)
    assert _exp_calls["n"] == 8 and _exp_saved["n"] == 1, f"Expired linked cache quota/persist failed: calls={_exp_calls['n']} saved={_exp_saved['n']}"

    # Finding #9: 19 eligible cached step proofs belonging to domyn MUST be capped at MAX_AUTO_MODELS_PER_ORG (18)!
    _now_19 = fs.time.time()
    _domyn_19_models = [
        {**_base_m, "id": f"domyn/StepSuite-{i:02d}-Base", "likes": 100 - i, "downloads": 5000, "tags": ["license:apache-2.0"]}
        for i in range(19)
    ]
    _domyn_19_sc = {
        f"domyn/stepsuite-{i:02d}-base-checkpoints": {"ts": _now_19, "schemaVersion": fs.HF_CACHE_SCHEMA_VERSION, "status": "ok", "verified": True, "candidateStepCommits": 10, "verifiedStepCommits": 2, "checkpointUrl": f"https://huggingface.co/domyn/StepSuite-{i:02d}-Base-checkpoints"}
        for i in range(19)
    }
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=lambda u, **kw: _domyn_19_models if "sort=trendingScore" in u else ([] if "?" in u else (_ for _ in ()).throw(urllib.error.HTTPError(u, 404, "NF", {}, None)))):
        _cap19 = fs.discover_trending_models(set(), [], step_cache=_domyn_19_sc, seeded_step_budget={"used": 0, "limit": 12})
        _domyn_admitted = [m for m in _cap19 if m["org"].lower() == "domyn"]
        assert len(_domyn_admitted) == fs.MAX_AUTO_MODELS_PER_ORG, f"Per-org 18 cap waived for step suites: got {len(_domyn_admitted)}"

    # (3) Cold-cache deterministic Domyn 3-piece end-to-end test (curated quota exhausted, Base/SFT/Dataset absent from ranked lists, Teacher-* excluded, cap stress!)
    _domyn_base_det = {
        "id": "domyn/Domyn-Edge-Base", "pipeline_tag": "text-generation", "likes": 10, "downloads": 2549,
        "createdAt": "2026-12-15T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"],
        "safetensors": {"total": 3_930_000_000},
        "cardData": {"license": "apache-2.0", "datasets": ["domyn/Domyn-Edge-Pretraining-Mix-8.4T"]},
    }
    _domyn_sft_det = {
        "id": "domyn/Domyn-Edge-SFT", "pipeline_tag": "text-generation", "likes": 6, "downloads": 840,
        "createdAt": "2026-12-15T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0", "base_model:finetune:domyn/Domyn-Edge-Base"],
        "safetensors": {"total": 3_930_000_000},
        "cardData": {"license": "apache-2.0", "base_model": "domyn/Domyn-Edge-Base"},
    }
    _domyn_teacher = {
        "id": "domyn/Domyn-Edge-Teacher-32B", "pipeline_tag": "text-generation", "likes": 99, "downloads": 9000,
        "createdAt": "2026-12-15T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0", "base_model:finetune:domyn/Domyn-Edge-Base"],
        "safetensors": {"total": 32_000_000_000}, "cardData": {"license": "apache-2.0", "base_model": "domyn/Domyn-Edge-Base"},
    }
    _domyn_small_other = {
        "id": "domyn/Domyn-Small-v1.0", "pipeline_tag": "text-generation", "likes": 200, "downloads": 50000,
        "createdAt": "2026-12-15T00:00:00Z", "gated": False, "private": False, "tags": ["license:other"],
        "safetensors": {"total": 8_000_000_000}, "cardData": {"license": "other"},
    }
    _domyn_refs = {"branches": [{"name": f"stage{i}-pretraining-{i}T", "targetCommit": f"dc{i}"} for i in range(1, 15)], "tags": []}
    _domyn_ds_det = {
        "id": "domyn/Domyn-Edge-Pretraining-Mix-8.4T", "likes": 7, "downloads": 23504,
        "createdAt": "2026-12-15T00:00:00Z", "gated": False, "private": False,
        "tags": ["license:apache-2.0"], "cardData": {"license": "apache-2.0"},
    }
    # 25 high-like filler domyn models (exceeding per-org cap 18!) + 90 high-like filler datasets (exceeding 80-cap!)
    _filler_models = [
        {**_base_m, "id": f"domyn/HighLikeFiller-{i:02d}-7B", "likes": 500 - i, "downloads": 10000}
        for i in range(25)
    ] + [_domyn_teacher, _domyn_small_other]
    _filler_datasets = [
        {"id": f"allenai/highlike-pretrain-corpus-{i:02d}", "likes": 500 - i, "downloads": 100000, "createdAt": "2026-12-20T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"]}
        for i in range(90)
    ]
    def _mock_cold_json(url, **kw):
        if "/api/models/domyn/Domyn-Edge-Base?" in url:
            return _domyn_base_det
        if "/api/models/domyn/Domyn-Edge-SFT?" in url:
            return _domyn_sft_det
        if "/api/models/domyn/Domyn-Edge-Base-checkpoints/refs" in url:
            return _domyn_refs
        if "/api/models/domyn/Domyn-Edge-Base-checkpoints/tree/dc1?" in url:
            return _tree_a
        if "/api/models/domyn/Domyn-Edge-Base-checkpoints/tree/dc" in url:
            return _tree_b
        if "/api/datasets/domyn/Domyn-Edge-Pretraining-Mix-8.4T" in url:
            return _domyn_ds_det
        if "/api/models?" in url:
            return _filler_models
        if "/api/datasets?" in url:
            return _filler_datasets
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    assert fs.is_official_step_companion(_domyn_teacher, "domyn/Domyn-Edge-Base") is False, "Teacher-* wrongly accepted as companion!"
    assert fs.is_official_step_companion(_domyn_sft_det, "domyn/Domyn-Edge-Base") is True
    with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
         mock.patch.object(fs, "save_atomic_json"), \
         mock.patch.object(fs, "fetch_json", side_effect=_mock_cold_json), \
         mock.patch.object(fs, "fetch_bytes", return_value=b'{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2"}'):
        # Even if curated_step_budget is completely exhausted (24/24), seeded_step_budget (12) still guarantees Domyn!
        _d_models, _d_meta = fs.discover_trending_models(set(), [], step_cache={}, seeded_step_budget={"used": 0, "limit": 12}, return_meta=True)
        _d_map = {m["id"]: m for m in _d_models}
        assert "domyn/Domyn-Edge-Base" in _d_map and _d_map["domyn/Domyn-Edge-Base"]["tier"] == "step" and _d_map["domyn/Domyn-Edge-Base"]["stepBranches"] == 14 and _d_map["domyn/Domyn-Edge-Base"]["stepVerifiedCommits"] == 2, f"Domyn-Edge-Base missing or unverified under cold-cache cap stress: {_d_map.get('domyn/Domyn-Edge-Base')}"
        assert "domyn/Domyn-Edge-SFT" in _d_map, "Domyn-Edge-SFT missing under cold-cache cap stress!"
        assert "domyn/Domyn-Small-v1.0" not in _d_map, "license:other Domyn-Small leaked!"
        assert _d_meta["linkedDatasets"][0] == "domyn/Domyn-Edge-Pretraining-Mix-8.4T", f"Domyn linked dataset not first-claim: {_d_meta}"
        _d_ds, _ = fs.discover_datasets_and_benchmarks(set(), set(), extra_step_orgs=_d_meta["stepOrgs"], linked_datasets=_d_meta["linkedDatasets"])
        assert any(d["id"] == "domyn/Domyn-Edge-Pretraining-Mix-8.4T" for d in _d_ds), "Domyn dataset squeezed out by 90 high-like datasets!"

    # (4) Concurrency-safe 429 cooldown: 429 arriving WHILE worker-2 is in spacing wait MUST abort worker-2 at post-spacing admission point!
    _sched_rl = fs.HostScheduler(deadline_s=140.0)
    _urlopen_calls = {"n": 0}
    def _fake_sleep_inject_429(s):
        # Simulate another worker recording a 429 while this optional worker sleeps in spacing wait
        _sched_rl.record_rate_limit("huggingface.co", retry_after=45.0)
    def _fake_urlopen_429(req, timeout=None):
        _urlopen_calls["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "30"}, None)
    # First: single-attempt HF 429 increments rateLimited and activates cooldown monotonically
    with mock.patch.object(fs.urllib.request, "urlopen", side_effect=_fake_urlopen_429):
        try:
            _sched_rl.fetch("https://huggingface.co/api/models/test/a", timeout=5, use_memo=False, optional=False)
            raise AssertionError("Expected HTTPError 429")
        except urllib.error.HTTPError as e429:
            assert e429.code == 429
    assert _sched_rl.host_stats["huggingface.co"]["rateLimited"] == 1 and _sched_rl.is_rate_limited("huggingface.co") is True
    # Second: clear cooldown, force spacing wait, inject 429 during sleep -> post-spacing atomic admission MUST raise RateLimitPausedError with 0 urlopen!
    _sched_rl._host_429_until["huggingface.co"] = 0.0
    _sched_rl._last_start["huggingface.co"] = fs.time.monotonic() + 5.0  # forces spacing sleep
    _urlopen_before = _urlopen_calls["n"]
    with mock.patch.object(fs.time, "sleep", side_effect=_fake_sleep_inject_429), \
         mock.patch.object(fs.urllib.request, "urlopen", side_effect=_fake_urlopen_429):
        try:
            _sched_rl.fetch("https://huggingface.co/api/models/test/b", timeout=5, use_memo=False, optional=True)
            raise AssertionError("Optional request bypassed post-spacing cooldown guard!")
        except fs.RateLimitPausedError:
            pass
    assert _urlopen_calls["n"] == _urlopen_before, "Post-spacing cooled-down optional request still called urlopen!"
    # Non-blocking nit fix: Retry-After: 0 MUST fall back to 60s (NOT 15s floor!)
    _sched_ra = fs.HostScheduler(deadline_s=140.0)
    _t_ra = fs.time.monotonic()
    _sched_ra.record_rate_limit("huggingface.co", "0")
    assert _sched_ra._host_429_until["huggingface.co"] - _t_ra >= 55.0, "Retry-After:0 did not use 60s fallback!"

    # Finding #8 / B4: Strict absolute phase deadline across connect + multi-chunk read (MUST NOT breach 115s reserve on plain OR max_bytes!)
    # Connect=0.7s, Read #1=0.8s (<= 1.3s sock timeout), Read #2 wants 0.8s -> sock.settimeout MUST tighten to 0.5s before Read #2 so remaining NEVER drops below 115.0s!
    for _mb_case in (None, 65536):
        _clk = {"t": 1000.0}
        class _DeadlineSocketResp:
            headers = {}
            def __init__(self):
                self._timeout = None
                self._reads = 0
                self._sock = self
            def settimeout(self, t):
                self._timeout = t
            def read1(self, n=16384):
                self._reads += 1
                want = 0.8
                if self._timeout is not None and want > self._timeout + 1e-9:
                    _clk["t"] += self._timeout
                    raise TimeoutError("socket read timed out at exact phase deadline")
                _clk["t"] += want
                return b"chunk" if self._reads <= 2 else b""
            def read(self, n=16384):
                return self.read1(n)
            def __enter__(self): return self
            def __exit__(self, *a): return False
        def _b4_urlopen(req, timeout=None):
            assert timeout <= 1.05, f"Connect timeout exceeded half of tight 2s phase budget: {timeout}"
            _clk["t"] += 0.7
            return _DeadlineSocketResp()
        with mock.patch.object(fs.time, "monotonic", side_effect=lambda: _clk["t"]):
            _sched_iso = fs.HostScheduler(deadline_s=117.0)
            with mock.patch.object(fs.urllib.request, "urlopen", side_effect=_b4_urlopen):
                try:
                    _sched_iso.fetch("https://example.com/slow", timeout=8, use_memo=False, min_remaining=115.0, max_bytes=_mb_case)
                    raise AssertionError(f"Phase deadline breach was not caught (max_bytes={_mb_case})!")
                except TimeoutError:
                    pass
            assert _sched_iso.remaining() >= 115.0 - 1e-6, f"Phase reserve breached! remaining={_sched_iso.remaining()} (max_bytes={_mb_case})"

    # B4 multi-hop native-opener 302 redirect test: 117s remaining, 115s reserve, 2x 302 hops each taking 0.8s -> 3rd hop MUST get timeout <= 0.4s and NEVER breach 115.0s!
    import io as _io
    from email.message import Message as _EmailMsg
    for _mb_redir in (None, 65536):
        _rclk = {"t": 2000.0}
        _hop_timeouts = []
        class _RedirectResp(_io.BytesIO):
            def __init__(self, status, loc="", body=b""):
                super().__init__(body)
                self.status = status
                self.code = status
                self.reason = "Found" if status == 302 else "OK"
                self.msg = self.reason
                self.headers = _EmailMsg()
                if loc:
                    self.headers["Location"] = loc
            def info(self): return self.headers
            def geturl(self): return "https://example.com/final"
            def getcode(self): return self.status
        def _fake_https_open(self_h, req):
            t_lim = getattr(req, "timeout", None)
            _hop_timeouts.append(t_lim)
            hop_n = len(_hop_timeouts)
            want = 0.8
            if t_lim is not None and want > t_lim + 1e-9:
                _rclk["t"] += t_lim
                raise TimeoutError("redirect hop timed out at exact phase deadline")
            _rclk["t"] += want
            if hop_n <= 2:
                return _RedirectResp(302, loc=f"https://example.com/hop{hop_n + 1}", body=b"redirect")
            return _RedirectResp(200, body=b"ok")
        with mock.patch.object(fs.time, "monotonic", side_effect=lambda: _rclk["t"]), \
             mock.patch.object(fs.urllib.request.HTTPSHandler, "https_open", _fake_https_open):
            _sched_rd = fs.HostScheduler(deadline_s=117.0)
            try:
                _sched_rd.fetch("https://example.com/start", timeout=8, use_memo=False, min_remaining=115.0, max_bytes=_mb_redir)
                raise AssertionError(f"Multi-hop 302 redirect bypassed phase deadline (max_bytes={_mb_redir})!")
            except TimeoutError:
                pass
            assert len(_hop_timeouts) == 3 and _hop_timeouts[2] <= 0.45, f"3rd hop timeout not tightened: {_hop_timeouts}"
            assert _sched_rd.remaining() >= 115.0 - 1e-6, f"Multi-hop redirect breached 115s reserve: remaining={_sched_rd.remaining()} hops={_hop_timeouts}"

    # B4 slow / >8192B redirect body regression tests: closing fp immediately MUST prevent ANY slow redirect body reads!
    for _body_mode in ("two_slow_reads", "over_8192_slow"):
        _sb_clk = {"t": 3000.0}
        _sb_reads = {"n": 0}
        class _SlowRedirectBody:
            def __init__(self, status, loc=""):
                self.status = status
                self.code = status
                self.reason = "Found" if status == 302 else "OK"
                self.msg = self.reason
                self.headers = _EmailMsg()
                if loc:
                    self.headers["Location"] = loc
                self.closed = False
            def info(self): return self.headers
            def geturl(self): return "https://example.com/final"
            def getcode(self): return self.status
            def read(self, n=-1):
                _sb_reads["n"] += 1
                _sb_clk["t"] += 0.8
                return b"x" * 16384 if _body_mode == "over_8192_slow" else b"slow"
            def read1(self, n=4096):
                return self.read(n)
            def close(self):
                self.closed = True
            def __enter__(self): return self
            def __exit__(self, *a):
                self.close()
                return False
        _sb_hops = {"n": 0}
        def _sb_https_open(self_h, req):
            _sb_hops["n"] += 1
            _sb_clk["t"] += 0.4
            if _sb_hops["n"] == 1:
                return _SlowRedirectBody(302, loc="https://example.com/ok")
            return _RedirectResp(200, body=b"ok")
        with mock.patch.object(fs.time, "monotonic", side_effect=lambda: _sb_clk["t"]), \
             mock.patch.object(fs.urllib.request.HTTPSHandler, "https_open", _sb_https_open):
            _sched_sb = fs.HostScheduler(deadline_s=117.0)
            _sb_out = _sched_sb.fetch("https://example.com/start", timeout=8, use_memo=False, min_remaining=115.0)
            assert _sb_out == b"ok" and _sb_reads["n"] == 0, f"Slow redirect body was read ({_body_mode}): reads={_sb_reads['n']}"
            assert _sched_sb.remaining() >= 115.0 - 1e-6, f"Slow redirect body breached reserve ({_body_mode}): rem={_sched_sb.remaining()}"

    # Finding #5 / B3 streaming max_bytes & strict gzip (1MB plain, 1MB gzip, multi-member bomb, truncated gzip, multi-member BERT smuggling!)
    import gzip as _gz
    class _BytesResp:
        def __init__(self, data, gz_hdr=False):
            self._data = data
            self._pos = 0
            self.headers = {"Content-Encoding": "gzip"} if gz_hdr else {}
        def read1(self, n=8192):
            if self._pos >= len(self._data):
                return b""
            out = self._data[self._pos:self._pos + n]
            self._pos += len(out)
            return out
        def read(self, n=8192):
            return self.read1(n)
        def __enter__(self): return self
        def __exit__(self, *a): return False

    _llama_json = b'{"architectures":["LlamaForCausalLM"],"model_type":"llama"}'
    _bert_json = b'{"architectures":["BertLMHeadModel"],"model_type":"bert"}'
    _gz_llama = _gz.compress(_llama_json)
    _gz_bomb_m2 = _gz_llama + _gz.compress(b" " * 1_000_000)
    _gz_trunc = _gz_llama[:-8]
    _gz_smuggle_bert = _gz_llama + _gz.compress(_bert_json)
    _sched_mb = fs.HostScheduler(deadline_s=140.0)
    # Plain 1MB, single-member 1MB gzip, multi-member bomb, and truncated gzip MUST all raise ValueError inside fetch!
    for _lbl, _raw_resp, _is_gz in (
        ("plain_1mb", b" " * (1024 * 1024), False),
        ("gz_1mb", _gz.compress(b" " * (1024 * 1024)), True),
        ("gz_multimember_bomb", _gz_bomb_m2, True),
        ("gz_truncated", _gz_trunc, True),
    ):
        with mock.patch.object(fs.urllib.request, "urlopen", return_value=_BytesResp(_raw_resp, gz_hdr=_is_gz)):
            try:
                _sched_mb.fetch(f"https://huggingface.co/org/repo/resolve/c1/config.json?case={_lbl}", timeout=5, use_memo=False, max_bytes=65536)
                raise AssertionError(f"Gzip/size guard failed to reject {_lbl}!")
            except ValueError:
                pass
    # Full verify_checkpoint_repo chain MUST reject multi-member BERT smuggling, truncated gzip, and multi-member bomb!
    for _lbl, _raw_resp in (("bomb", _gz_bomb_m2), ("trunc", _gz_trunc), ("bert_smuggle", _gz_smuggle_bert)):
        with mock.patch.object(fs, "fetch_json", side_effect=[_dist_refs, _tree_a, _tree_b]), \
             mock.patch.object(fs.urllib.request, "urlopen", return_value=_BytesResp(_raw_resp, gz_hdr=True)):
            _p_gz = fs.verify_checkpoint_repo(f"domyn/Gz-{_lbl}-checkpoints", "domyn", {}, {"used": 0, "limit": 12}, 1800000000)
            assert _p_gz["verified"] is False and _p_gz["status"] == "empty", f"Checkpoint verifier accepted {_lbl} gzip: {_p_gz}"

    assert fs.PRE_STAGE_MIN_REMAINING_S > fs.MODELS_MIN_REMAINING_S > fs.CURATED_DS_MIN_REMAINING_S > fs.LEDGER_MIN_REMAINING_S
finally:
    fs.SCHEDULER = _sched_v35

# 4b-4. arXiv empty-body / XML-error vs valid-zero, phase-reserve guard, arXiv retry spacing & malformed HF row resilience
with mock.patch.object(fs, "fetch_text", return_value=""):
    r_err, st_err = fs.fetch_arxiv_query("ti:GRPO", 1800000000)
    assert r_err == [] and st_err == "error", f"Empty body not detected as error: {st_err}"
    r_rec_err, st_rec_err = fs.fetch_arxiv_recent_with_status("ti:GRPO", "rl", 1800000000)
    assert r_rec_err == [] and st_rec_err == "error", f"fetch_arxiv_recent_with_status lost error status: {st_rec_err}"
with mock.patch.object(fs, "fetch_text", return_value='<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'):
    r_zero, st_zero = fs.fetch_arxiv_query("ti:GRPO", 1800000000)
    assert r_zero == [] and st_zero == "empty_valid", f"Valid empty feed misclassified: {st_zero}"
# Phase reserve guard: starting with 66s remaining & 65s reserve MUST reject global 14s ledger call before burning reserve!
_sched_test = fs.HostScheduler(deadline_s=66.0)
try:
    _sched_test.fetch("https://huggingface.co/api/datasets?sort=likes", timeout=14, use_memo=False, min_remaining=65.0)
    raise AssertionError("Ledger fetch violated phase reserve!")
except TimeoutError:
    pass
# arXiv Retry-After: 2 MUST still enforce >= 3.0s min_iv spacing and recompute timeout before retry
_sched_ax = fs.HostScheduler(deadline_s=30.0)
_sleeps = []
_timeouts = []
_call_n = {"n": 0}
class _FakeResp:
    headers = {}
    def read(self): return b"<feed></feed>"
    def __enter__(self): return self
    def __exit__(self, *a): return False
def _fake_urlopen(req, timeout=None):
    _timeouts.append(timeout)
    _call_n["n"] += 1
    if _call_n["n"] == 1:
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "2"}, None)
    return _FakeResp()
with mock.patch.object(fs.urllib.request, "urlopen", side_effect=_fake_urlopen), \
     mock.patch.object(fs.time, "sleep", side_effect=lambda s: _sleeps.append(s)):
    _raw_ax = _sched_ax.fetch("https://export.arxiv.org/api/query?search_query=ti:GRPO", timeout=14, use_memo=False)
    assert _raw_ax == b"<feed></feed>" and len(_timeouts) == 2
    assert sum(_sleeps) >= 3.0, f"arXiv Retry-After:2 violated 3s min spacing: sleeps={_sleeps}"
# Malformed HF rows (None / non-int likes / +/-inf overflow from 1e400) mixed with valid rows MUST NOT abort discovery!
_pos_inf = json.loads("1e400")
_neg_inf = json.loads("-1e400")
assert fs._safe_int(_pos_inf) == 0 and fs._safe_int(_neg_inf) == 0 and fs._safe_int(float("nan")) == 0
_bad_full_model = {**_base_m, "id": "Qwen/BadLikes-32B", "likes": "not-an-int"}
_inf_full_model = {**_base_m, "id": "Qwen/InfLikes-32B", "likes": _pos_inf}
_ninf_full_model = {**_base_m, "id": "Qwen/NegInfLikes-32B", "likes": _neg_inf}
_good_full_model = {**_base_m, "id": "Qwen/GoodModel-32B", "likes": 300}
_bad_full_ds = {"id": "allenai/bad-likes-rl-corpus", "likes": "not-an-int", "downloads": _pos_inf, "createdAt": "2026-12-18T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"]}
_inf_full_ds = {"id": "allenai/inf-likes-rl-corpus", "likes": _neg_inf, "downloads": _pos_inf, "createdAt": "2026-12-18T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"]}
_good_full_ds = {"id": "allenai/good-rl-corpus", "likes": 120, "downloads": "oops", "createdAt": "2026-12-18T00:00:00Z", "gated": False, "private": False, "tags": ["license:apache-2.0"]}
with mock.patch.object(fs, "load_ttl_cache", return_value={}), \
     mock.patch.object(fs, "save_atomic_json"):
    _sched_prev = fs.SCHEDULER
    fs.SCHEDULER = fs.HostScheduler(deadline_s=140.0)
    try:
        with mock.patch.object(fs, "fetch_json", return_value=[None, _bad_full_model, _inf_full_model, _ninf_full_model, _good_full_model, {"id": 123}]):
            _disc_res = fs.discover_trending_models(set(), [])
            assert any(r["id"] == "Qwen/GoodModel-32B" and r.get("weightVerified") is True for r in _disc_res), f"Good model dropped on mixed malformed/inf batch: {_disc_res}"
        with mock.patch.object(fs, "fetch_json", return_value=[None, _bad_full_ds, _inf_full_ds, _good_full_ds, {"id": 456}]):
            _ds_res, _b_res = fs.discover_datasets_and_benchmarks(set(), set())
            assert any(r["id"] == "allenai/good-rl-corpus" for r in _ds_res), f"Good dataset dropped on mixed malformed/inf batch: {_ds_res}"
    finally:
        fs.SCHEDULER = _sched_prev

# build.py unified prerelease, column-index & pre-compression validation gate tests (incl. weightVerified & >360 slice alignment!)
import build as bld
_min_stream = [{"uid": "u1", "link": "https://example.com/a"}]
_good_m_row = ["org/m", "m-org", "M", "org", "0", "7B", 7.0, ["Base"], "2026-12-20", "MIT", 0, "", "", "", None, None, "", 0]
_bad_m_row = ["org/m", "m-org", "M", "org", "0", "7B", 7.0, ["Base"], "2026-12-20", "未核验", 0, "", "", "", None, None, "", 0]
_bad_step_row = ["org/s", "s-org", "S", "org", "1", "7B", 7.0, ["Pretrain"], "2026-12-20", "MIT", 10, "https://huggingface.co/org/s", "", "", None, None, "", 0]
_bad_fw_rows = [
    ["FlashAttention fa4-v4.0.0.beta45 发布", "", "desc", "https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta45", "2026-12-20", "y", "GitHub Releases", "开源框架", 25],
    ["vLLM v1.2.0beta45 发布", "", "desc", "https://github.com/vllm-project/vllm/releases/tag/v1.2.0beta45", "2026-12-20", "y", "GitHub Releases", "开源框架", 25],
    ["vLLM v1.2.0-rc1+cu128 发布", "", "desc", "https://github.com/vllm-project/vllm/releases/tag/v1.2.0-rc1+cu128/", "2026-12-20", "y", "GitHub Releases", "开源框架", 25],
    ["Tool preview 发布", "", "desc", "https://github.com/org/tool/releases/tag/v1.0.0-preview", "2026-12-20", "y", "GitHub Releases", "开源框架", 25],
    ["Tool snapshot 发布", "", "desc", "https://github.com/org/tool/releases/tag/v1.0.0-snapshot", "2026-12-20", "y", "GitHub Releases", "开源框架", 25],
]
bld.validate_data({"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []})
for _bad_label, _bad_payload, _bad_cur in [
    ("unverified model row[9]", {"stream": _min_stream, "hotTopics": [], "modelRows": [_bad_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, None),
    ("unverified step model row[17]=0", {"stream": _min_stream, "hotTopics": [], "modelRows": [_bad_step_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, None),
    ("pre-compression curated licenseVerified=False", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, {"models": [{"id": "org/m", "hfVerified": True, "licenseVerified": False, "weightVerified": True, "provenanceVerified": True}], "datasets": [], "benchmarks": []}),
    ("pre-compression curated weightVerified=False", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, {"models": [{"id": "org/m", "hfVerified": True, "licenseVerified": True, "weightVerified": False, "provenanceVerified": True}], "datasets": [], "benchmarks": []}),
    ("pre-compression curated provenanceVerified=False", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, {"models": [{"id": "org/m", "hfVerified": True, "licenseVerified": True, "weightVerified": True, "provenanceVerified": False}], "datasets": [], "benchmarks": []}),
    ("pre-compression unverified step model", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, {"models": [{"id": "org/s", "tier": "step", "stepBranches": 10, "stepVerifiedCommits": 0, "hfVerified": True, "licenseVerified": True, "weightVerified": True, "provenanceVerified": True}], "datasets": [], "benchmarks": []}),
    ("non-paper dataset with 未声明 license", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [["org/ds", "d-ds", "ds", "org", "预训练", "HF Auto", "note", "2026-12-22", "未声明", "https://huggingface.co/datasets/org/ds", "HF Dataset"]], "methodRows": [], "benchmarkRows": []}, None),
    ("pre-compression non-paper undeclared dataset", {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [["org/ds", "d-ds", "ds", "org", "预训练", "HF Auto", "note", "2026-12-22", "未声明", "https://arxiv.org/abs/2612.40958", "arXiv:2612.40958"]], "methodRows": [], "benchmarkRows": []}, {"models": [], "datasets": [{"id": "org/ds", "hfVerified": True, "licenseVerified": False, "license": "未声明", "paperLinked": False}], "benchmarks": []}),
] + [(f"prerelease framework {idx}", {"stream": _min_stream, "hotTopics": [], "modelRows": [], "datasetRows": [], "methodRows": [frow], "benchmarkRows": []}, None) for idx, frow in enumerate(_bad_fw_rows)]:
    try:
        bld.validate_data(_bad_payload, curated=_bad_cur)
        raise AssertionError(f"build.validate_data failed to block: {_bad_label}")
    except AssertionError as _ae:
        if "build.validate_data failed to block" in str(_ae):
            raise
# >MAX_BUILD_MODELS slice alignment: unverified model sorted into published top-N MUST be blocked by validate_data!
_over_cap = [{"id": f"org/m{i}", "hfVerified": True, "licenseVerified": True, "weightVerified": True, "provenanceVerified": True, "releaseDate": "2025-01-01", "arenaElo": None} for i in range(bld.MAX_BUILD_MODELS)]
_over_cap.append({"id": "org/bad_extra", "hfVerified": True, "licenseVerified": True, "weightVerified": False, "provenanceVerified": True, "releaseDate": "2026-12-23", "arenaElo": 1500})
try:
    bld.validate_data({"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row], "datasetRows": [], "methodRows": [], "benchmarkRows": []}, curated={"models": _over_cap, "datasets": [], "benchmarks": []})
    raise AssertionError("build.validate_data missed unverified extra model sorted into published top-N!")
except AssertionError as _ae:
    if "missed unverified extra" in str(_ae):
        raise

# 4b-4b. Paper-linked dataset discovery (PDF /URI -> HF API):
# Admits genuine undeclared-license paper dataset as '未声明'; rejects restrictive licenses, empty repos, and old cited upstream datasets!
import zlib as _zlib
_mock_pdf_uris = (
    b"%PDF-1.4\n1 0 obj << /URI (https://huggingface.co/datasets/hfpengmi0041/CoLES) >> endobj\n"
    b"2 0 obj << /URI (https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) >> endobj\n"
    b"3 0 obj << /URI (https://huggingface.co/datasets/orgx/CoLES-NC) >> endobj\n"
    b"4 0 obj << /URI (https://huggingface.co/datasets/orgx/CoLES-Empty) >> endobj\n"
    b"stream\n" + _zlib.compress(b"See https://huggingface.co/datasets/orgx/CoLES-MIT for open split") + b"\nendstream\n"
)
_extracted_dids = fs.extract_hf_datasets_from_pdf_bytes(_mock_pdf_uris)
assert _extracted_dids == [
    "hfpengmi0041/CoLES", "Salesforce/xlam-function-calling-60k", "orgx/CoLES-NC", "orgx/CoLES-Empty", "orgx/CoLES-MIT"
], f"PDF /URI extraction mismatch: {_extracted_dids}"

_paper_ds_api = {
    "hfpengmi0041/CoLES": {
        "id": "hfpengmi0041/CoLES", "createdAt": "2026-12-22T07:40:34.000Z", "lastModified": "2026-12-22T07:53:52.000Z",
        "likes": 0, "downloads": 58, "private": False, "gated": False,
        "tags": ["size_categories:100K<n<1M", "format:parquet", "modality:text"], "cardData": {"configs": []},
        "siblings": [{"rfilename": "README.md"}, {"rfilename": "data/math/train/train-00000-of-00001.parquet"}],
    },
    "Salesforce/xlam-function-calling-60k": {
        "id": "Salesforce/xlam-function-calling-60k", "createdAt": "2024-06-15T00:00:00.000Z",
        "likes": 500, "downloads": 99999, "private": False, "gated": False,
        "tags": ["license:cc-by-4.0"], "cardData": {"license": "cc-by-4.0"},
        "siblings": [{"rfilename": "data.parquet"}],
    },
    "orgx/CoLES-NC": {
        "id": "orgx/CoLES-NC", "createdAt": "2026-12-22T00:00:00.000Z",
        "likes": 5, "downloads": 100, "private": False, "gated": False,
        "tags": ["license:cc-by-nc-4.0"], "cardData": {"license": "cc-by-nc-4.0"},
        "siblings": [{"rfilename": "train.parquet"}],
    },
    "orgx/CoLES-Empty": {
        "id": "orgx/CoLES-Empty", "createdAt": "2026-12-22T00:00:00.000Z",
        "likes": 0, "downloads": 1, "private": False, "gated": False,
        "tags": [], "cardData": {},
        "siblings": [{"rfilename": "README.md"}, {"rfilename": ".gitattributes"}],
    },
    "orgx/CoLES-MIT": {
        "id": "orgx/CoLES-MIT", "createdAt": "2026-12-23T00:00:00.000Z",
        "likes": 2, "downloads": 20, "private": False, "gated": False,
        "tags": ["license:mit", "size_categories:10K<n<100K"], "cardData": {"license": "mit"},
        "siblings": [{"rfilename": "sub10k.parquet"}],
    },
}
with tempfile.TemporaryDirectory(prefix="yugo-paper-ds-") as ptd, \
     mock.patch.object(fs, "PAPER_DS_LINK_CACHE", Path(ptd) / "pds.json"), \
     mock.patch.object(fs, "HF_DS_LINKED_CACHE", Path(ptd) / "lk.json"), \
     mock.patch.object(fs.SCHEDULER, "fetch", return_value=_mock_pdf_uris), \
     mock.patch.object(fs, "fetch_json", side_effect=lambda u, **kw: _paper_ds_api[u.split("/api/datasets/", 1)[1]]):
    _p_health = {}
    _p_res = fs.discover_paper_linked_datasets(
        [{"title": "CoLES: A Continual Learning Evaluation Suite for Forgetting and Plasticity in LLM Post-Training",
          "link": "https://arxiv.org/abs/2612.40958", "date": "2026-12-24", "stage": "midtrain"}],
        set(), set(), health=_p_health,
    )
    _p_by_id = {d["id"]: d for d in _p_res}
    assert set(_p_by_id.keys()) == {"hfpengmi0041/CoLES", "orgx/CoLES-MIT"}, f"Paper-linked dataset filter failed: {_p_res}"
    assert _p_by_id["hfpengmi0041/CoLES"]["license"] == "未声明" and _p_by_id["hfpengmi0041/CoLES"]["licenseVerified"] is False
    assert _p_by_id["hfpengmi0041/CoLES"]["scale"] == "100K–1M" and _p_by_id["hfpengmi0041/CoLES"]["reportLabel"] == "arXiv:2612.40958"
    assert _p_by_id["orgx/CoLES-MIT"]["license"] == "MIT" and _p_by_id["orgx/CoLES-MIT"]["licenseVerified"] is True
    # Valid paper-linked undeclared dataset MUST pass build.validate_data
    bld.validate_data(
        {"stream": _min_stream, "hotTopics": [], "modelRows": [_good_m_row],
         "datasetRows": [["hfpengmi0041/CoLES", "d-hfpengmi0041coles", "CoLES", "hfpengmi0041", "SFT / 推理", "100K–1M", "方法论文公开配套数据集（arXiv:2612.40958 · 协议未声明）", "2026-12-22", "未声明", "https://arxiv.org/abs/2612.40958", "arXiv:2612.40958"]],
         "methodRows": [], "benchmarkRows": []},
        curated={"models": [], "datasets": [_p_by_id["hfpengmi0041/CoLES"]], "benchmarks": []},
    )

# arXiv gap-fill telemetry unifies queriesOk / queriesEmpty / queriesError / queryStatuses
with tempfile.TemporaryDirectory(prefix="yugo-gap-") as gtd, \
     mock.patch.object(fs, "fetch_arxiv_query", side_effect=[([], "empty_valid"), ([], "error")]):
    _, _gstat = fs.fetch_gap_filling_arxiv_methods({}, 1800000000, _dt.date(2026, 12, 23), max_queries=2, cache_path=Path(gtd) / "ax.json")
    assert _gstat["queriesOk"] == 0 and _gstat["queriesEmpty"] == 1 and _gstat["queriesError"] == 1 and _gstat["queryStatuses"] == ["empty_valid", "error"], f"Bad gap telemetry: {_gstat}"
_now_cl = 1798000000
_cl = fs.cluster_also_seen([
    {"title": "Anthropic releases new RLVR alignment study for LLMs", "link": "https://news.google.com/rss/articles/CBMi123", "date": "2026-12-22T10:00:00Z", "source": "Anthropic", "sourceKind": "lab_gnews", "summary": "RLVR study", "signal": 80},
    {"title": "Anthropic releases new RLVR alignment study for LLMs", "link": "https://www.anthropic.com/research/rlvr-alignment", "date": "2026-12-22T10:00:00Z", "source": "Anthropic", "sourceKind": "lab", "summary": "RLVR study", "signal": 80},
], _now_cl)
assert len(_cl) == 1 and _cl[0]["link"] == "https://www.anthropic.com/research/rlvr-alignment", f"Direct URL did not beat GNews redirect: {_cl}"

# 4b-5. Post-curation methods rebalancing when Qoder drops top methods
with tempfile.TemporaryDirectory(prefix="yugo-rebal-") as rtd:
    rtd_p = Path(rtd)
    raw_rb = {
        "runId": "test-run-rebal",
        "arenaPublishDate": "2026-12-20",
        "candidates": [
            {"uid": "dropmeth1111", "title": "Drop This RL Paper", "summary": "RLVR study", "link": "https://arxiv.org/abs/2612.90001", "date": "2026-12-22T01:00:00Z", "source": "arXiv", "sourceKind": "paper", "kind": "rl", "isRl": True, "isOpen": False, "signal": 10},
        ],
        "models": [],
        "datasets": [],
        "benchmarks": [],
        "methods": [
            {"uid": "dropmeth1111", "ckey": "paper:2612.90001", "title": "Drop This RL Paper", "link": "https://arxiv.org/abs/2612.90001", "date": "2026-12-22", "stage": "rl", "source": "arXiv", "form": "论文", "signal": 10, "summary": "RLVR study"},
        ],
        "methodsPool": [
            {"uid": "dropmeth1111", "ckey": "paper:2612.90001", "title": "Drop This RL Paper", "link": "https://arxiv.org/abs/2612.90001", "date": "2026-12-22", "stage": "rl", "source": "arXiv", "form": "论文", "signal": 10, "summary": "RLVR study"},
            {"uid": "keepmeth2222", "ckey": "paper:2612.90002", "title": "Keep Replacement RLVR Paper", "link": "https://arxiv.org/abs/2612.90002", "date": "2026-12-20", "stage": "rl", "source": "arXiv", "form": "论文", "signal": 30, "summary": "RLVR policy optimization for LLM"},
        ],
    }
    imp_rb = rtd_p / "imp.json"
    imp_rb.write_text(json.dumps({"author": "test", "items": {"dropmeth1111": {"keep": False, "kind": "rl", "score": 0}}}), encoding="utf-8")
    with mock.patch.object(cq, "STATE_DIR", rtd_p), mock.patch.object(cq, "CACHE_FILE", rtd_p / "c.json"), \
         mock.patch.object(cq, "OUT_FILE", rtd_p / "o.json"), mock.patch.object(cq, "LOG_FILE", rtd_p / "l.json"), \
         mock.patch.object(cq, "LOCK_FILE", rtd_p / "q.lock"):
        out_rb, _ = cq.curate(raw_rb, import_path=str(imp_rb))
        assert [m["uid"] for m in out_rb["methods"]] == ["keepmeth2222"], f"Post-drop rebalancing failed: {out_rb['methods']}"

# Counterexample: 60 RL items + 6 SFT + 6 Pretrain + 6 Data + 6 Midtrain + 6 System -> NO stage starved!
import datetime as _dt4
tday4 = _dt4.date(2026, 12, 23)
fake_hist = {}
for i in range(60):
    d_s = (tday4 - _dt4.timedelta(days=(i % 150))).isoformat()
    fake_hist[f"rl:{i}"] = {"ckey": f"rl:{i}", "uid": f"r{i}", "title": f"RL {i}", "link": f"https://arxiv.org/abs/2612.{i:05d}", "date": d_s, "stage": "rl", "source": "arXiv", "form": "论文", "signal": 50 + i}
for st in ("pretrain", "data", "midtrain", "sft", "system"):
    for j in range(6):
        d_s = (tday4 - _dt4.timedelta(days=j * 25 + 2)).isoformat()
        fake_hist[f"{st}:{j}"] = {"ckey": f"{st}:{j}", "uid": f"{st}{j}", "title": f"{st} {j}", "link": f"https://arxiv.org/abs/2611.{st[:2]}{j:03d}", "date": d_s, "stage": st, "source": "HF Papers", "form": "论文", "signal": 10 + j}
bal = fs.select_balanced_methods(fake_hist, today_bjt=tday4, per_stage_cap=24)
bal_counts = Counter(m["stage"] for m in bal)
assert bal_counts["rl"] == 24 and all(bal_counts[s] == 6 for s in ("pretrain", "data", "midtrain", "sft", "system")), f"Stage starvation: {bal_counts}"

# 4c. Atomic 180-day methods history pruning, Google News redirect rejection, prerelease purge & empty-fetch revalidation
with tempfile.TemporaryDirectory(prefix="yugo-meth-hist-") as mtd:
    mh_path = Path(mtd) / "methods-history.json"
    mh1 = fs.update_methods_history([
        {"title": "Valid GRPO Method", "link": "https://arxiv.org/abs/2610.00001", "date": "2026-10-15", "source": "HF Papers", "sourceKind": "paper", "form": "论文", "signal": 40, "summary": "RLVR policy optimization for LLM"},
        {"title": "Transient GNews GRPO Link", "link": "https://news.google.com/rss/articles/CBMi999", "date": "2026-12-20", "source": "GNews", "sourceKind": "paper", "form": "论文", "signal": 40, "summary": "RLVR policy optimization for LLM"},
        {"title": "Expired Old GRPO Method", "link": "https://arxiv.org/abs/2601.00001", "date": "2026-01-10", "source": "HF Papers", "sourceKind": "paper", "form": "论文", "signal": 99, "summary": "RLVR policy optimization for LLM"},
        {"title": "FlashAttention fa4-v4.0.0.beta45 发布", "link": "https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta45", "date": "2026-12-22", "stage": "system", "source": "GitHub Releases", "sourceKind": "framework", "form": "开源框架", "signal": 25},
    ], history_path=mh_path, today_bjt=tday4)
    assert len(mh1) == 1
    # Inject legacy prerelease + Chinese remote-sensing noise into history file; empty refresh MUST still revalidate & purge them while keeping valid rows!
    injected = dict(mh1)
    injected["legacy-beta"] = {"uid": "b1", "ckey": "legacy-beta", "title": "vLLM v1.0.0-rc.1 发布", "link": "https://github.com/vllm-project/vllm/releases/tag/v1.0.0-rc.1", "date": "2026-12-20", "stage": "system", "form": "开源框架", "signal": 25}
    injected["legacy-sat"] = {"uid": "s1", "ckey": "legacy-sat", "title": "面向遥感的卫星光谱预训练", "link": "https://arxiv.org/abs/2612.88888", "date": "2026-12-20", "stage": "pretrain", "form": "论文", "signal": 10, "summary": "遥感光谱"}
    mh_path.write_text(json.dumps(injected, ensure_ascii=False), encoding="utf-8")
    mh2 = fs.update_methods_history([], history_path=mh_path, today_bjt=tday4)
    assert len(mh2) == 1 and "legacy-beta" not in mh2 and "legacy-sat" not in mh2, f"Empty refresh failed to revalidate/preserve history: {mh2}"

# 4d. 3-state benchmark license & exact-7d transient-only grace provenance
assert fs.extract_benchmark_license({"id": "gaia-benchmark/GAIA", "gated": "auto", "tags": []}) == ("需申请授权", "gated")
assert fs.extract_benchmark_license({"id": "Idavidrein/gpqa", "gated": "auto", "tags": ["license:cc-by-4.0"]}) == ("CC-BY-4.0 · 需HF确认", "gated")
assert fs.extract_benchmark_license({"id": "princeton-nlp/SWE-bench_Verified", "gated": False, "tags": []}) == ("未核验 · 见卡片", "unverified")
assert fs.extract_benchmark_license({"id": "livecodebench/code_generation_lite", "gated": False, "tags": ["license:cc"]}) == ("CC (见卡片)", "unverified")
assert fs.extract_benchmark_license({"id": "TIGER-Lab/MMLU-Pro", "gated": False, "tags": ["license:mit"]}) == ("MIT", "open")
assert fs.extract_benchmark_license({}) == ("", "unverified")
# Grace MUST fail closed on private repo, HTTP 404, and 7.9-day-old cache, while allowing TimeoutError within 6.5 days
_now_u = _dt4.datetime.now(_dt4.timezone.utc)
_spec_b = {"id": "org/TestBench", "name": "TestBench", "org": "org", "cat": "general", "scale": "1K", "note": "test"}
_fresh_cache = {"org/TestBench": {"id": "org/TestBench", "hfVerified": True, "lastVerifiedAt": (_now_u - _dt4.timedelta(days=6, hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ")}}
_stale_cache = {"org/TestBench": {"id": "org/TestBench", "hfVerified": True, "lastVerifiedAt": (_now_u - _dt4.timedelta(days=7, hours=21)).strftime("%Y-%m-%dT%H:%M:%SZ")}}
with mock.patch.object(fs, "fetch_json", return_value={"id": "org/TestBench", "private": True}):
    assert fs.enrich_benchmark(_spec_b, _fresh_cache)["hfVerified"] is False, "Private benchmark wrongly used cached_grace!"
with mock.patch.object(fs, "fetch_json", side_effect=urllib.error.HTTPError("https://hf.co", 404, "Not Found", {}, None)):
    assert fs.enrich_benchmark(_spec_b, _fresh_cache)["hfVerified"] is False, "HTTP 404 benchmark wrongly used cached_grace!"
with mock.patch.object(fs, "fetch_json", side_effect=TimeoutError("timeout")):
    assert fs.enrich_benchmark(_spec_b, _stale_cache)["hfVerified"] is False, "7.9-day-old cache wrongly qualified for 7d grace!"
    _g_ok = fs.enrich_benchmark(_spec_b, _fresh_cache)
    assert _g_ok["hfVerified"] is True and _g_ok["verifiedMode"] == "cached_grace", f"Transient timeout failed valid grace: {_g_ok}"
print("[PASS] 4. License, 6-stage methods balance/history & 3-state benchmark provenance tests passed")

# ==================== 5. PUBLISH.PY ARTIFACT & FINGERPRINT TESTS ====================
with tempfile.TemporaryDirectory(prefix="yugo-pub-") as ptd:
    ptd_p = Path(ptd)
    (ptd_p / "site").mkdir()
    (ptd_p / "site" / "version.json").write_text(json.dumps({"contentSha": "abc123def456"}), encoding="utf-8")
    (ptd_p / "site" / "index.html").write_text('<html><head><meta name="build" content="abc123def456"></head></html>', encoding="utf-8")
    assert pub.verify_build_artifact(ptd_p)["contentSha"] == "abc123def456"
    (ptd_p / "site" / "index.html").write_text('<html><head><meta name="build" content="wrongsha"></head></html>', encoding="utf-8")
    try:
        pub.verify_build_artifact(ptd_p)
        raise AssertionError("Mismatched build meta was wrongly accepted")
    except RuntimeError as exc:
        assert "build meta" in str(exc)
print("[PASS] 5. publish.py artifact fingerprint verification passed")

# ==================== 6. REAL BUILT ARTIFACT & PROVENANCE AUDIT ====================
raw_path = ROOT / ".state" / "raw-candidates.json"
curated_path = ROOT / ".state" / "curated.json"
log_path = ROOT / ".state" / "curation-log.json"
cache_path = ROOT / ".state" / "qoder-cache.json"
html_path = ROOT / "site" / "index.html"
ver_path = ROOT / "site" / "version.json"

if not (raw_path.exists() and curated_path.exists() and html_path.exists() and ver_path.exists()):
    print("[SKIP] 6. Built artifact audit skipped on fresh clone (run fetch_sources.py -> curate_qoder.py -> build.py first)")
    print("\nALL PYTHON VERIFICATION CHECKS PASSED.")
    sys.exit(0)
raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
curated = json.loads(curated_path.read_text(encoding="utf-8"))
version = json.loads(ver_path.read_text(encoding="utf-8"))

# Every published model & dataset MUST have verified public HF repo, permissive license & (for models) real weight evidence!
for m in raw_data.get("models", []):
    assert m.get("hfVerified") is True and m.get("licenseVerified") is True and m.get("weightVerified") is True, (
        f"Unverified model shipped: {m['id']} ({m.get('license')}, weightVerified={m.get('weightVerified')})"
    )
    assert m.get("license") not in ("Open", "", "未注明", "未核验", "需申请授权", None), f"Model has unverified fake license: {m['id']}"
for d in raw_data.get("datasets", []):
    _paper_undeclared = (
        d.get("paperLinked") is True
        and d.get("licenseVerified") is False
        and d.get("license") == "未声明"
        and bool(d.get("paperArxivId"))
    )
    assert d.get("hfVerified") is True and (d.get("licenseVerified") is True or _paper_undeclared), f"Unverified dataset shipped: {d['id']} ({d.get('license')})"
    assert d.get("license") not in ("Open", "", "未注明", "未核验", "需申请授权", None), f"Dataset has unverified fake license: {d['id']}"

stream = curated["stream"]
assert 1 <= len(stream) <= cq.MAX_DAILY_ITEMS, f"Stream exceeds {cq.MAX_DAILY_ITEMS}: {len(stream)}"
counts = Counter(x["kind"] for x in stream)
for k, cap in cq.CATEGORY_CAPS.items():
    assert counts[k] <= cap, f"Category {k} exceeds cap {cap}: {counts[k]}"

raw_by_uid = {c["uid"]: c for c in raw_data["candidates"]}
raw_urls = {c["link"] for c in raw_data["candidates"]}
for it in stream:
    assert it["link"] in raw_urls, f"Stream link not traceable to raw source: {it['link']}"
    # Verify stream item summary/title against raw evidence
    src = raw_by_uid.get(it["uid"])
    assert src is not None, f"Stream uid missing in raw-candidates.json: {it['uid']}"
    src_blob = " ".join([src.get("title", ""), src.get("summary", ""), src.get("source", ""), src.get("signalText", "")])
    if it["zhTitle"] != it["title"]:
        err = cq.check_grounded_text(it["zhTitle"] + " " + it["why"], src_blob)
        assert not err, f"Ungrounded stream item {it['uid']}: {err}"

assert 1 <= len(curated["dailyBrief"]) <= 10, f"dailyBrief count out of bounds: {len(curated['dailyBrief'])}"
for b in curated["dailyBrief"]:
    assert b["refs"], "Daily brief bullet missing ref"
    ref_blob = []
    for r in b["refs"]:
        assert r["link"] in raw_urls, f"Brief link not traceable: {r['link']}"
        src = raw_by_uid.get(r["uid"])
        assert src is not None, f"Brief ref uid missing: {r['uid']}"
        ref_blob.append(src.get("title", "") + " " + src.get("summary", "") + " " + src.get("source", ""))
    err = cq.check_grounded_text(b["text"], " ".join(ref_blob))
    assert not err, f"Ungrounded dailyBrief bullet: {err} -> {b['text']}"

hot_hist_path = ROOT / ".state" / "hot-history.json"
hot_hist_urls = set()
if hot_hist_path.exists():
    hot_hist_urls = {v.get("link", "") for v in json.loads(hot_hist_path.read_text(encoding="utf-8")).values() if isinstance(v, dict)}
hot_cand_urls = {c["link"] for c in raw_data.get("hotCandidates") or []}
allowed_hot_urls = raw_urls | hot_cand_urls | hot_hist_urls
hot_topics = curated.get("hotTopics") or []
assert 1 <= len(hot_topics) <= 20, f"hotTopics out of bounds: {len(hot_topics)}"
seen_hot_links = set()
prev_hs = float("inf")
for ht in hot_topics:
    assert ht["link"] in allowed_hot_urls, f"hotTopic link not traceable: {ht['link']}"
    assert ht["link"] not in seen_hot_links, f"Duplicate hotTopic link: {ht['link']}"
    seen_hot_links.add(ht["link"])
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ht.get("date") or "")), f"Invalid hotTopic date: {ht.get('date')}"
    assert not str(ht.get("heat") or "").startswith("热议 ·"), f"Placeholder heat string leaked: {ht.get('heat')}"
    hs = float(ht.get("heatScore", 0))
    assert hs <= prev_hs + 1e-6, f"hotTopics not sorted by descending heatScore: {hs} > {prev_hs}"
    prev_hs = hs

model_ids = {m["id"] for m in raw_data.get("models", [])}
model_by_id = {m["id"]: m for m in raw_data.get("models", [])}
for required_mid in ("IFM/K2-Horizon-3.7B", "IFM/K2-Horizon-0.9B", "domyn/Domyn-Edge-Base", "domyn/Domyn-Edge-SFT"):
    assert required_mid in model_ids, f"Required model missing from ledger: {required_mid}"
for excluded_mid in ("domyn/Domyn-Small-v1.0", "stepfun-ai/Step-3.5-Flash-SFT", "deepseek-ai/Janus-Pro-7B", "Kwaipilot/KAT-Dev", "PrimeIntellect/INTELLECT-3", "PrimeIntellect/INTELLECT-4", "IFM/K2-V2-Instruct"):
    assert excluded_mid not in model_ids, f"Non-qualifying license/provenance model leaked into ledger: {excluded_mid}"
_step_cache_p = ROOT / ".state" / "hf-step-suites-cache.json"
if _step_cache_p.exists():
    _sc_obj = json.loads(_step_cache_p.read_text(encoding="utf-8"))
    for _sck, _scv in _sc_obj.items():
        if isinstance(_scv, dict) and _scv.get("schemaVersion") == fs.HF_CACHE_SCHEMA_VERSION:
            assert _scv.get("status") in ("ok", "empty", "not_found", "private_or_gated"), f"Undocumented step cache status on {_sck}: {_scv.get('status')}"
_domyn_b = model_by_id["domyn/Domyn-Edge-Base"]
assert _domyn_b.get("tier") == "step" and _domyn_b.get("stepBranches", 0) >= 10 and _domyn_b.get("stepVerifiedCommits", 0) >= 2, f"Domyn-Edge-Base step proof missing: {_domyn_b}"
assert any(d["id"] == "domyn/Domyn-Edge-Pretraining-Mix-8.4T" for d in (curated.get("datasets") or [])), "domyn/Domyn-Edge-Pretraining-Mix-8.4T missing from Open Datasets!"
assert len(model_ids) >= 100, f"Open models ledger too small: {len(model_ids)}"
for m in raw_data.get("models", []):
    assert m.get("hfVerified") is True and m.get("licenseVerified") is True and m.get("weightVerified") is True and m.get("provenanceVerified") is True, f"Unverified model in raw_data: {m['id']}"
    if m.get("tier") == "step":
        assert m.get("stepBranches", 0) >= 5 and m.get("stepVerifiedCommits", 0) >= 2, f"Unverified step model in raw_data: {m['id']}"
    assert m.get("sizeBucket") in ("small", "medium", "large", "xlarge", "unknown"), f"Bad sizeBucket on {m['id']}"
assert sum(1 for m in raw_data.get("models", []) if m.get("paramB") is not None) >= 80, "Too few models have verified paramB"

# Verify 6-stage training methods coverage (including 15d..180d historical range), zero GNews redirects & Qoder grounding
cur_methods = curated.get("methods") or []
assert len(cur_methods) >= 40, f"Methods ledger too small: {len(cur_methods)}"
meth_stage_counts = Counter(m.get("stage") for m in cur_methods)
for st in fs.METHOD_STAGES:
    assert meth_stage_counts[st] >= 3, f"Method stage {st} under-populated: {dict(meth_stage_counts)}"
import datetime as _dt6
today_bjt6 = _dt6.datetime.now(fs.BJT).date()
hist_15_180 = 0
for m in cur_methods:
    mu = urlparse(m["link"])
    assert mu.scheme == "https" and mu.netloc.lower() != "news.google.com", f"Unsafe or transient method link: {m['link']}"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(m.get("date") or "")), f"Bad method date: {m.get('date')}"
    age = (today_bjt6 - _dt6.date.fromisoformat(m["date"])).days
    assert 0 <= age < 180, f"Method date out of 180d range: {m['date']}"
    if age >= 15:
        hist_15_180 += 1
    assert m.get("form") in ("论文", "技术博客", "开源框架"), f"Unexpected method form: {m.get('form')}"
    if m.get("form") == "开源框架":
        assert not fs.is_prerelease_framework(m.get("title", ""), m.get("link", "")), f"Prerelease framework shipped: {m.get('title')} ({m.get('link')})"
    if m.get("zhTitle") and m["zhTitle"] != m.get("title"):
        m_blob = " ".join([m.get("title", ""), m.get("summary", ""), m.get("source", "")])
        m_err = cq.check_grounded_text(m["zhTitle"] + " " + m.get("why", ""), m_blob)
        assert not m_err, f"Ungrounded method curation: {m_err} -> {m['zhTitle']}"
assert hist_15_180 >= 20, f"Methods 15d..180d coverage too thin ({hist_15_180}); check 6-month history backfill"
# Verify every single (stage, time-window) cell in the post-curation 6x4 matrix is populated >= 3
cur_m_mat = fs.compute_methods_matrix(cur_methods, today_bjt6)
for st in fs.METHOD_STAGES:
    for w_i, w_cnt in enumerate(cur_m_mat[st]):
        assert w_cnt >= 3, f"Post-curation methods cell ({st}, window={w_i}) under-populated: {w_cnt} | matrix={cur_m_mat}"

# Verify open-source benchmarks ledger (HF verified live or bounded grace, all 6 categories, normalized cross-table dedup)
cur_benchmarks = curated.get("benchmarks") or []
assert len(cur_benchmarks) >= 35, f"Benchmarks ledger too small: {len(cur_benchmarks)}"
bench_cat_counts = Counter(b.get("cat") for b in cur_benchmarks)
for bc in fs.BENCHMARK_CATEGORIES:
    assert bench_cat_counts[bc] >= 4, f"Benchmark category {bc} under-populated: {dict(bench_cat_counts)}"
ds_norm_set = {fs.norm_id_key(d["id"]) for d in curated.get("datasets") or []}
for b in cur_benchmarks:
    assert b.get("hfVerified") is True, f"Unverified benchmark failed closed: {b['id']}"
    assert b.get("license") not in ("Open", "", None), f"Bad benchmark license on {b['id']}: {b.get('license')}"
    assert b.get("access") in ("open", "gated", "unverified"), f"Bad access state on {b['id']}"
    assert fs.norm_id_key(b["id"]) not in ds_norm_set, f"Cross-table duplicate id between datasets and benchmarks: {b['id']}"
for d in curated.get("datasets") or []:
    assert "评测" not in str(d.get("use") or ""), f"Dataset still labeled with eval mix-in: {d['id']} -> {d.get('use')}"
    assert not fs.is_benchmark_repo(d["id"].split("/", 1)[-1]), f"Benchmark misclassified into datasets: {d['id']}"

# Verify run-bound source-health telemetry (fail-closed on schema/runId mismatch or total source-family outage; fail-soft on individual RSS hiccup)
health_path = ROOT / ".state" / "source-health.json"
assert health_path.exists(), "source-health.json missing"
shealth = json.loads(health_path.read_text(encoding="utf-8"))
assert shealth.get("runId") and shealth["runId"] == raw_data.get("runId") == curated.get("runId"), (
    f"runId mismatch across source-health/raw/curated: {shealth.get('runId')} vs {raw_data.get('runId')} vs {curated.get('runId')}"
)
assert isinstance(shealth.get("channels"), dict) and len(shealth["channels"]) >= 15, "source-health channels incomplete"
assert (shealth.get("totals") or {}).get("models", 0) >= 100 and (shealth.get("totals") or {}).get("streamCandidates", 0) >= 20, "Core source families collapsed"
# Guard against phase starvation: RSS + HN + arXiv must not be starved out by ledger fetches
rss_ok_cnt = sum(1 for k, v in shealth["channels"].items() if k.startswith("rss:") and v.get("status") == "ok")
assert rss_ok_cnt >= 12, f"RSS phase starved or collapsed: ok={rss_ok_cnt}"
assert (shealth["channels"].get("hn_community") or {}).get("rawCount", 0) > 0, "HN community collector returned 0 items"
assert (shealth["channels"].get("arxiv_recent") or {}).get("rawCount", 0) > 0, "arXiv collector returned 0 items"
for _tel_k in ("hf_step_suites", "hf_gguf_backtrace", "hf_arena_seed", "hf_linked_datasets"):
    assert isinstance(shealth["channels"].get(_tel_k), dict) and "nominated" in shealth["channels"][_tel_k], f"Missing v3.5 channel telemetry: {_tel_k}"

# Verify curation-log honesty invariant and cache schema hygiene
if log_path.exists():
    clog = json.loads(log_path.read_text(encoding="utf-8"))
    if clog.get("qoderCalls", 0) == 0:
        assert clog["stats"].get("live_qoder", 0) == 0 and clog["stats"].get("live_qoder_substitute", 0) == 0
        assert clog.get("briefOrigin") not in ("live_qoder", "live_qoder_substitute")
if cache_path.exists():
    active_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    for ck, cv in active_cache.items():
        assert cq.is_valid_qoder_cache_entry(cv), f"Invalid entry found in active qoder-cache.json: {ck}"

html = html_path.read_text(encoding="utf-8")
raw_b = html.encode("utf-8")
gz_b = gzip.compress(raw_b, compresslevel=9)
assert len(raw_b) <= 280 * 1024, f"HTML > 280KB: {len(raw_b)}"
assert len(gz_b) <= 75 * 1024, f"Gzip > 75KB: {len(gz_b)}"
assert "rss2json" not in html and "mymemory" not in html.lower()
assert "channel-grid" not in html and "yugo.clicks" not in html
assert "arxiv.org/abs/0000." not in html, "Placeholder arXiv ID leaked into site/index.html"
assert f'<meta name="build" content="{version["contentSha"]}">' in html, "Build meta mismatch with version.json"
fetch_urls = re.findall(r"fetch\(\s*['\"]([^'\"]+)['\"]", html)
assert fetch_urls == ["https://api.open-meteo.com/v1/forecast?"], f"Unexpected browser fetches: {fetch_urls}"

print(
    f"[PASS] 6. Real built artifact & provenance audit: {len(raw_b):,}B raw / {len(gz_b):,}B gzip | "
    f"build={version['contentSha']} | {len(stream)} stream items {dict(counts)} | "
    f"methods={len(cur_methods)} (15d..180d={hist_15_180}, {dict(meth_stage_counts)}) | "
    f"benchmarks={len(cur_benchmarks)} ({dict(bench_cat_counts)}) | brief={len(curated['dailyBrief'])} (grounded)"
)
print("\nALL PYTHON VERIFICATION CHECKS PASSED.")
