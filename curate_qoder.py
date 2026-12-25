#!/usr/bin/env python3
"""
Qoder dual-model curation & deterministic anti-hallucination verifier for YuGoAI Reading Desk v3.0.
Pure Python standard library.

Strict pipeline & honesty guarantees:
  1. Resolve real qodercli binary (configured path / $YUGO_QODER_BIN / ~/.npm-global/bin/qodercli / PATH) and record
     exact entry point (binary, version, model, effort, raw return code) without leaking credentials.
  2. Model names are intentionally left blank in source code and loaded from .state/models.json,
     environment variables (YUGO_FILTER_MODEL / YUGO_SYNTH_MODEL), or CLI flags. If unconfigured,
     live LLM calls degrade cleanly to deterministic fallback.
  3. Fail-fast on auth/EPERM (max 1 short retry, then trip circuit breaker immediately).
     Hard monotonic deadline caps every attempt, backoff, and lock wait so fallback always writes cleanly.
  4. Strict sequential pipeline:
       Pass 1 (configured filterModel): filter & classify uncached items.
       Pass 2 (configured synthModel): runs ONLY on items explicitly passed by Pass 1 (keep is True).
       Selection: apply category caps & total <= 40 ceiling.
       Daily Brief: generated strictly from the final selected stream items (citing only [#uid]),
                    inside the same serial lock & monotonic deadline.
       Degradation: any failed/unprocessed/rejected branch degrades explicitly to fallback.
  4. Honest per-stage provenance & cache hygiene:
       - Only real verified Qoder runs (qoderCalls > 0) write v3.1 cache entries (qoderVerified=True).
       - Legacy/unverified/manual cache entries are rejected and never reused as Qoder output.
       - --import-curation items are tagged imported_manual and NEVER written into qoder-cache.json
         (neither kept nor dropped), nor ever mislabeled as live Qoder dual-model output.
       - The deterministic grounding validator is strictly a validator (never an author):
         rejected outputs revert explicitly to deterministic source title/excerpt fallback.
"""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".state"
RAW_FILE = STATE_DIR / "raw-candidates.json"
CACHE_FILE = STATE_DIR / "qoder-cache.json"
OUT_FILE = STATE_DIR / "curated.json"
LOG_FILE = STATE_DIR / "curation-log.json"
HOT_HISTORY_FILE = STATE_DIR / "hot-history.json"
LOCK_FILE = STATE_DIR / "qoder.lock"
MODEL_CONFIG_FILE = STATE_DIR / "models.json"

HOT_WINDOW_DAYS = 15
HOT_MAX_ITEMS = 20
BRIEF_MAX_ITEMS = 10

PROMPT_VERSION = "v3.1"
CACHE_SCHEMA_VERSION = "v3.1"
VALID_KINDS = ("model", "dataset", "rl", "pretrain", "opinion", "community")
CATEGORY_CAPS = {
    "model": 8,
    "dataset": 5,
    "rl": 10,
    "pretrain": 6,
    "opinion": 5,
    "community": 8,
}
MAX_DAILY_ITEMS = 40
BRIEF_RESERVE_S = 75.0
# Intentionally left empty in open-source code: configure in .state/models.json (see models.config.example.json & AGENTS.md)
FILTER_MODEL = ""
FILTER_EFFORT = "none"
SYNTH_MODEL = ""
SYNTH_EFFORT = "default"
BJT = timezone(timedelta(hours=8))

# Benchmark names and superlative claims that must never be invented if absent from source text
BENCHMARK_NAMES = (
    "MMLU-Pro", "MMLU", "GPQA", "AIME", "SWE-bench", "LiveCodeBench", "Terminal-Bench",
    "HumanEval", "GSM8K", "MATH-500", "ARC-AGI", "HLE", "Arena ELO", "LMArena", "BBH",
    "MMMU", "IFEval", "BFCL", "OSWorld", "BrowseComp",
)
SUPERLATIVE_ZH_RE = re.compile(
    r"排名第一|位列第一|全球第一|登顶|榜首|第一名|夺冠|最强|最佳|破纪录|刷新纪录|全面领先|显著超越|"
    r"\bSOTA\b|state[- ]of[- ]the[- ]art",
    re.I,
)
SUPERLATIVE_SRC_RE = re.compile(
    r"\b(#1|no\.?\s*1|first[- ]place|top[- ]ranked|on\s+top|beats|outperforms|surpasses|"
    r"sota|state[- ]of[- ]the[- ]art|record[- ]breaking|best[- ]performing|leading)\b|"
    r"第一|登顶|榜首|超越|刷新纪录|最佳",
    re.I,
)
AUTH_ERROR_RE = re.compile(
    r"EPERM|saved login|not logged in|auth_error|needs you to sign in|authentication failed|login failed",
    re.I,
)
SECRET_REDACT_RE = re.compile(
    r"(?i)(bearer\s+[a-z0-9._\-]+|(?:access|refresh|oauth|api|security)[_-]?token[\"'\s:=]+[^\s\"',}]+|cookie[\"'\s:=]+[^\s\"',}]+)"
)


def sanitize_err(text, limit=140):
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    s = SECRET_REDACT_RE.sub("[REDACTED]", s)
    return s[:limit]


def load_model_config(
    filter_model=None, synth_model=None, filter_effort=None, synth_effort=None, cli_binary=None, config_path=None,
):
    """Resolve model settings: CLI args > env vars > .state/models.json > module defaults (empty in repo)."""
    cfg = {}
    p = Path(config_path) if config_path else MODEL_CONFIG_FILE
    if p.exists():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg = loaded
        except Exception:
            cfg = {}
    fm = str(filter_model or os.environ.get("YUGO_FILTER_MODEL") or cfg.get("filterModel") or FILTER_MODEL or "").strip()
    fe = str(filter_effort or os.environ.get("YUGO_FILTER_EFFORT") or cfg.get("filterEffort") or FILTER_EFFORT or "none").strip()
    sm = str(synth_model or os.environ.get("YUGO_SYNTH_MODEL") or cfg.get("synthModel") or SYNTH_MODEL or "").strip()
    se = str(synth_effort or os.environ.get("YUGO_SYNTH_EFFORT") or cfg.get("synthEffort") or SYNTH_EFFORT or "default").strip()
    cb = str(cli_binary or os.environ.get("YUGO_QODER_BIN") or cfg.get("cliBinary") or "").strip()
    return {
        "filterModel": fm,
        "filterEffort": fe,
        "synthModel": sm,
        "synthEffort": se,
        "cliBinary": cb,
    }


def resolve_qoder_binary(configured_bin=""):
    """Prefer explicit config / env var / user npm-global qodercli over older fallbacks."""
    home = Path.home()
    preferred = [
        str(configured_bin or "").strip(),
        str(os.environ.get("YUGO_QODER_BIN") or "").strip(),
        str(home / ".npm-global" / "bin" / "qodercli"),
        shutil.which("qodercli") or "",
        str(home / ".qoder" / "entry" / "qoder"),
        shutil.which("qoder") or "",
    ]
    for p in preferred:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return "qodercli"


def probe_qoder_version(binary):
    try:
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=8)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0][:40]
    except Exception:
        pass
    return "unknown"


def content_hash(item):
    raw = "|".join([
        PROMPT_VERSION,
        str(item.get("uid", "")),
        str(item.get("title", "")),
        str(item.get("summary", ""))[:240],
        str(item.get("source", "")),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def is_valid_qoder_cache_entry(entry):
    """Strict schema gate: reject legacy v3.0, manual-import, or unverified cache entries."""
    if not isinstance(entry, dict):
        return False
    if entry.get("schemaVersion") != CACHE_SCHEMA_VERSION:
        return False
    if entry.get("qoderVerified") is not True:
        return False
    if entry.get("origin") not in ("live_qoder", "live_qoder_substitute"):
        return False
    if not entry.get("pass1Model"):
        return False
    if entry.get("keep") is True:
        if not entry.get("pass2Model"):
            return False
        if not str(entry.get("zh_title") or "").strip() or not str(entry.get("why") or "").strip():
            return False
    elif entry.get("keep") is not False:
        return False
    return True


def extract_number_claims(text):
    """Extract (raw_number_str, unit_kind, raw_token) pairs with strict unit awareness."""
    s = str(text or "")
    # Ignore purely structural Chinese ordinals like 第1条/3日/7天/2阶段
    cleaned = re.sub(r"[第近前约共]\s*\d+\s*[条个项种天日周年月步次段版类]", " ", s)
    unit_pat = (
        r"(?<![\d.])(\d+(?:\.\d+)?)\s*"
        r"(%|倍|x(?![a-zA-Z])|×|"
        r"[kKmMbBtT](?![a-zA-Z])|"
        r"gb(?![a-zA-Z])|tb(?![a-zA-Z])|mb(?![a-zA-Z])|ms(?![a-zA-Z])|tokens?(?![a-zA-Z])|"
        r"亿|万|千|"
        r"分(?![割词析布层子类支配段阶步享散离辨解数钟级])|"
        r"点(?![击评燃亮播])|"
        r"层(?![面级次])|"
        r"卡(?![片顿壳])|"
        r"小时|分钟|秒(?![级杀]))?"
    )
    claims = []
    for m in re.finditer(unit_pat, cleaned, re.I):
        num = m.group(1)
        unit = (m.group(2) or "").lower()
        # Allow trivial bare single digits 1..9 used grammatically or as model version (e.g. Molmo 3)
        if not unit and re.fullmatch(r"[0-9]", num):
            continue
        if unit == "%":
            kind = "percent"
        elif unit in ("倍", "x", "×"):
            kind = "mult"
        elif unit in ("k", "m", "b", "t"):
            kind = "scale:" + unit
        elif unit in ("gb", "tb", "mb", "ms"):
            kind = "tech:" + unit
        elif unit.startswith("token"):
            kind = "tech:token"
        elif unit in ("亿", "万", "千"):
            kind = "zhscale:" + unit
        elif unit in ("分", "点", "层", "卡", "小时", "分钟", "秒"):
            kind = "zhunit:" + unit
        else:
            kind = "bare"
        claims.append((num, kind, m.group(0)))
    return claims


def has_exact_number(num_str, source_low):
    """Strict numeric boundary check so '28' NEVER matches inside '128'."""
    pat = r"(?<![\d.])" + re.escape(num_str) + r"(?![\d.])"
    if re.search(pat, source_low):
        return True
    if "." not in num_str and len(num_str) >= 3:
        try:
            target = float(num_str)
            for m in re.finditer(r"(?<![\d.])(\d+\.\d+)(?![\d.])", source_low):
                if abs(float(m.group(1)) - target) <= 0.5:
                    return True
        except ValueError:
            pass
    return False


def extract_source_scaled_values(source_low):
    """Return numeric magnitudes of scaled quantities in source (e.g. 2.3 million -> 2.3e6, 100M -> 1e8)."""
    vals = []
    scale_mult = {
        "k": 1e3, "thousand": 1e3, "千": 1e3,
        "万": 1e4,
        "m": 1e6, "million": 1e6, "百万": 1e6,
        "亿": 1e8,
        "b": 1e9, "billion": 1e9, "十亿": 1e9,
        "t": 1e12, "trillion": 1e12, "万亿": 1e12,
    }
    pat = r"(?<![\d.])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(thousand|million|billion|trillion|万亿|十亿|百万|[kmbt](?![a-zA-Z])|[千万亿])"
    for m in re.finditer(pat, source_low):
        try:
            v = float(m.group(1).replace(",", "")) * scale_mult[m.group(2)]
            vals.append(v)
        except (ValueError, KeyError):
            pass
    for m in re.finditer(r"(?<![\d.])(\d{1,3}(?:,\d{3})+)(?![\d.])", source_low):
        try:
            vals.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return vals


def claim_grounded(num_str, unit_kind, source_blob):
    """Verify BOTH exact number boundary AND matching unit/scale context in source_blob."""
    low = source_blob.lower()
    if unit_kind.startswith("zhscale:"):
        zs = unit_kind.split(":", 1)[1]
        mult = {"千": 1e3, "万": 1e4, "亿": 1e8}[zs]
        try:
            target_val = float(num_str) * mult
            for sv in extract_source_scaled_values(low):
                if sv > 0 and abs(sv - target_val) / max(sv, target_val) <= 0.01:
                    return True
        except ValueError:
            pass
        return False

    if not has_exact_number(num_str, low):
        return False
    num_pat = r"(?<![\d.])" + re.escape(num_str) + r"(?![\d.])"
    if unit_kind == "percent":
        return bool(re.search(num_pat + r"\s*(%|percent|pct)", low))
    if unit_kind == "mult":
        return bool(re.search(num_pat + r"\s*(x\b|×|倍|times|fold|-?x\b)", low)) or bool(
            re.search(r"(faster|speedup|accelerat|提速|加速).{0,24}" + num_pat + r"\s*(x\b|×|倍)", low)
        )
    if unit_kind.startswith("scale:"):
        sc = unit_kind.split(":", 1)[1]
        words = {
            "k": r"(?:k\b|thousand|千)",
            "m": r"(?:m\b|million|百万)",
            "b": r"(?:b\b|billion|十亿)",
            "t": r"(?:t\b|trillion|万亿)",
        }[sc]
        return bool(re.search(num_pat + r"\s*" + words, low))
    if unit_kind.startswith("tech:"):
        tu = unit_kind.split(":", 1)[1]
        if tu == "token":
            return bool(re.search(num_pat + r"\s*(?:[kmbt]?\s*)?(?:tok|token)", low))
        return bool(re.search(num_pat + r"\s*" + re.escape(tu) + r"\b", low))
    if unit_kind.startswith("zhunit:"):
        zu = unit_kind.split(":", 1)[1]
        words = {
            "分": r"(?:分|pts?|points?|elo|score)",
            "点": r"(?:点|pts?|points?|percentage\s+points?)",
            "层": r"(?:层|layers?)",
            "卡": r"(?:卡|gpus?|h100|h800|a100|b200|tpus?)",
            "小时": r"(?:小时|hours?|hrs?|h\b)",
            "分钟": r"(?:分钟|mins?|minutes?)",
            "秒": r"(?:秒|secs?|seconds?|s\b)",
        }[zu]
        return bool(re.search(num_pat + r"\s*" + words, low)) or bool(
            re.search(words + r".{0,16}" + num_pat, low)
        )
    return True


def check_grounded_text(text, source_blob):
    """Return '' if text is strictly grounded in source_blob, else rejection reason."""
    if re.search(r"https?://|javascript:|data:", text, re.I):
        return "injected_url"
    for num_str, unit_kind, raw_tok in extract_number_claims(text):
        if not claim_grounded(num_str, unit_kind, source_blob):
            return f"ungrounded_number:{raw_tok}"
    out_low = text.lower()
    src_low = source_blob.lower()
    for bname in BENCHMARK_NAMES:
        bpat = r"(?<![a-z0-9])" + re.escape(bname.lower()) + r"(?![a-z0-9])"
        if re.search(bpat, out_low) and not re.search(bpat, src_low):
            return f"ungrounded_benchmark:{bname}"
    if SUPERLATIVE_ZH_RE.search(text) and not SUPERLATIVE_SRC_RE.search(source_blob):
        return "ungrounded_superlative"
    return ""


def validate_item_curation(raw_item, llm_entry):
    """
    Deterministic anti-hallucination validator (validator only — never authors text).
    Returns (is_valid, cleaned_dict, reject_reason).
    """
    if not isinstance(llm_entry, dict):
        return False, None, "not_dict"

    zh_title = str(llm_entry.get("zh_title") or "").strip()
    why = str(llm_entry.get("why") or "").strip()
    if not zh_title or not why:
        return False, None, "empty_text"

    if len(zh_title) > 64:
        zh_title = zh_title[:62].rstrip("，。；：") + "…"
    if len(why) > 96:
        why = why[:94].rstrip("，。；：") + "…"

    kind = llm_entry.get("kind")
    if kind not in VALID_KINDS:
        kind = raw_item.get("kind") or "pretrain"

    source_blob = " ".join([
        str(raw_item.get("title", "")),
        str(raw_item.get("summary", "")),
        str(raw_item.get("source", "")),
        str(raw_item.get("signalText", "")),
    ])

    err = check_grounded_text(zh_title + " " + why, source_blob)
    if err:
        return False, None, err

    score = llm_entry.get("score", 2)
    try:
        score = max(0, min(3, int(score)))
    except (TypeError, ValueError):
        score = 2

    keep = bool(llm_entry.get("keep", True))
    return True, {
        "keep": keep,
        "kind": kind,
        "score": score,
        "zh_title": zh_title,
        "why": why,
    }, ""


def validate_daily_brief(bullets, kept_by_uid):
    """
    Validate '今日要点' bullets: every bullet must cite at least one real [#uid]
    from kept_by_uid, contain no raw URLs, and pass full numeric/unit/benchmark/superlative grounding.
    """
    valid = []
    seen_primary = set()
    for b in bullets or []:
        if not isinstance(b, dict):
            continue
        text = str(b.get("text") or "").strip()
        refs = [str(r).strip().lstrip("#") for r in (b.get("refs") or []) if str(r).strip().lstrip("#") in kept_by_uid]
        for m in re.finditer(r"\[#([a-z0-9]{6,16})\]", text, re.I):
            uid = m.group(1)
            if uid in kept_by_uid and uid not in refs:
                refs.append(uid)
        text = re.sub(r"\s*\[#[a-z0-9]{6,16}\]", "", text, flags=re.I).strip()
        if not text or not refs:
            continue
        if refs[0] in seen_primary:
            continue
        ref_blob = " ".join(
            kept_by_uid[u]["title"] + " " + kept_by_uid[u]["summary"] + " " + kept_by_uid[u].get("source", "")
            for u in refs
        )
        if check_grounded_text(text, ref_blob):
            continue
        seen_primary.add(refs[0])
        valid.append({
            "text": text[:110],
            "refs": [
                {
                    "uid": u,
                    "source": (
                        kept_by_uid[u]["source"] + " #" + str(idx + 1)
                        if sum(1 for x in refs[:2] if kept_by_uid[x]["source"] == kept_by_uid[u]["source"]) > 1
                        else kept_by_uid[u]["source"]
                    ),
                    "link": kept_by_uid[u]["link"],
                }
                for idx, u in enumerate(refs[:2])
            ],
        })
        if len(valid) >= BRIEF_MAX_ITEMS:
            break
    return valid


def parse_json_block(raw_out):
    txt = str(raw_out or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt)
    if m:
        txt = m.group(1).strip()
    start = min((i for i in (txt.find("{"), txt.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("No JSON found in Qoder output")
    end_brace = txt.rfind("}")
    end_brack = txt.rfind("]")
    end = max(end_brace, end_brack)
    if end < start:
        raise ValueError("Truncated JSON")
    return json.loads(txt[start : end + 1])


class QoderRunner:
    """Serialized Qoder CLI caller with hard monotonic deadline, raw exit-code check, and auth fail-fast."""

    MIN_ATTEMPT_BUDGET_S = 8.0

    def __init__(self, disabled=False, max_calls=10, max_total_s=240, binary=None):
        self.disabled = disabled
        self.max_calls = max_calls
        self.max_total_s = max_total_s
        self.binary = binary or resolve_qoder_binary()
        self.version = "skipped" if disabled else probe_qoder_version(self.binary)
        self.calls = 0
        self.succeeded = 0
        self.failed = 0
        self.consecutive_failures = 0
        self.tripped = False
        self.auth_failed = False
        self.deadline = time.monotonic() + max_total_s
        self.errors = []
        self.invocations = []

    def remaining(self):
        return self.deadline - time.monotonic()

    def available(self):
        if self.disabled or self.tripped or self.auth_failed:
            return False
        if self.calls >= self.max_calls:
            return False
        if self.remaining() < self.MIN_ATTEMPT_BUDGET_S:
            return False
        return True

    def call(self, prompt, model, stage="unknown", effort="default", timeout=55):
        if not self.available():
            return None
        self.calls += 1
        backoffs = (2.0, 5.0)
        max_attempts = 2  # bounded retries; auth/EPERM stops even sooner
        for attempt in range(max_attempts):
            rem = self.remaining()
            if rem < self.MIN_ATTEMPT_BUDGET_S:
                self.errors.append(sanitize_err(f"{stage}/{model}: monotonic_deadline_reached"))
                break
            eff_timeout = max(5.0, min(float(timeout), rem - 3.0))
            t0 = time.monotonic()
            rc = None
            err_msg = ""
            is_auth_err = False
            with tempfile.TemporaryDirectory(prefix="yugo-qoder-") as tmpdir:
                try:
                    cmd = [self.binary, "-p", prompt, "-m", model, "--tools", ""]
                    if effort and effort != "default":
                        cmd.extend(["--reasoning-effort", effort])
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=eff_timeout,
                    )
                    rc = proc.returncode
                    stderr_txt = proc.stderr or ""
                    stdout_txt = proc.stdout or ""
                    if rc == 0 and stdout_txt.strip() and not AUTH_ERROR_RE.search(stderr_txt):
                        self.consecutive_failures = 0
                        self.succeeded += 1
                        self.invocations.append({
                            "stage": stage,
                            "model": model,
                            "effort": effort,
                            "rc": rc,
                            "ok": True,
                            "durationMs": int((time.monotonic() - t0) * 1000),
                        })
                        return stdout_txt.strip()
                    combined = stdout_txt + "\n" + stderr_txt
                    is_auth_err = bool(AUTH_ERROR_RE.search(stderr_txt if rc == 0 else combined))
                    first_line = combined.strip().splitlines()[0] if combined.strip() else f"exit={rc}"
                    err_msg = sanitize_err(f"rc={rc} {first_line}")
                except subprocess.TimeoutExpired:
                    rc = -124
                    err_msg = sanitize_err(f"timeout>{eff_timeout:.1f}s")
                except Exception as exc:
                    rc = -1
                    err_msg = sanitize_err(exc)

            self.errors.append(sanitize_err(f"{stage}/{model}: {err_msg}"))
            self.invocations.append({
                "stage": stage,
                "model": model,
                "effort": effort,
                "rc": rc,
                "ok": False,
                "authError": is_auth_err,
                "durationMs": int((time.monotonic() - t0) * 1000),
                "error": err_msg,
            })

            # On auth/EPERM error: at most 1 retry; if second attempt fails or budget runs out, trip immediately
            if attempt == max_attempts - 1:
                if is_auth_err:
                    self.auth_failed = True
                    self.tripped = True
                break

            sleep_s = backoffs[attempt] + random.uniform(0, 0.8)
            if self.remaining() - sleep_s < self.MIN_ATTEMPT_BUDGET_S:
                if is_auth_err:
                    self.auth_failed = True
                    self.tripped = True
                break
            time.sleep(sleep_s)

        self.failed += 1
        self.consecutive_failures += 1
        if self.consecutive_failures >= 3:
            self.tripped = True
        return None


def acquire_lock_bounded(lock_file, deadline):
    """Acquire exclusive file lock with bounded wait so lock contention cannot starve fallback."""
    fh = lock_file.open("w")
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            if time.monotonic() >= deadline - 10.0:
                fh.close()
                return None
            time.sleep(0.5)


def fallback_zh_why(item):
    """Deterministic grounded fallback when Qoder is unavailable, failed, or rejected."""
    s = item.get("summary") or ""
    if re.search(r"[\u4e00-\u9fff]{4}", s):
        return (s[:58] + "…") if len(s) > 58 else s
    if s:
        return (s[:86] + "…") if len(s) > 86 else s
    return f"{item.get('source', '公开来源')} 发布的一手技术动态。"


def build_fallback_brief(kept):
    """Deterministic grounded fallback brief (up to 6 bullets) citing real kept items."""
    bullets = []
    seen_kinds = set()
    seen_uids = set()
    for target_kind in ("model", "rl", "pretrain", "community", "opinion", "dataset"):
        for it in kept:
            if it["kind"] == target_kind and target_kind not in seen_kinds and it["uid"] not in seen_uids:
                seen_kinds.add(target_kind)
                seen_uids.add(it["uid"])
                why_clean = (it.get("why") or "").rstrip("。；， ")
                if it.get("zhTitle") != it["title"] and why_clean:
                    if len(why_clean) <= 62:
                        txt = f"{it['zhTitle']}：{why_clean}"
                    else:
                        cut = why_clean[:60]
                        trimmed = re.sub(r"[，、；：,\s]+[^，、；：,\s]*$", "", cut) or cut
                        txt = f"{it['zhTitle']}：{trimmed}…"
                else:
                    txt = it["title"][:95]
                bullets.append({
                    "text": txt,
                    "refs": [{"uid": it["uid"], "source": it["source"], "link": it["link"]}],
                })
                break
        if len(bullets) >= 6:
            break
    return bullets


def _hot_canonical_key(link):
    s = str(link or "").strip()
    m = re.search(r"/(?:abs|pdf|papers)/(\d{4}\.\d{4,5})", s)
    if m and re.search(r"(arxiv\.org|huggingface\.co)", s):
        return "paper:" + m.group(1)
    s = re.sub(r"^https?://(?:www\.)?", "", s, flags=re.I)
    return s.split("#", 1)[0].split("?", 1)[0].rstrip("/").lower()


def _hot_title_sim(a, b):
    ta = {w for w in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", str(a or "").lower())}
    tb = {w for w in re.findall(r"[a-z0-9\u4e00-\u9fff]{2,}", str(b or "").lower())}
    if not ta or not tb:
        return 0.0
    return 2.0 * len(ta & tb) / (len(ta) + len(tb))


def _hot_entity_bucket(title, zh_title=""):
    txt = (str(title or "") + " " + str(zh_title or "")).lower()
    for key in (
        "deepseek", "qwen", "mistral", "gemini", "gpt-6", "gpt-5", "claude", "opus",
        "anthropic", "openai", "thinking machines", "olmo", "gemma", "kimi", "glm",
        "nvidia", "jepa", "icml", "iclr", "skydive", "molmo", "k2-horizon", "nanbeige",
    ):
        if key in txt:
            return key
    return ""


def _infer_authentic_signal(item):
    """Extract ONLY authentic public platform engagement (HN pts, HF upvotes, GH stars); never placeholder scores."""
    rk = item.get("rawSignalKind") or "none"
    rs = int(item.get("rawSignal") or 0)
    st = str(item.get("signalText") or "").strip()
    if rk in ("hn", "hf", "gh") and rs > 0:
        if rk == "hn":
            label = st if ("HN " in st) else f"HN {rs}"
        elif rk == "hf":
            label = f"HF ↑{rs}"
        else:
            label = f"GH ★{rs / 1000:.1f}k" if rs >= 1000 else f"GH ★{rs}"
        return rk, rs, label
    m_hn = re.search(r"\bHN\s+(\d+)\b", st)
    if m_hn:
        v = int(m_hn.group(1))
        return "hn", v, st
    m_hf = re.search(r"HF\s*↑(\d+)", st)
    if m_hf:
        v = int(m_hf.group(1))
        return "hf", v, f"HF ↑{v}"
    m_gh = re.search(r"GH\s*★(\d+)", st)
    if m_gh:
        v = int(m_gh.group(1))
        return "gh", v, (f"GH ★{v / 1000:.1f}k" if v >= 1000 else f"GH ★{v}")
    return "none", 0, ""


def compute_heat_score(item, today_bjt=None):
    """Deterministic unpolluted heat score for 15-day hot topics ranking.
    - Tier 1 (authentic HN/HF/GH engagement): log-normalized 54..100.
    - Tier 2 (editorial/unmetered): 50 + 5 * curationScore (55..65), never beats viral HN/HF/GH.
    - Cross-source corroboration: applied ONCE (+3 per extra source, max +9).
    - Gentle age tie-breaker (-0.35/day) so higher heat stays ahead across 15 days."""
    if today_bjt is None:
        today_bjt = datetime.now(BJT).date()
    rk, rs, _ = _infer_authentic_signal(item)
    if rk == "hn":
        base = min(100.0, 48.0 + 15.0 * math.log10(max(1, rs)))
    elif rk == "hf":
        base = min(96.0, 54.0 + 22.0 * math.log10(max(1, rs)))
    elif rk == "gh":
        base = min(92.0, 42.0 + 14.0 * math.log10(max(1, rs)))
    else:
        sc = max(1, min(3, int(item.get("curationScore") or 2)))
        base = 50.0 + 5.0 * sc

    also_n = len(item.get("alsoSeen") or [])
    corrob = 3.0 * min(3, also_n)

    d_str = str(item.get("date") or "")[:10]
    age_days = 0
    try:
        d_obj = datetime.strptime(d_str, "%Y-%m-%d").date()
        age_days = max(0, (today_bjt - d_obj).days)
    except Exception:
        age_days = 0

    return round(base + corrob - 0.35 * age_days, 2)


def _date_to_bjt_day(iso_or_date):
    s = str(iso_or_date or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    try:
        dt_obj = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt_obj.astimezone(BJT).strftime("%Y-%m-%d")
    except Exception:
        return s[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", s) else ""


def update_hot_history(candidates, history_path=None, today_bjt=None):
    """Merge validated hot candidates into persistent 15-day rolling history atomically.
    Never wipes history on empty fetch; preserves earliest event date & peak authentic signal."""
    if history_path is None:
        history_path = STATE_DIR / "hot-history.json"
    if today_bjt is None:
        today_bjt = datetime.now(BJT).date()
    cutoff_day = (today_bjt - timedelta(days=HOT_WINDOW_DAYS - 1)).isoformat()
    today_str = today_bjt.isoformat()

    history = {}
    if history_path.exists():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                history = loaded
        except Exception:
            history = {}

    if not candidates:
        return history

    rank_pri = {"hn": 3, "hf": 2, "gh": 1, "none": 0}
    for c in candidates:
        link = str(c.get("link") or "").strip()
        if not link.startswith("https://"):
            continue
        day = _date_to_bjt_day(c.get("date"))
        if not day or day < cutoff_day or day > today_str:
            continue
        ckey = _hot_canonical_key(link)
        rk, rs, rlabel = _infer_authentic_signal(c)
        sphere = (
            "学术"
            if (c.get("kind") in ("rl", "pretrain") or c.get("sourceKind") == "paper")
            else "社区"
        )
        zh_t = c.get("zhTitle") or c.get("title") or ""
        raw_t = c.get("title") or zh_t
        ent = _hot_entity_bucket(raw_t, zh_t)

        hit_key = ckey if ckey in history else None
        if not hit_key:
            for hk, hv in history.items():
                if _hot_title_sim(hv.get("rawTitle", ""), raw_t) >= 0.62:
                    hit_key = hk
                    break
                if ent and ent == _hot_entity_bucket(hv.get("rawTitle", ""), hv.get("title", "")) and _hot_title_sim(hv.get("title", ""), zh_t) >= 0.48:
                    hit_key = hk
                    break

        if hit_key:
            ex = history[hit_key]
            if day < (ex.get("date") or "9999-99-99"):
                ex["date"] = day
            if zh_t and zh_t != raw_t and ex.get("title") == ex.get("rawTitle"):
                ex["title"] = zh_t
            ex_rk = ex.get("rawSignalKind") or "none"
            ex_rs = int(ex.get("rawSignal") or 0)
            if (rank_pri.get(rk, 0), rs) > (rank_pri.get(ex_rk, 0), ex_rs):
                ex["rawSignalKind"] = rk
                ex["rawSignal"] = rs
                ex["signalText"] = rlabel
            if c.get("discussion") and not ex.get("discussion"):
                ex["discussion"] = c["discussion"]
            ex["curationScore"] = max(int(ex.get("curationScore") or 2), int(c.get("curationScore") or 2))
            ex_also = list(ex.get("alsoSeen") or [])
            seen_srcs = {ex.get("source", "")} | {a.get("source", "") for a in ex_also}
            if c.get("source") and c["source"] not in seen_srcs:
                ex_also.append({"source": c["source"], "link": link})
                seen_srcs.add(c["source"])
            for a in c.get("alsoSeen") or []:
                if a.get("source") and a["source"] not in seen_srcs:
                    ex_also.append({"source": a["source"], "link": a.get("link", "")})
                    seen_srcs.add(a["source"])
            ex["alsoSeen"] = ex_also[:4]
        else:
            history[ckey] = {
                "uid": c["uid"],
                "sphere": sphere,
                "kind": c.get("kind", "community"),
                "title": zh_t,
                "rawTitle": raw_t,
                "link": link,
                "discussion": c.get("discussion", ""),
                "source": c.get("source", ""),
                "sourceKind": c.get("sourceKind", ""),
                "date": day,
                "rawSignalKind": rk,
                "rawSignal": rs,
                "signalText": rlabel,
                "curationScore": int(c.get("curationScore") or 2),
                "alsoSeen": list(c.get("alsoSeen") or [])[:4],
            }

    pruned = {
        k: v for k, v in history.items()
        if cutoff_day <= str(v.get("date") or "")[:10] <= today_str
    }
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = history_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(pruned, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, history_path)
    return pruned


def build_hot_topics(kept, history=None, today_bjt=None, max_items=HOT_MAX_ITEMS):
    """Build up to 20 hot topics across the last 15 days sorted strictly by unpolluted heatScore descending.
    Returns (topics_list, hot_meta_dict)."""
    if today_bjt is None:
        today_bjt = datetime.now(BJT).date()
    cutoff_day = (today_bjt - timedelta(days=HOT_WINDOW_DAYS - 1)).isoformat()
    today_str = today_bjt.isoformat()

    pool_map = {}
    if isinstance(history, dict) and history:
        for k, v in history.items():
            d = str(v.get("date") or "")[:10]
            if cutoff_day <= d <= today_str:
                pool_map[k] = dict(v)
    for k in kept or []:
        link = str(k.get("link") or "").strip()
        if not link.startswith("https://"):
            continue
        d = _date_to_bjt_day(k.get("date"))
        if not (cutoff_day <= d <= today_str):
            continue
        ckey = _hot_canonical_key(link)
        if ckey not in pool_map:
            rk, rs, rlabel = _infer_authentic_signal(k)
            sphere = "学术" if (k.get("kind") in ("rl", "pretrain") or k.get("sourceKind") == "paper") else "社区"
            pool_map[ckey] = {
                "uid": k["uid"],
                "sphere": sphere,
                "kind": k.get("kind", "community"),
                "title": k.get("zhTitle") or k.get("title") or "",
                "rawTitle": k.get("title") or "",
                "link": link,
                "discussion": k.get("discussion", ""),
                "source": k.get("source", ""),
                "sourceKind": k.get("sourceKind", ""),
                "date": d,
                "rawSignalKind": rk,
                "rawSignal": rs,
                "signalText": rlabel,
                "curationScore": int(k.get("curationScore") or 2),
                "alsoSeen": list(k.get("alsoSeen") or [])[:4],
            }

    if not pool_map:
        return [], {"days": 0, "minDate": "", "maxDate": "", "count": 0}

    scored = []
    for item in pool_map.values():
        hs = compute_heat_score(item, today_bjt=today_bjt)
        rk, rs, rlabel = _infer_authentic_signal(item)
        also_n = len(item.get("alsoSeen") or [])
        heat_disp = rlabel or (f"跨源 {also_n + 1} 处" if also_n > 0 else "")
        scored.append({
            **item,
            "heatScore": hs,
            "heat": heat_disp,
            "alsoCount": also_n,
        })

    scored.sort(key=lambda x: (x["heatScore"], x["date"], int(x.get("rawSignal") or 0)), reverse=True)

    comm_pool = [x for x in scored if x["sphere"] != "学术"]
    acad_pool = [x for x in scored if x["sphere"] == "学术"]

    picked = []
    seen_uids = set()
    seen_links = set()
    bucket_counts = {}

    def try_add(it, max_per_bucket=2):
        if it["uid"] in seen_uids or it["link"] in seen_links:
            return False
        b = _hot_entity_bucket(it.get("rawTitle", ""), it.get("title", ""))
        if b and bucket_counts.get(b, 0) >= max_per_bucket:
            return False
        seen_uids.add(it["uid"])
        seen_links.add(it["link"])
        if b:
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
        picked.append({
            "uid": it["uid"],
            "sphere": it["sphere"],
            "title": it["title"],
            "rawTitle": it["rawTitle"],
            "link": it["link"],
            "discussion": it.get("discussion", ""),
            "source": it.get("source", ""),
            "heat": it["heat"],
            "heatScore": it["heatScore"],
            "date": it["date"],
            "alsoCount": it["alsoCount"],
        })
        return True

    comm_target = min(12, max_items)
    acad_target = max(0, max_items - comm_target)
    c_n = 0
    for it in comm_pool:
        if c_n >= comm_target:
            break
        if try_add(it):
            c_n += 1
    a_n = 0
    for it in acad_pool:
        if a_n >= acad_target:
            break
        if try_add(it):
            a_n += 1
    if len(picked) < max_items:
        for it in scored:
            if len(picked) >= max_items:
                break
            try_add(it, max_per_bucket=3)

    picked.sort(key=lambda x: (x["heatScore"], x["date"]), reverse=True)
    dates = [p["date"] for p in picked if p.get("date")]
    min_d = min(dates) if dates else ""
    max_d = max(dates) if dates else ""
    span_days = 0
    if min_d and max_d:
        try:
            span_days = (datetime.strptime(max_d, "%Y-%m-%d").date() - datetime.strptime(min_d, "%Y-%m-%d").date()).days + 1
        except Exception:
            span_days = 1
    return picked, {"days": span_days, "minDate": min_d, "maxDate": max_d, "count": len(picked)}


def apply_caps_and_select(items):
    """Apply per-category daily caps and total <= 40 ceiling, preserving recency + signal."""
    ranked = sorted(
        items,
        key=lambda x: (
            x["date"][:10],
            x.get("curationScore", 2),
            len(x.get("alsoSeen") or []),
            x.get("signal", 0),
        ),
        reverse=True,
    )
    counts = {k: 0 for k in VALID_KINDS}
    chosen = []
    for it in ranked:
        if not it.get("keep", True):
            continue
        k = it["kind"] if it["kind"] in VALID_KINDS else "pretrain"
        if counts[k] >= CATEGORY_CAPS.get(k, 8):
            continue
        counts[k] += 1
        chosen.append(it)
        if len(chosen) >= MAX_DAILY_ITEMS:
            break
    chosen.sort(key=lambda x: (x["date"], x.get("curationScore", 2), x.get("signal", 0)), reverse=True)
    return chosen


def run_qoder_curation(candidates, valid_cache, runner, model_cfg=None):
    """
    Strict sequential two-pass curation ONLY for uncached candidates:
      Pass 1 (configured filterModel): filter & classify.
      Pass 2 (configured synthModel): runs ONLY on items explicitly approved (keep is True) by Pass 1.
    Items where Pass 1 or Pass 2 fails are NEVER promoted as dual-model output.
    """
    mcfg = model_cfg or load_model_config()
    f_model = mcfg.get("filterModel") or ""
    f_effort = mcfg.get("filterEffort") or "none"
    s_model = mcfg.get("synthModel") or ""
    s_effort = mcfg.get("synthEffort") or "default"
    uncached = [c for c in candidates if content_hash(c) not in valid_cache]
    if not uncached or not runner.available() or not f_model or not s_model:
        return {}

    # ---------------- Pass 1: Filter & Classify ----------------
    pass1_map = {}
    for start in range(0, min(len(uncached), 105), 35):
        if not runner.available():
            break
        batch = uncached[start : start + 35]
        batch_uids = {c["uid"] for c in batch}
        compact = [
            {"id": c["uid"], "title": c["title"][:160], "source": c["source"], "snippet": c["summary"][:320], "hint": c["kind"]}
            for c in batch
        ]
        p1 = (
            "你是大模型训练研究员的每日信息编辑。对下面每条候选条目做相关性打分与归类。\n"
            "关注重点：新模型发布、开源模型与生态、开源数据、RL/后训练方法（GRPO/RLVR/DAPO/策略优化/奖励建模等）、预训练与新兴架构、大佬/教授技术观点、近期社区与学术圈高热度讨论。\n"
            "严格排除：营销广告、普通消费级应用/股市新闻、与大模型/基础表征训练无关的机器人控制/医疗/金融论文。\n"
            "kind 只能取以下 6 个英文枚举之一：model, dataset, rl, pretrain, opinion, community。\n"
            "只输出纯 JSON 数组，每个元素格式：{\"id\":\"...\",\"keep\":true/false,\"kind\":\"...\",\"score\":0-3}，不要任何解释。\n\n"
            + json.dumps(compact, ensure_ascii=False)
        )
        used_model = f_model
        used_effort = f_effort
        substituted = False
        raw_out = runner.call(p1, f_model, stage="pass1", effort=f_effort)
        if not raw_out and runner.available():
            used_model = s_model
            used_effort = s_effort
            substituted = True
            raw_out = runner.call(p1, s_model, stage="pass1_sub", effort=s_effort)
        if not raw_out:
            continue
        try:
            parsed = parse_json_block(raw_out)
            if isinstance(parsed, list):
                for row in parsed:
                    if not isinstance(row, dict):
                        continue
                    uid = str(row.get("id") or "")
                    if uid not in batch_uids:
                        continue
                    if not isinstance(row.get("keep"), bool):
                        continue
                    kind = row.get("kind") if row.get("kind") in VALID_KINDS else None
                    try:
                        sc = max(0, min(3, int(row.get("score", 2))))
                    except (TypeError, ValueError):
                        sc = 2
                    pass1_map[uid] = {
                        "keep": row["keep"],
                        "kind": kind,
                        "score": sc,
                        "pass1Model": used_model,
                        "pass1Effort": used_effort,
                        "pass1Substituted": substituted,
                    }
        except Exception as exc:
            runner.errors.append(sanitize_err(f"pass1_parse: {exc}"))

    # ---------------- Pass 2: Chinese Synthesis ONLY for Pass-1-approved items ----------------
    passed_candidates = [
        c for c in uncached
        if c["uid"] in pass1_map and pass1_map[c["uid"]]["keep"] is True
    ]
    # Prioritize higher Pass-1 score & recency so Pass 2 covers the top candidates first
    passed_candidates.sort(
        key=lambda c: (
            pass1_map[c["uid"]]["score"],
            c["date"][:10],
            len(c.get("alsoSeen") or []),
            c.get("signal", 0),
        ),
        reverse=True,
    )
    to_synth = passed_candidates[:56]

    results = {}
    for start in range(0, len(to_synth), 20):
        # Reserve >= BRIEF_RESERVE_S (enough for this Pass-2 batch + final dailyBrief) once >=1 Pass-2 batch has run
        if not runner.available() or (start > 0 and runner.remaining() < BRIEF_RESERVE_S):
            break
        batch = to_synth[start : start + 20]
        batch_uids = {c["uid"] for c in batch}
        compact = [
            {
                "id": c["uid"],
                "title": c["title"][:180],
                "source": c["source"],
                "snippet": c["summary"][:360],
                "kind": pass1_map[c["uid"]]["kind"] or c["kind"],
            }
            for c in batch
        ]
        p2 = (
            "你是资深 LLM 研究编辑。为下面每条条目写出精炼中文标题和一句话看点。\n"
            "严格要求：\n"
            "1. zh_title：<=28个中文字，保留核心英文专名（如 GRPO/RLVR/DAPO/OLMo/Qwen/DeepSeek/Mistral/MoE）。\n"
            "2. why：<=50个中文字，直击「为什么值得大模型训练研究员关注」。\n"
            "3. 严禁编造原文未出现的任何数字、百分比、跑分、排名第一或网址；引用数字时优先保留原文写法（如 2.3M / 100M / 32B）。\n"
            "只输出纯 JSON 数组，每项格式：{\"id\":\"...\",\"zh_title\":\"...\",\"why\":\"...\"}，不要解释。\n\n"
            + json.dumps(compact, ensure_ascii=False)
        )
        used_model = s_model
        used_effort = s_effort
        substituted = False
        raw_out = runner.call(p2, s_model, stage="pass2", effort=s_effort)
        if not raw_out and runner.available():
            used_model = f_model
            used_effort = f_effort
            substituted = True
            raw_out = runner.call(p2, f_model, stage="pass2_sub", effort=f_effort)
        if not raw_out:
            continue
        try:
            parsed = parse_json_block(raw_out)
            if isinstance(parsed, list):
                for row in parsed:
                    if not isinstance(row, dict):
                        continue
                    uid = str(row.get("id") or "")
                    if uid not in batch_uids:
                        continue
                    p1r = pass1_map[uid]
                    is_sub = bool(p1r["pass1Substituted"] or substituted)
                    results[uid] = {
                        "keep": True,
                        "kind": p1r["kind"],
                        "score": p1r["score"],
                        "zh_title": row.get("zh_title", ""),
                        "why": row.get("why", ""),
                        "origin": "live_qoder_substitute" if is_sub else "live_qoder",
                        "pass1Model": p1r["pass1Model"],
                        "pass1Effort": p1r["pass1Effort"],
                        "pass2Model": used_model,
                        "pass2Effort": used_effort,
                        "qoderVerified": True,
                    }
        except Exception as exc:
            runner.errors.append(sanitize_err(f"pass2_parse: {exc}"))

    # Record explicit Pass-1 drops and explicit Pass-1-only partial degradations
    for uid, p1r in pass1_map.items():
        if uid in results:
            continue
        if p1r["keep"] is False:
            results[uid] = {
                "keep": False,
                "kind": p1r["kind"],
                "score": 0,
                "zh_title": "",
                "why": "",
                "origin": "live_qoder_substitute" if p1r["pass1Substituted"] else "live_qoder",
                "pass1Model": p1r["pass1Model"],
                "pass1Effort": p1r["pass1Effort"],
                "pass2Model": None,
                "pass2Effort": None,
                "qoderVerified": True,
            }
        else:
            # Pass 1 kept it, but Pass 2 did not produce output (budget/failure/truncation): explicit partial fallback
            results[uid] = {
                "keep": True,
                "kind": p1r["kind"],
                "score": p1r["score"],
                "zh_title": "",
                "why": "",
                "origin": "fallback_pass1_only",
                "pass1Model": p1r["pass1Model"],
                "pass1Effort": p1r["pass1Effort"],
                "pass2Model": None,
                "pass2Effort": None,
                "qoderVerified": False,
            }
    return results


def curate(
    raw_data, skip_qoder=False, import_path=None, max_total_s=240, runner=None,
    filter_model=None, synth_model=None, filter_effort=None, synth_effort=None,
):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    mcfg = load_model_config(
        filter_model=filter_model,
        synth_model=synth_model,
        filter_effort=filter_effort,
        synth_effort=synth_effort,
    )
    f_model = mcfg["filterModel"]
    f_effort = mcfg["filterEffort"]
    s_model = mcfg["synthModel"]
    s_effort = mcfg["synthEffort"]

    raw_cache = {}
    if CACHE_FILE.exists():
        try:
            loaded = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_cache = loaded
        except Exception:
            raw_cache = {}

    valid_cache = {}
    cache_rejected_invalid = 0
    for k, v in raw_cache.items():
        if is_valid_qoder_cache_entry(v):
            valid_cache[k] = v
        else:
            cache_rejected_invalid += 1

    imported_items = {}
    imported_brief = []
    import_author = "manual_import"
    if import_path:
        imp = json.loads(Path(import_path).read_text(encoding="utf-8"))
        import_author = str(imp.get("author") or "manual_import")
        if isinstance(imp.get("items"), dict):
            imported_items = imp["items"]
        elif isinstance(imp.get("items"), list):
            for row in imp["items"]:
                if isinstance(row, dict) and row.get("id"):
                    imported_items[str(row["id"])] = row
        imported_brief = imp.get("daily_brief") or []

    candidates = raw_data.get("candidates") or []
    models_configured = bool(f_model and s_model)
    if runner is None:
        runner = QoderRunner(
            disabled=skip_qoder or bool(imported_items) or (not models_configured),
            max_total_s=max_total_s,
            binary=resolve_qoder_binary(mcfg.get("cliBinary", "")),
        )
        if not skip_qoder and not imported_items and not models_configured:
            runner.errors.append("models_not_configured: set filterModel/synthModel in .state/models.json (see models.config.example.json & AGENTS.md)")
    elif not models_configured:
        f_model = f_model or "mock-filter-model"
        s_model = s_model or "mock-synth-model"
        mcfg["filterModel"] = f_model
        mcfg["synthModel"] = s_model

    live_map = {}
    lock_fh = None
    if not runner.disabled:
        lock_fh = acquire_lock_bounded(LOCK_FILE, runner.deadline)
        if lock_fh is None:
            runner.disabled = True
            runner.errors.append("lock_timeout")
        else:
            live_map = run_qoder_curation(candidates, valid_cache, runner, model_cfg=mcfg)

    try:
        stats = {
            "live_qoder": 0,
            "live_qoder_substitute": 0,
            "cache_qoder": 0,
            "imported_manual": 0,
            "fallback": 0,
            "fallback_pass1_only": 0,
            "fallback_rejected_guardrail": 0,
            "dropped_qoder": 0,
            "dropped_cache_qoder": 0,
            "dropped_imported_manual": 0,
            "cache_rejected_invalid": cache_rejected_invalid,
        }
        curated_all = []
        dropped_uids = set()
        now_bjt = datetime.now(BJT).strftime("%Y-%m-%d %H:%M")

        for c in candidates:
            chash = content_hash(c)
            entry = None
            src_origin = "fallback"

            if c["uid"] in imported_items:
                entry = imported_items[c["uid"]]
                src_origin = "imported_manual"
            elif c["uid"] in live_map:
                entry = live_map[c["uid"]]
                src_origin = entry.get("origin", "fallback")
            elif chash in valid_cache:
                entry = valid_cache[chash]
                src_origin = "cache_qoder"

            # Explicit drop branch
            if entry is not None and entry.get("keep") is False:
                dropped_uids.add(c["uid"])
                if src_origin == "imported_manual":
                    stats["dropped_imported_manual"] += 1
                    # NEVER write manual drops into qoder-cache.json!
                elif src_origin in ("live_qoder", "live_qoder_substitute"):
                    stats["dropped_qoder"] += 1
                    if runner.calls > 0 and entry.get("qoderVerified") is True:
                        valid_cache[chash] = {
                            "schemaVersion": CACHE_SCHEMA_VERSION,
                            "qoderVerified": True,
                            "origin": src_origin,
                            "keep": False,
                            "kind": entry.get("kind"),
                            "score": 0,
                            "zh_title": "",
                            "why": "",
                            "pass1Model": entry.get("pass1Model"),
                            "pass1Effort": entry.get("pass1Effort"),
                            "pass2Model": None,
                            "pass2Effort": None,
                            "cachedAtBJT": now_bjt,
                        }
                elif src_origin == "cache_qoder":
                    stats["dropped_cache_qoder"] += 1
                continue

            # Partial Pass-1-only degradation (Pass 1 kept it, Pass 2 failed/skipped)
            if entry is not None and src_origin == "fallback_pass1_only":
                stats["fallback_pass1_only"] += 1
                kind = entry.get("kind") if entry.get("kind") in VALID_KINDS else c["kind"]
                curated_all.append({
                    **c,
                    "kind": kind,
                    "isRl": bool(c.get("isRl") or kind == "rl"),
                    "zhTitle": c["title"],
                    "why": fallback_zh_why(c),
                    "curationScore": entry.get("score", 2),
                    "curationOrigin": "fallback_pass1_only",
                    "pass1Model": entry.get("pass1Model"),
                    "pass2Model": None,
                })
                continue

            # Candidate has proposed zh_title + why -> run deterministic grounding validator (validator only)
            if entry is not None:
                ok, clean, reason = validate_item_curation(c, entry)
                if ok:
                    stats[src_origin] += 1
                    if src_origin in ("live_qoder", "live_qoder_substitute") and runner.calls > 0 and entry.get("qoderVerified") is True:
                        valid_cache[chash] = {
                            "schemaVersion": CACHE_SCHEMA_VERSION,
                            "qoderVerified": True,
                            "origin": src_origin,
                            **clean,
                            "pass1Model": entry.get("pass1Model"),
                            "pass1Effort": entry.get("pass1Effort"),
                            "pass2Model": entry.get("pass2Model"),
                            "pass2Effort": entry.get("pass2Effort"),
                            "cachedAtBJT": now_bjt,
                        }
                    curated_all.append({
                        **c,
                        "kind": clean["kind"],
                        "isRl": bool(c.get("isRl") or clean["kind"] == "rl"),
                        "zhTitle": clean["zh_title"],
                        "why": clean["why"],
                        "curationScore": clean["score"],
                        "curationOrigin": src_origin,
                        "pass1Model": None if src_origin == "imported_manual" else entry.get("pass1Model"),
                        "pass2Model": None if src_origin == "imported_manual" else entry.get("pass2Model"),
                    })
                    continue
                else:
                    # Validator rejected hallucinated/ungrounded output -> explicit fallback (validator is NOT author)
                    stats["fallback_rejected_guardrail"] += 1
                    curated_all.append({
                        **c,
                        "zhTitle": c["title"],
                        "why": fallback_zh_why(c),
                        "curationScore": 2 if c["sourceKind"] in ("ledger_model", "ledger_dataset", "opinion") else 1,
                        "curationOrigin": "fallback_rejected_guardrail",
                        "validatorRejectReason": reason,
                        "pass1Model": None,
                        "pass2Model": None,
                    })
                    continue

            # Default deterministic fallback (Qoder skipped / unavailable / batch failed)
            stats["fallback"] += 1
            curated_all.append({
                **c,
                "zhTitle": c["title"],
                "why": fallback_zh_why(c),
                "curationScore": 2 if c["sourceKind"] in ("ledger_model", "ledger_dataset", "opinion") else 1,
                "curationOrigin": "fallback",
                "pass1Model": None,
                "pass2Model": None,
            })

        # Select FINAL stream BEFORE generating daily_brief
        kept = apply_caps_and_select(curated_all)
        kept_by_uid = {k["uid"]: k for k in kept}

        # Daily brief generation strictly from final selected `kept` items, inside same lock & deadline
        daily_brief = []
        brief_origin = "fallback"
        brief_model = None
        if imported_brief:
            daily_brief = validate_daily_brief(imported_brief, kept_by_uid)
            if daily_brief:
                brief_origin = "imported_manual"
        elif runner.available() and kept:
            top_for_brief = [
                {
                    "id": k["uid"],
                    "kind": k["kind"],
                    "title": k["title"][:160],
                    "zh_title": k["zhTitle"],
                    "why": k["why"],
                    "source": k["source"],
                }
                for k in kept[:24]
            ]
            bp = (
                "基于下面今日最终入选的精选条目，提炼 5–8 条「今日要点」中文速览（若今日实质重磅进展不足可写 3–5 条，宁缺毋滥、绝不凑数，按重要性从高到低排序，每条 <= 55 字）。\n"
                "每条必须聚焦一个不同的真实进展（覆盖新模型/开源模型、RL与后训练、预训练与新架构、开源数据、社区热点与大佬观点），严禁编造原文未出现的数字、跑分、排名第一或网址。\n"
                "只输出纯 JSON 数组，每项格式：{\"text\":\"...\",\"refs\":[\"条目id\"]}。\n\n"
                + json.dumps(top_for_brief, ensure_ascii=False)
            )
            used_b_model = s_model
            used_b_sub = False
            raw_b = runner.call(bp, s_model, stage="brief", effort=s_effort)
            if not raw_b and runner.available():
                used_b_model = f_model
                used_b_sub = True
                raw_b = runner.call(bp, f_model, stage="brief_sub", effort=f_effort)
            if raw_b:
                try:
                    daily_brief = validate_daily_brief(parse_json_block(raw_b), kept_by_uid)
                    if daily_brief:
                        brief_origin = "live_qoder_substitute" if used_b_sub else "live_qoder"
                        brief_model = used_b_model
                except Exception as exc:
                    runner.errors.append(sanitize_err(f"brief_parse: {exc}"))
                    daily_brief = []

        # Persist ONLY verified v3.1 Qoder cache & rolling 15-day hot-topics history atomically inside lock
        if len(valid_cache) > 400:
            keys = list(valid_cache.keys())[-400:]
            valid_cache = {k: valid_cache[k] for k in keys}
        CACHE_FILE.write_text(json.dumps(valid_cache, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        curated_by_uid = {x["uid"]: x for x in curated_all}
        hot_feed = list(curated_all)
        for hc in raw_data.get("hotCandidates") or []:
            if hc.get("uid") in dropped_uids or hc.get("uid") in curated_by_uid:
                continue
            ch = content_hash(hc)
            cached = valid_cache.get(ch)
            if cached and cached.get("keep") is False:
                continue
            if cached and cached.get("zh_title"):
                hot_feed.append({**hc, "zhTitle": cached["zh_title"], "curationScore": cached.get("score", 2)})
            else:
                hot_feed.append({**hc, "zhTitle": hc["title"], "curationScore": 2})

        hot_history = update_hot_history(hot_feed, history_path=STATE_DIR / "hot-history.json")
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
                lock_fh.close()
            except Exception:
                pass

    if not daily_brief:
        daily_brief = build_fallback_brief(kept)
        brief_origin = "fallback"
        brief_model = None

    # Hard honesty invariant: if qodercli never ran, live_qoder counts MUST be 0
    if runner.calls == 0:
        assert stats["live_qoder"] == 0 and stats["live_qoder_substitute"] == 0 and stats["dropped_qoder"] == 0, (
            f"Honesty invariant violated: qoderCalls=0 but live stats nonzero: {stats}"
        )
        assert brief_origin not in ("live_qoder", "live_qoder_substitute"), (
            f"Honesty invariant violated: qoderCalls=0 but briefOrigin={brief_origin}"
        )

    # Enrich 6-stage methods ledger AFTER Qoder drops and RE-BALANCE from the deeper methodsPool so drops never leave stage holes
    curated_by_ckey = {_hot_canonical_key(x["link"]): x for x in curated_all if x.get("link")}
    raw_pool = raw_data.get("methodsPool") or raw_data.get("methods") or []
    surviving_methods = {}
    for m in raw_pool:
        if m.get("uid") in dropped_uids:
            continue
        matched = (
            kept_by_uid.get(m.get("uid"))
            or curated_by_uid.get(m.get("uid"))
            or curated_by_ckey.get(_hot_canonical_key(m.get("link", "")))
        )
        zh_title = m["title"]
        why_txt = fallback_zh_why(m)
        meth_origin = "fallback"
        if matched and matched.get("zhTitle"):
            ok_m, clean_m, _ = validate_item_curation(
                m, {"zh_title": matched["zhTitle"], "why": matched.get("why") or why_txt}
            )
            if ok_m:
                zh_title = clean_m["zh_title"]
                why_txt = clean_m["why"]
                meth_origin = matched.get("curationOrigin", "fallback")
        else:
            ch = content_hash(m)
            cached = valid_cache.get(ch)
            if cached and cached.get("keep") is False:
                continue
            if cached and cached.get("zh_title"):
                ok_m, clean_m, _ = validate_item_curation(m, cached)
                if ok_m:
                    zh_title = clean_m["zh_title"]
                    why_txt = clean_m["why"]
                    meth_origin = "cache_qoder"
        stage = m.get("stage") or ("rl" if m.get("subcat") == "rl" else "pretrain")
        ck = m.get("ckey") or _hot_canonical_key(m.get("link", "")) or m.get("uid") or m["title"]
        surviving_methods[ck] = {
            **m,
            "ckey": ck,
            "stage": stage,
            "secondaryStage": m.get("secondaryStage", ""),
            "zhTitle": zh_title,
            "why": why_txt,
            "methodOrigin": meth_origin,
        }

    # Re-balance post-drop across 6 stages x 4 time buckets (round-robin historical backfill)
    today_bjt_m = datetime.now(BJT).date()
    stages_order = ("pretrain", "data", "midtrain", "sft", "rl", "system")
    by_st_m = {st: [] for st in stages_order}
    for v in surviving_methods.values():
        st = v.get("stage")
        if st not in by_st_m:
            continue
        try:
            age = (today_bjt_m - datetime.strptime(str(v.get("date") or "")[:10], "%Y-%m-%d").date()).days
        except Exception:
            continue
        if 0 <= age < 180:
            by_st_m[st].append((age, v))
    methods = []
    b_specs = ((0, 14, 7), (15, 29, 5), (30, 89, 6), (90, 179, 6))
    for st in stages_order:
        pool_st = by_st_m[st]
        if not pool_st:
            continue
        picked_k = set()
        st_rows = []
        b_rem = []
        for lo, hi, qn in b_specs:
            bi = [v for age, v in pool_st if lo <= age <= hi]
            bi.sort(key=lambda x: (1 if x.get("form") == "开源框架" else 0, int(x.get("signal") or 0), x.get("date", "")), reverse=True)
            for it in bi[:qn]:
                if it["ckey"] not in picked_k:
                    picked_k.add(it["ckey"])
                    st_rows.append(it)
            b_rem.append([it for it in bi[qn:] if it["ckey"] not in picked_k])
        while len(st_rows) < 24:
            prog = False
            for idx in (3, 2, 1, 0):
                if len(st_rows) >= 24:
                    break
                while b_rem[idx]:
                    cand = b_rem[idx].pop(0)
                    if cand["ckey"] not in picked_k:
                        picked_k.add(cand["ckey"])
                        st_rows.append(cand)
                        prog = True
                        break
            if not prog:
                break
        st_rows.sort(key=lambda x: (x.get("date", ""), int(x.get("signal") or 0)), reverse=True)
        methods.extend(st_rows[:24])
    methods.sort(key=lambda x: (x.get("date", ""), int(x.get("signal") or 0)), reverse=True)

    hot_topics, hot_meta = build_hot_topics(kept, history=hot_history)

    out_payload = {
        "runId": raw_data.get("runId", ""),
        "generatedAt": int(time.time() * 1000),
        "generatedAtBJT": datetime.now(BJT).strftime("%Y-%m-%d %H:%M"),
        "arenaPublishDate": raw_data.get("arenaPublishDate", ""),
        "dailyBrief": daily_brief,
        "hotTopics": hot_topics,
        "hotMeta": hot_meta,
        "stream": [
            {
                "uid": k["uid"],
                "title": k["title"],
                "zhTitle": k["zhTitle"],
                "why": k["why"],
                "link": k["link"],
                "discussion": k.get("discussion", ""),
                "date": k["date"],
                "source": k["source"],
                "kind": k["kind"],
                "isRl": bool(k.get("isRl")),
                "isOpen": bool(k.get("isOpen")),
                "ledgerRef": k.get("ledgerRef", ""),
                "signalText": k.get("signalText", ""),
                "alsoSeen": k.get("alsoSeen", [])[:3],
            }
            for k in kept
        ],
        "models": raw_data.get("models") or [],
        "datasets": raw_data.get("datasets") or [],
        "benchmarks": raw_data.get("benchmarks") or [],
        "methods": methods[:144],
    }
    OUT_FILE.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    kept_origin_counts = {}
    for k in kept:
        o = k.get("curationOrigin", "fallback")
        kept_origin_counts[o] = kept_origin_counts.get(o, 0) + 1

    log_payload = {
        "at": datetime.now(BJT).isoformat(),
        "promptVersion": PROMPT_VERSION,
        "cacheSchemaVersion": CACHE_SCHEMA_VERSION,
        "entryPoint": {
            "binary": runner.binary,
            "version": runner.version,
            "mode": "qodercli-print",
        },
        "configuredModels": {
            "pass1": f_model,
            "pass1Effort": f_effort,
            "pass2": s_model,
            "pass2Effort": s_effort,
        },
        "importAuthor": import_author if import_path else None,
        "stats": stats,
        "keptCount": len(kept),
        "keptOrigins": kept_origin_counts,
        "briefCount": len(daily_brief),
        "briefOrigin": brief_origin,
        "briefModel": brief_model,
        "qoderCalls": runner.calls,
        "qoderSucceeded": runner.succeeded,
        "qoderFailed": runner.failed,
        "qoderTripped": runner.tripped,
        "qoderAuthFailed": runner.auth_failed,
        "invocations": runner.invocations,
        "qoderErrors": runner.errors[:12],
    }
    LOG_FILE.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_payload, log_payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-qoder", action="store_true", help="Skip live Qoder CLI calls (use verified cache/fallback)")
    ap.add_argument("--import-curation", help="Import manual curation JSON (never cached or labeled as live Qoder)")
    ap.add_argument("--max-total-s", type=int, default=240, help="Hard monotonic deadline budget in seconds")
    ap.add_argument("--filter-model", default=None, help="Pass 1 filter/classification model (overrides .state/models.json)")
    ap.add_argument("--synth-model", default=None, help="Pass 2 Chinese editorial synthesis model (overrides .state/models.json)")
    ap.add_argument("--filter-effort", default=None, help="Pass 1 reasoning effort (default: none)")
    ap.add_argument("--synth-effort", default=None, help="Pass 2 reasoning effort (default: default)")
    args = ap.parse_args()

    raw_data = json.loads(RAW_FILE.read_text(encoding="utf-8"))
    out_payload, log_payload = curate(
        raw_data,
        skip_qoder=args.skip_qoder,
        import_path=args.import_curation,
        max_total_s=args.max_total_s,
        filter_model=args.filter_model,
        synth_model=args.synth_model,
        filter_effort=args.filter_effort,
        synth_effort=args.synth_effort,
    )
    print(
        f"[curate_qoder] Kept {len(out_payload['stream'])} stream items ({log_payload['keptOrigins']}), "
        f"{len(out_payload['dailyBrief'])} brief bullets (origin={log_payload['briefOrigin']}) | "
        f"qoderCalls={log_payload['qoderCalls']} ok={log_payload['qoderSucceeded']} err={log_payload['qoderFailed']} | "
        f"stats={log_payload['stats']}"
    )
    if log_payload["qoderErrors"]:
        print(f"[curate_qoder] Qoder notices: {log_payload['qoderErrors'][:3]}")


if __name__ == "__main__":
    main()
