#!/usr/bin/env python3
"""
Build self-contained site/index.html + site/version.json for static site / GitHub Pages deployment.
Pure Python standard library. Enforces size ceiling (<=280KB raw, <=75KB gzip),
zero external scripts/styles/feeds, safe HTTPS links, and strict structure audit.
"""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
import gzip
import hashlib
import json
import re
from fetch_sources import is_prerelease_framework

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".state"
CURATED_FILE = STATE_DIR / "curated.json"
SITE_DIR = ROOT / "site"

MAX_RAW_BYTES = 280 * 1024
MAX_GZIP_BYTES = 75 * 1024
MAX_BUILD_MODELS = 380
MAX_BUILD_DATASETS = 110
MAX_BUILD_BENCHMARKS = 85

from fetch_sources import (
    ALLOWED_GATED_LICENSES_LOWER,
    ALLOWED_OPEN_LICENSES_LOWER,
    ALLOWED_RESEARCH_LICENSES,
    RESEARCH_OPEN_WEIGHT_ORGS,
)

MODEL_ACCESS_TO_CODE = {"open": "o", "research": "r", "gated": "g"}
CODE_TO_MODEL_ACCESS = {"o": "open", "r": "research", "g": "gated"}

STAGE_TO_CODE = {"pretrain": "p", "data": "d", "midtrain": "m", "sft": "s", "rl": "r", "system": "y"}
BENCH_CAT_TO_CODE = {
    "general": "g",
    "math_reasoning": "m",
    "coding": "c",
    "agent": "a",
    "longctx_multi": "l",
    "safety_align": "s",
}
ACCESS_TO_CODE = {"open": "o", "gated": "g", "unverified": "u"}


class HtmlAudit(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            assert d["id"] not in self.ids, f"Duplicate id: {d['id']}"
            self.ids.add(d["id"])
        if tag == "a":
            self.links.append(d)
        assert tag != "iframe", "No embedded iframes allowed"
        if tag == "script":
            assert "src" not in d, "No external scripts allowed"
        if tag == "link" and d.get("rel") == "stylesheet":
            raise AssertionError("No external stylesheets allowed")


def _select_models_slice(curated):
    """Single deterministic selector shared by compact_data and validate_data so >MAX_BUILD_MODELS slicing & validation stay 100% aligned."""
    raw_models = list(curated.get("models", []))
    if len(raw_models) > MAX_BUILD_MODELS:
        raw_models = sorted(
            raw_models,
            key=lambda m: (
                m.get("arenaElo") is not None,
                str(m.get("releaseDate") or "")[:10],
                m.get("arenaElo") or 0,
            ),
            reverse=True,
        )[:MAX_BUILD_MODELS]
    return raw_models[:MAX_BUILD_MODELS]


def compact_data(curated):
    """Use compact columnar/row encoding for models, datasets, methods & benchmarks so all 4 ledgers fit cleanly in one fast HTML file."""
    raw_models = _select_models_slice(curated)

    model_rows = []
    for m in raw_models:
        hf_url = m["hfUrl"]
        rep_url = "" if m.get("reportUrl") == hf_url else (m.get("reportUrl") or "")
        ckpt_url = m.get("checkpointUrl") or ""
        access_state = m.get("access") or ("open" if m.get("licenseVerified") else "research")
        access_code = MODEL_ACCESS_TO_CODE.get(access_state, "o")
        model_rows.append([
            m.get("id", ""),
            m.get("slug", ""),
            m["name"],
            m["org"],
            "1" if m.get("tier") == "step" else "0",
            m.get("params", ""),
            m.get("paramB"),
            m.get("stages", [])[:3],
            m.get("releaseDate", ""),
            m.get("license", ""),
            m.get("stepBranches", 0),
            ckpt_url,
            rep_url,
            m.get("reportLabel", ""),
            m.get("arenaElo"),
            m.get("arenaRank"),
            m.get("arenaModel", ""),
            m.get("stepVerifiedCommits", 0),
            access_code,
        ])

    dataset_rows = []
    for d in curated.get("datasets", [])[:MAX_BUILD_DATASETS]:
        hf_url = d["hfUrl"]
        rep_url = "" if d.get("reportUrl") == hf_url else (d.get("reportUrl") or "")
        dataset_rows.append([
            d.get("id", ""),
            d.get("slug", ""),
            d["name"],
            d["org"],
            d.get("use", ""),
            d.get("scale", ""),
            d.get("note", ""),
            d.get("releaseDate", ""),
            d.get("license", ""),
            rep_url,
            d.get("reportLabel", "HF"),
        ])

    method_rows = []
    for x in curated.get("methods", [])[:144]:
        zh = x.get("zhTitle") or x["title"]
        raw_t = "" if zh == x["title"] else x["title"]
        st_code = STAGE_TO_CODE.get(x.get("stage", "pretrain"), "p")
        why_s = str(x.get("why") or "")
        if len(why_s) > 78:
            why_s = why_s[:76].rstrip() + "…"
        method_rows.append([
            zh,
            raw_t,
            why_s,
            x["link"],
            str(x.get("date") or "")[:10],
            st_code,
            x.get("source", ""),
            x.get("form", "论文"),
            int(x.get("signal") or 0),
        ])

    benchmark_rows = []
    for b in curated.get("benchmarks", [])[:MAX_BUILD_BENCHMARKS]:
        hf_url = b["hfUrl"]
        rep_url = "" if b.get("reportUrl") == hf_url else (b.get("reportUrl") or "")
        benchmark_rows.append([
            b.get("id", ""),
            b.get("slug", ""),
            b["name"],
            b["org"],
            BENCH_CAT_TO_CODE.get(b.get("cat", "general"), "g"),
            b.get("scale", ""),
            b.get("note", ""),
            b.get("releaseDate", ""),
            b.get("updatedDate", ""),
            b.get("license", ""),
            ACCESS_TO_CODE.get(b.get("access", "unverified"), "u"),
            rep_url,
            b.get("reportLabel", "HF Card"),
            int(b.get("likes") or 0),
        ])

    return {
        "generatedAt": curated["generatedAt"],
        "generatedAtBJT": curated["generatedAtBJT"],
        "arenaPublishDate": curated.get("arenaPublishDate", ""),
        "dailyBrief": curated.get("dailyBrief", [])[:10],
        "hotTopics": curated.get("hotTopics", [])[:20],
        "hotMeta": curated.get("hotMeta") or {},
        "stream": curated.get("stream", [])[:40],
        "modelRows": model_rows,
        "datasetRows": dataset_rows,
        "methodRows": method_rows,
        "benchmarkRows": benchmark_rows,
    }


def validate_data(payload, curated=None):
    # Pre-compression provenance gate: enforce verified HF repo, permissive license & weight flags on the exact published slice
    if isinstance(curated, dict):
        for m in _select_models_slice(curated):
            mid = str(m.get("id") or "")
            canonical_org = mid.split("/", 1)[0] if "/" in mid else ""
            m_access = m.get("access") or ("open" if m.get("licenseVerified") is True else "invalid")
            m_lic = str(m.get("license") or "").strip()
            if m_access == "open":
                lic_ok = (
                    m.get("licenseVerified") is True
                    and not m.get("researchOpenWeight")
                    and m_lic.lower() in ALLOWED_OPEN_LICENSES_LOWER
                )
            elif m_access == "research":
                lic_ok = (
                    m.get("licenseVerified") is False
                    and m.get("researchOpenWeight") is True
                    and canonical_org in RESEARCH_OPEN_WEIGHT_ORGS
                    and m_lic in ALLOWED_RESEARCH_LICENSES
                )
            elif m_access == "gated":
                lic_ok = (
                    m.get("licenseVerified") is False
                    and m.get("researchOpenWeight") is True
                    and canonical_org in RESEARCH_OPEN_WEIGHT_ORGS
                    and m_lic.lower() in ALLOWED_GATED_LICENSES_LOWER
                )
            else:
                lic_ok = False
            assert (
                m.get("hfVerified") is True
                and lic_ok
                and m.get("weightVerified") is True
                and m.get("provenanceVerified") is True
            ), (
                f"Pre-compression gate rejected unverified model: {mid} "
                f"(hfVerified={m.get('hfVerified')}, access={m_access!r}, license={m_lic!r}, "
                f"licenseVerified={m.get('licenseVerified')}, researchOpenWeight={m.get('researchOpenWeight')}, "
                f"weightVerified={m.get('weightVerified')}, provenanceVerified={m.get('provenanceVerified')})"
            )
            if m.get("tier") == "step":
                assert int(m.get("stepBranches") or 0) >= 5 and int(m.get("stepVerifiedCommits") or 0) >= 2, (
                    f"Pre-compression gate rejected unverified step model: {m.get('id')} "
                    f"(stepBranches={m.get('stepBranches')}, stepVerifiedCommits={m.get('stepVerifiedCommits')})"
                )
        for d in curated.get("datasets", [])[:MAX_BUILD_DATASETS]:
            paper_undeclared = (
                d.get("paperLinked") is True
                and d.get("licenseVerified") is False
                and d.get("license") == "未声明"
                and bool(d.get("paperArxivId"))
            )
            assert d.get("hfVerified") is True and (d.get("licenseVerified") is True or paper_undeclared), (
                f"Pre-compression gate rejected unverified dataset: {d.get('id')} "
                f"(hfVerified={d.get('hfVerified')}, licenseVerified={d.get('licenseVerified')}, paperLinked={d.get('paperLinked')})"
            )
        for b in curated.get("benchmarks", [])[:MAX_BUILD_BENCHMARKS]:
            assert b.get("hfVerified") is True, f"Pre-compression gate rejected unverified benchmark: {b.get('id')}"

    stream = payload["stream"]
    assert 1 <= len(stream) <= 40, f"Stream count out of bounds: {len(stream)}"
    for item in stream:
        u = urlparse(item["link"])
        assert u.scheme == "https" and u.netloc, f"Unsafe stream link: {item['link']}"
        if item.get("discussion"):
            du = urlparse(item["discussion"])
            assert du.scheme == "https" and du.netloc
        for a in item.get("alsoSeen", []):
            au = urlparse(a["link"])
            assert au.scheme == "https" and au.netloc

    for h in payload.get("hotTopics", []):
        hu = urlparse(h["link"])
        assert hu.scheme == "https" and hu.netloc, f"Unsafe hotTopic link: {h['link']}"
        if h.get("discussion"):
            du = urlparse(h["discussion"])
            assert du.scheme == "https" and du.netloc

    for row in payload["modelRows"]:
        # modelRows layout: [0:id, 1:slug, 2:name, 3:org, 4:tier, 5:params, 6:paramB, 7:stages, 8:releaseDate, 9:license, 10:stepBranches, 11:ckptUrl, 12:repUrl, ..., 17:stepVerifiedCommits, 18:accessCode]
        assert len(row) >= 18, f"Truncated model row: {row}"
        mid, tier_c, lic, step_b, ckpt_url, rep_url = row[0], row[4], row[9], row[10], row[11], row[12]
        step_v = row[17]
        access_c = row[18] if len(row) >= 19 else "o"
        assert mid and "/" in mid, f"Invalid model id: {mid}"
        canonical_org = mid.split("/", 1)[0]
        lic_str = str(lic or "").strip()
        assert access_c in CODE_TO_MODEL_ACCESS, f"Invalid model access code on {mid}: {access_c!r}"
        if access_c == "o":
            assert lic_str.lower() in ALLOWED_OPEN_LICENSES_LOWER, f"Unverified/invalid open model license: {mid} -> {lic!r}"
        elif access_c == "r":
            assert canonical_org in RESEARCH_OPEN_WEIGHT_ORGS and lic_str in ALLOWED_RESEARCH_LICENSES, (
                f"Unverified/invalid research model license: {mid} -> {lic!r}"
            )
        elif access_c == "g":
            assert canonical_org in RESEARCH_OPEN_WEIGHT_ORGS and lic_str.lower() in ALLOWED_GATED_LICENSES_LOWER, (
                f"Unverified/invalid gated model license: {mid} -> {lic!r}"
            )
        if tier_c == "1":
            assert int(step_b or 0) >= 5 and int(step_v or 0) >= 2, f"Unverified step row leaked: {mid} (branches={step_b}, verified={step_v})"
        for f in (ckpt_url, rep_url):
            if f:
                u = urlparse(f)
                assert u.scheme == "https" and u.netloc, f"Unsafe model url: {f}"

    def _norm_id(s):
        low = str(s or "").strip().lower()
        if "/" in low:
            o, n = low.split("/", 1)
            return re.sub(r"[^a-z0-9]+", "", o) + "/" + re.sub(r"[^a-z0-9]+", "", n)
        return re.sub(r"[^a-z0-9]+", "", low)

    ds_ids = set()
    for row in payload["datasetRows"]:
        # datasetRows layout: [0:id, 1:slug, 2:name, 3:org, 4:use, 5:scale, 6:note, 7:releaseDate, 8:license, 9:repUrl, 10:repLabel]
        did, lic, rep_url, rep_label = row[0], row[8], row[9], row[10]
        assert did and "/" in did, f"Invalid dataset id: {did}"
        assert lic not in ("", "Open", "未注明", "未核验", "需申请授权", None), f"Unverified/missing dataset license: {did} -> {lic}"
        if lic == "未声明":
            assert str(rep_label or "").startswith("arXiv:"), f"Non-paper dataset cannot use 未声明 license: {did} ({rep_label})"
        ds_ids.add(_norm_id(did))
        if rep_url:
            u = urlparse(rep_url)
            assert u.scheme == "https" and u.netloc, f"Unsafe dataset url: {rep_url}"

    valid_st_codes = set(STAGE_TO_CODE.values())
    for row in payload["methodRows"]:
        # methodRows layout: [0:zhTitle, 1:rawTitle, 2:why, 3:link, 4:date, 5:stageCode, 6:source, 7:form, 8:signal]
        zh_r, raw_r, link, dt, st_code, form_r = row[0], row[1], row[3], row[4], row[5], row[7]
        u = urlparse(link)
        assert u.scheme == "https" and u.netloc, f"Unsafe method link: {link}"
        assert u.netloc.lower() != "news.google.com", f"Transient Google News redirect leaked into methods: {link}"
        if form_r == "开源框架":
            assert not is_prerelease_framework(zh_r, link) and not is_prerelease_framework(raw_r, link), (
                f"Prerelease framework leaked: {zh_r} / {raw_r} ({link})"
            )
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", dt), f"Invalid method date: {dt}"
        assert st_code in valid_st_codes, f"Invalid method stage code: {st_code}"

    valid_bc_codes = set(BENCH_CAT_TO_CODE.values())
    bench_ids = set()
    for row in payload["benchmarkRows"]:
        bid, cat_code, lic, rep_url = row[0], row[4], row[9], row[11]
        assert bid and "/" in bid, f"Invalid benchmark id: {bid}"
        bnk = _norm_id(bid)
        assert bnk not in ds_ids, f"Cross-table duplicate id in datasets & benchmarks: {bid}"
        assert bnk not in bench_ids, f"Duplicate benchmark id: {bid}"
        bench_ids.add(bnk)
        assert cat_code in valid_bc_codes, f"Invalid benchmark cat code: {cat_code}"
        assert lic and lic != "Open", f"Invalid benchmark license on {bid}: {lic}"
        if rep_url:
            u = urlparse(rep_url)
            assert u.scheme == "https" and u.netloc, f"Unsafe benchmark url: {rep_url}"


def render_html(payload, content_sha):
    """Render the complete single-file HTML bundle from a validated compact payload and content SHA."""
    html = (ROOT / "template.html").read_text(encoding="utf-8")
    css_raw = (ROOT / "styles.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*[\s\S]*?\*/", "", css_raw)
    css = re.sub(r"\s+", " ", css)
    css = re.sub(r"\s*([{}:;,])\s*", r"\1", css).strip()
    js_lines = []
    for ln in (ROOT / "app.js").read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("//"):
            continue
        js_lines.append(s)
    js = "\n".join(js_lines).replace("</script>", "<\\/script>")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")

    html = html.replace("/* INLINE:BUILD_SHA */", content_sha)
    html = html.replace("/* INLINE:styles.css */", css)
    html = html.replace("<!-- INLINE:DATA_JSON -->", f'<script type="application/json" id="yugo-data">{encoded}</script>')
    html = html.replace("<!-- INLINE:app.js -->", f"<script>\n{js}\n</script>")
    assert "<!-- INLINE:" not in html and "/* INLINE:" not in html
    return html


def main():
    curated = json.loads(CURATED_FILE.read_text(encoding="utf-8"))
    payload = compact_data(curated)
    validate_data(payload, curated=curated)

    # Content hash excludes generatedAt timestamp so unchanged content skips redundant git commits
    stable_payload = {k: v for k, v in payload.items() if k not in ("generatedAt", "generatedAtBJT")}
    content_sha = hashlib.sha256(
        json.dumps(stable_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]

    html = render_html(payload, content_sha)

    assert "rss2json" not in html, "Browser must not call rss2json"
    assert "mymemory" not in html.lower(), "Browser must not call translation APIs"
    assert "yugo.clicks" not in html, "No click telemetry bloat in v3"
    assert "channel-grid" not in html, "No per-source channel grids in v3"
    assert "api_key" not in html.lower() and "authorization: bearer" not in html.lower()
    assert "YuGoAI Reading Desk" in html
    assert '<option value="hangzhou" selected>杭州</option>' in html

    audit = HtmlAudit()
    audit.feed(html)
    for link in audit.links:
        href = link.get("href", "")
        if href.startswith("#"):
            assert href[1:] in audit.ids, f"Broken internal anchor: {href}"
        else:
            assert urlparse(href).scheme == "https", f"Non-HTTPS link: {href}"
            assert link.get("target") == "_blank"
            assert {"noopener", "noreferrer"} <= set(link.get("rel", "").split())

    raw_bytes = html.encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
    assert len(raw_bytes) <= MAX_RAW_BYTES, f"HTML exceeds {MAX_RAW_BYTES // 1024}KB budget: {len(raw_bytes):,} bytes"
    assert len(gz_bytes) <= MAX_GZIP_BYTES, f"Gzipped HTML exceeds {MAX_GZIP_BYTES // 1024}KB budget: {len(gz_bytes):,} bytes"

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    out_html = SITE_DIR / "index.html"
    out_html.write_text(html, encoding="utf-8")

    build_sha = hashlib.sha256(raw_bytes).hexdigest()
    version = {
        "contentSha": content_sha,
        "buildSha": build_sha,
        "generatedAtBJT": payload["generatedAtBJT"],
        "streamCount": len(payload["stream"]),
        "modelsCount": len(payload["modelRows"]),
        "datasetsCount": len(payload["datasetRows"]),
        "methodsCount": len(payload["methodRows"]),
        "benchmarksCount": len(payload["benchmarkRows"]),
        "rawBytes": len(raw_bytes),
        "gzipBytes": len(gz_bytes),
    }
    (SITE_DIR / "version.json").write_text(json.dumps(version, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[build] OK: {out_html} ({len(raw_bytes):,} bytes raw / {len(gz_bytes):,} bytes gzip) | "
        f"stream={len(payload['stream'])}, models={len(payload['modelRows'])}, datasets={len(payload['datasetRows'])}, "
        f"methods={len(payload['methodRows'])}, benchmarks={len(payload['benchmarkRows'])}, contentSha={content_sha}"
    )


if __name__ == "__main__":
    main()
