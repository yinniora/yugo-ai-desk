/* YuGoAI Reading Desk v3.0 — Minimal Client Controller
   Zero browser-side feed/rss fetches. Only Open-Meteo current weather is fetched live. */
(function (root) {
  'use strict';

  const THEME_KEY = 'yugo.theme.v3';
  const CITY_KEY = 'yugo.weather.city.v2';
  const DAY = 86400000;
  const MODES = ['system', 'time', 'light', 'dark'];
  const MODE_LABELS = { system: '随系统', time: '随时间', light: '浅色', dark: '深色' };
  const KIND_LABELS = {
    model: '模型',
    dataset: '开源数据',
    rl: 'RL',
    pretrain: '预训练',
    opinion: '观点',
    community: '社区',
  };

  function resolveTheme(mode, opts = {}) {
    const m = MODES.includes(mode) ? mode : 'system';
    if (m === 'dark') return 'dark';
    if (m === 'light') return 'light';
    if (m === 'time') {
      const d = opts.now instanceof Date ? opts.now : new Date(opts.now || Date.now());
      const h = (d.getUTCHours() + 8) % 24;
      const mins = h * 60 + d.getUTCMinutes();
      return mins < 390 || mins >= 1110 ? 'dark' : 'light';
    }
    return opts.systemDark ? 'dark' : 'light';
  }

  function safeUrl(v) {
    if (typeof v !== 'string' || !v.trim()) return '';
    try {
      const u = new URL(v.trim());
      return u.protocol === 'https:' && !u.username && !u.password ? u.href : '';
    } catch (_) {
      return '';
    }
  }

  function matchesModelSize(m, bucket) {
    if (!bucket || bucket === 'all') return true;
    if (m.sizeBucket && m.sizeBucket !== 'unknown') return m.sizeBucket === bucket;
    if (m.paramB === null || m.paramB === undefined || m.paramB === '') return false;
    const p = Number(m.paramB);
    if (!Number.isFinite(p) || p <= 0) return false;
    if (bucket === 'small') return p <= 10;
    if (bucket === 'medium') return p > 10 && p <= 50;
    if (bucket === 'large') return p > 50 && p <= 200;
    if (bucket === 'xlarge') return p > 200;
    return false;
  }

  function sortModels(models, sortMode) {
    return [...(models || [])].sort((a, b) => {
      if (sortMode === 'date') {
        return String(b.releaseDate || '').localeCompare(String(a.releaseDate || '')) || (b.arenaElo || 0) - (a.arenaElo || 0);
      }
      if (sortMode === 'size_desc' || sortMode === 'size_asc') {
        const ap = Number.isFinite(Number(a.paramB)) && a.paramB !== null ? Number(a.paramB) : null;
        const bp = Number.isFinite(Number(b.paramB)) && b.paramB !== null ? Number(b.paramB) : null;
        if (ap === null && bp === null) return String(b.releaseDate || '').localeCompare(String(a.releaseDate || ''));
        if (ap === null) return 1;
        if (bp === null) return -1;
        if (ap !== bp) return sortMode === 'size_desc' ? bp - ap : ap - bp;
        return (b.arenaElo || 0) - (a.arenaElo || 0);
      }
      const ah = Number.isFinite(a.arenaElo) ? 1 : 0;
      const bh = Number.isFinite(b.arenaElo) ? 1 : 0;
      if (ah !== bh) return bh - ah;
      if (ah && bh && a.arenaElo !== b.arenaElo) return b.arenaElo - a.arenaElo;
      return String(b.releaseDate || '').localeCompare(String(a.releaseDate || ''));
    });
  }

  const FRESH_WINDOW_DAYS = 15;
  const RECENT_WINDOW_DAYS = { '6m': 180, '3m': 90, '1m': 30, '15d': 15 };
  const LEDGER_TABS = ['models', 'datasets', 'methods', 'benchmarks'];
  const METHOD_STAGE_META = {
    pretrain: { label: '预训练与架构', cls: 'tag-accent' },
    data: { label: '数据工程与合成', cls: 'tag-open' },
    midtrain: { label: '中训与长上下文', cls: 'tag-accent' },
    sft: { label: 'SFT 与蒸馏', cls: 'tag-soft' },
    rl: { label: 'RL 与后训练', cls: 'tag-rl' },
    system: { label: '训练系统与效率', cls: 'tag-open' },
  };
  const CODE_TO_STAGE = { p: 'pretrain', d: 'data', m: 'midtrain', s: 'sft', r: 'rl', y: 'system' };
  const BENCH_CAT_META = {
    general: { label: '通用与知识', cls: 'tag-accent' },
    math_reasoning: { label: '数学与推理', cls: 'tag-rl' },
    coding: { label: '代码与软件工程', cls: 'tag-open' },
    agent: { label: 'Agent 与工具', cls: 'tag-rl' },
    longctx_multi: { label: '长上下文与多语言', cls: 'tag-accent' },
    safety_align: { label: '安全与对齐', cls: 'tag-warn' },
  };
  const CODE_TO_BENCH_CAT = { g: 'general', m: 'math_reasoning', c: 'coding', a: 'agent', l: 'longctx_multi', s: 'safety_align' };
  const CODE_TO_ACCESS = { o: 'open', g: 'gated', u: 'unverified' };
  const CODE_TO_MODEL_ACCESS = Object.assign(Object.create(null), { o: 'open', r: 'research', g: 'gated' });

  function decodeModelAccess(row) {
    if (!Array.isArray(row)) return 'unknown';
    // Strict v3.6-r5 legacy compatibility: ONLY exact 18-column rows default to 'open';
    // truncated rows (<18), non-string codes (e.g. ["o"]), prototype keys ("constructor"), or unknown codes NEVER default to 'open'!
    if (row.length === 18) return 'open';
    if (row.length >= 19) {
      const code = row[18];
      return typeof code === 'string' && Object.prototype.hasOwnProperty.call(CODE_TO_MODEL_ACCESS, code)
        ? CODE_TO_MODEL_ACCESS[code]
        : 'unknown';
    }
    return 'unknown';
  }

  function matchesModelAccess(m, filterMode) {
    if (!filterMode || filterMode === 'all') return true;
    if (filterMode === 'open') return m && m.access === 'open';
    return true;
  }
  const BRIEF_MAX_VIEWPORT_RATIO = 0.60;
  const HOT_PAGE_SIZE = 5;
  const BACK_TOP_SHOW_Y = 360;

  // Deterministic CN/EN synonym expansion: OR within each query token's synonym group, AND across tokens.
  const SYNONYM_GROUPS = [
    ['南北阁', 'nanbeige'],
    ['智谱', 'glm', 'zai-org'],
    ['月之暗面', 'kimi', 'moonshotai'],
    ['千问', '通义', 'qwen'],
    ['小米', 'mimo'],
    ['深度求索', '深求', 'deepseek'],
    ['面壁', 'openbmb', 'minicpm'],
    ['美团', 'longcat'],
    ['长上下文', 'long-context', 'longbench', 'mrcr', 'rope', 'yarn'],
    ['蒸馏', 'distill', 'distillation'],
    ['强化学习', 'rl', 'rlvr', 'grpo', 'dapo', 'rlhf'],
    ['推理', 'reasoning', 'math', 'aime', 'think'],
    ['代码', 'code', 'coding', 'swe', 'bigcode', 'livecode', 'humaneval', 'mbpp'],
    ['预训练', 'pretrain', 'pre-training', 'fineweb', 'dolma'],
    ['中训', '退火', 'midtrain', 'mid-training', 'annealing'],
    ['微调', 'sft', 'instruct', 'fine-tuning'],
    ['评测', '基准', 'bench', 'benchmark', 'eval'],
    ['多语言', 'multilingual', 'global-mmlu', 'mmmlu', 'ceval', 'cmmlu'],
    ['安全', 'safety', 'harmbench', 'wildguard', 'jailbreak', 'truthful'],
  ];
  const SYNONYM_MAP = new Map();
  SYNONYM_GROUPS.forEach(group => {
    group.forEach(term => {
      const k = term.toLowerCase();
      const set = SYNONYM_MAP.get(k) || new Set([k]);
      group.forEach(g => set.add(g.toLowerCase()));
      SYNONYM_MAP.set(k, set);
    });
  });
  const BOUNDARY_ASCII_RE = /^[a-z0-9]{1,4}$/;
  const TERM_RX_CACHE = new Map();

  function matchSingleTerm(hayLower, termLower) {
    if (!termLower) return true;
    if (BOUNDARY_ASCII_RE.test(termLower)) {
      let rx = TERM_RX_CACHE.get(termLower);
      if (!rx) {
        const esc = termLower.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        rx = new RegExp('(?<![a-z0-9_])' + esc + '(?![a-z0-9_])');
        TERM_RX_CACHE.set(termLower, rx);
      }
      return rx.test(hayLower);
    }
    return hayLower.includes(termLower);
  }

  function matchesSearchQuery(hayLower, rawQuery) {
    const q = String(rawQuery || '').trim().toLowerCase();
    if (!q) return true;
    const hay = String(hayLower || '').toLowerCase();
    const tokens = q.split(/\s+/).filter(Boolean);
    return tokens.every(tok => {
      const group = SYNONYM_MAP.get(tok);
      if (!group) return matchSingleTerm(hay, tok);
      for (const alias of group) {
        if (matchSingleTerm(hay, alias)) return true;
      }
      return false;
    });
  }

  function toBjtDayIndex(input) {
    if (input instanceof Date) {
      const ms = input.getTime();
      return Number.isFinite(ms) ? Math.floor((ms + 8 * 3600000) / DAY) : null;
    }
    if (typeof input === 'number') {
      return Number.isFinite(input) ? Math.floor((input + 8 * 3600000) / DAY) : null;
    }
    if (typeof input !== 'string') return null;
    const s = input.trim();
    if (!s) return null;
    if (/^\d{4}-\d{2}-\d{2}$/.test(s)) {
      const [y, m, d] = s.split('-').map(Number);
      const dt = new Date(Date.UTC(y, m - 1, d));
      if (dt.getUTCFullYear() !== y || dt.getUTCMonth() !== m - 1 || dt.getUTCDate() !== d) return null;
      return Math.floor(dt.getTime() / DAY);
    }
    if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}/.test(s)) {
      const ms = Date.parse(s);
      return Number.isFinite(ms) ? Math.floor((ms + 8 * 3600000) / DAY) : null;
    }
    return null;
  }

  function matchesRecentWindow(dateStr, windowKey, nowMs) {
    if (!windowKey || windowKey === 'all') return true;
    const maxDays = RECENT_WINDOW_DAYS[windowKey];
    if (!maxDays) return true;
    const itemDay = toBjtDayIndex(dateStr);
    const todayDay = toBjtDayIndex(nowMs !== undefined ? nowMs : Date.now());
    if (itemDay === null || todayDay === null) return false;
    const ageDays = todayDay - itemDay;
    return ageDays >= 0 && ageDays < maxDays;
  }

  function calcFreshness(dateStr, nowMs) {
    const zero = {
      ageDays: null,
      ratio: 0,
      tier: 0,
      barAlpha: 0,
      bgAlphaLight: 0,
      bgAlphaDark: 0,
      barWidthLight: '0px',
      barWidthDark: '0px',
      badgeText: '',
      textOpacity: 0,
    };
    if (!dateStr || typeof dateStr !== 'string') return zero;
    const itemDay = toBjtDayIndex(dateStr);
    const todayDay = toBjtDayIndex(nowMs !== undefined ? nowMs : Date.now());
    if (itemDay === null || todayDay === null) return zero;
    const ageDays = todayDay - itemDay;
    if (ageDays < 0 || ageDays >= FRESH_WINDOW_DAYS) return zero;

    const ratio = Number(Math.pow(1 - ageDays / FRESH_WINDOW_DAYS, 1.5).toFixed(3));
    let tier = 4;
    let badgeText = '';
    let bgAlphaLight = 0;
    let bgAlphaDark = 0;
    let barWidthLight = '1.5px';
    let barWidthDark = '1.5px';
    let barAlpha = Number(Math.max(0.10, ratio * 0.90).toFixed(3));

    if (ageDays <= 2) {
      tier = 1;
      badgeText = ageDays === 0 ? '新 · 今日' : (ageDays === 1 ? '新 · 昨天' : '新 · 2天前');
      bgAlphaLight = 0.080;
      bgAlphaDark = 0.115;
      barWidthLight = '3px';
      barWidthDark = '2.5px';
      barAlpha = 0.96;
    } else if (ageDays <= 5) {
      tier = 2;
      badgeText = '新 · ' + ageDays + '天前';
      bgAlphaLight = Number((0.068 * ratio).toFixed(3));
      bgAlphaDark = Number((0.100 * ratio).toFixed(3));
      barWidthLight = '2.5px';
      barWidthDark = '2px';
      barAlpha = Number(Math.max(0.55, 0.94 * ratio).toFixed(3));
    } else if (ageDays <= 9) {
      tier = 3;
      badgeText = ageDays + '天前';
      bgAlphaLight = Number((0.036 * ratio).toFixed(3));
      bgAlphaDark = Number((0.055 * ratio).toFixed(3));
      barWidthLight = '2px';
      barWidthDark = '1.5px';
      barAlpha = Number(Math.max(0.28, 0.86 * ratio).toFixed(3));
    } else {
      tier = 4;
      badgeText = '';
      bgAlphaLight = 0;
      bgAlphaDark = 0;
      barWidthLight = '1.5px';
      barWidthDark = '1.5px';
      barAlpha = Number(Math.max(0.10, 0.78 * ratio).toFixed(3));
    }
    return {
      ageDays,
      ratio,
      tier,
      barAlpha,
      bgAlphaLight,
      bgAlphaDark,
      barWidthLight,
      barWidthDark,
      badgeText,
      textOpacity: Number(Math.max(0.45, Math.min(0.85, ratio + 0.25)).toFixed(2)),
    };
  }

  function briefCollapseByHeight(itemBottoms, totalHeight, viewportHeight) {
    const n = Array.isArray(itemBottoms) ? itemBottoms.length : 0;
    const vh = Number(viewportHeight) || 0;
    const limitPx = vh > 0 ? Math.round(vh * BRIEF_MAX_VIEWPORT_RATIO) : Infinity;
    if (!n || !Number.isFinite(limitPx) || totalHeight <= limitPx) {
      return { showCount: n, hiddenCount: 0, collapsible: false };
    }
    // Keep as many complete <li> items as fit cleanly within 60% viewport height (reserving 38px for bottom toggle)
    const usablePx = Math.max(120, limitPx - 38);
    let fit = 0;
    for (let i = 0; i < n; i++) {
      if (itemBottoms[i] <= usablePx) fit = i + 1;
      else break;
    }
    const showCount = Math.max(2, Math.min(n - 1, fit || 2));
    return { showCount, hiddenCount: n - showCount, collapsible: showCount < n };
  }

  function chunkHotPages(items, pageSize = HOT_PAGE_SIZE) {
    const arr = Array.isArray(items) ? items : [];
    const size = Math.max(1, Number(pageSize) || HOT_PAGE_SIZE);
    const pages = [];
    for (let i = 0; i < arr.length; i += size) {
      pages.push(arr.slice(i, i + size));
    }
    return pages;
  }

  function resolveHashRoute(rawHash, currentView, currentLedgerTab) {
    const h = String(rawHash || '').replace(/^#/, '');
    if (h === 'top') {
      return { view: currentView || 'frontier', ledgerTab: currentLedgerTab || 'models', unchanged: true };
    }
    if (h === 'ledger' || h.startsWith('ledger-')) {
      const sub = h.startsWith('ledger-') ? h.slice(7) : 'models';
      return { view: 'ledger', ledgerTab: LEDGER_TABS.includes(sub) ? sub : 'models', unchanged: false };
    }
    return { view: 'frontier', ledgerTab: currentLedgerTab || 'models', unchanged: false };
  }

  root.YuGoDesk = {
    LEDGER_TABS,
    FRESH_WINDOW_DAYS,
    RECENT_WINDOW_DAYS,
    resolveTheme,
    safeUrl,
    decodeModelAccess,
    matchesModelAccess,
    matchesModelSize,
    sortModels,
    toBjtDayIndex,
    matchesRecentWindow,
    matchesSearchQuery,
    calcFreshness,
    briefCollapseByHeight,
    chunkHotPages,
    resolveHashRoute,
  };
  if (typeof document === 'undefined') return;

  const $ = id => document.getElementById(id);
  const el = (tag, cls, txt) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (txt !== undefined && txt !== null) n.textContent = String(txt);
    return n;
  };
  const extLink = (href, cls, txt) => {
    const a = el('a', cls, txt);
    a.href = safeUrl(href) || 'https://huggingface.co/';
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
    return a;
  };

  const data = JSON.parse($('yugo-data')?.textContent || '{}');
  // Unpack compact row arrays emitted by build.py into standard model/dataset records
  if (Array.isArray(data.modelRows)) {
    data.models = data.modelRows.map(r => {
      const id = r[0] || '';
      const hfUrl = 'https://huggingface.co/' + id;
      const paramB = r[6];
      const sizeBucket = (paramB === null || paramB === undefined) ? 'unknown'
        : (paramB <= 10 ? 'small' : (paramB <= 50 ? 'medium' : (paramB <= 200 ? 'large' : 'xlarge')));
      return {
        id,
        slug: r[1] || '',
        name: r[2] || '',
        org: r[3] || '',
        tier: r[4] === '1' ? 'step' : 'stage',
        params: r[5] || '',
        paramB,
        sizeBucket,
        stages: r[7] || [],
        releaseDate: r[8] || '',
        license: r[9] || '',
        access: decodeModelAccess(r),
        stepBranches: r[10] || 0,
        stepVerifiedCommits: r[17] || 0,
        hfUrl,
        checkpointUrl: r[11] || '',
        reportUrl: r[12] || hfUrl,
        reportLabel: r[13] || 'HF Card',
        arenaElo: r[14],
        arenaRank: r[15],
        arenaModel: r[16] || '',
        _hay: [r[2], r[3], id, r[5], r[9], ...(r[7] || [])].join(' ').toLowerCase(),
      };
    });
  }
  if (Array.isArray(data.datasetRows)) {
    data.datasets = data.datasetRows.map(r => {
      const id = r[0] || '';
      const hfUrl = 'https://huggingface.co/datasets/' + id;
      return {
        id,
        slug: r[1] || '',
        name: r[2] || '',
        org: r[3] || '',
        use: r[4] || '',
        scale: r[5] || '',
        note: r[6] || '',
        releaseDate: r[7] || '',
        license: r[8] || '',
        hfUrl,
        reportUrl: r[9] || hfUrl,
        reportLabel: r[10] || 'HF',
        _hay: [r[2], r[3], id, r[4], r[5], r[6], r[8]].join(' ').toLowerCase(),
      };
    });
  }
  if (Array.isArray(data.methodRows)) {
    data.methods = data.methodRows.map(r => {
      const zhTitle = r[0] || '';
      const rawTitle = r[1] || zhTitle;
      const stage = CODE_TO_STAGE[r[5]] || 'pretrain';
      const stLbl = (METHOD_STAGE_META[stage] || {}).label || '';
      return {
        zhTitle,
        title: rawTitle,
        why: r[2] || '',
        link: r[3] || '',
        date: r[4] || '',
        stage,
        source: r[6] || '',
        form: r[7] || '论文',
        signal: Number(r[8] || 0),
        _hay: [zhTitle, rawTitle, r[2], r[3], r[6], r[7], stLbl].join(' ').toLowerCase(),
      };
    });
  }
  if (Array.isArray(data.benchmarkRows)) {
    data.benchmarks = data.benchmarkRows.map(r => {
      const id = r[0] || '';
      const hfUrl = 'https://huggingface.co/datasets/' + id;
      const cat = CODE_TO_BENCH_CAT[r[4]] || 'general';
      const catLbl = (BENCH_CAT_META[cat] || {}).label || '';
      return {
        id,
        slug: r[1] || '',
        name: r[2] || '',
        org: r[3] || '',
        cat,
        scale: r[5] || '',
        note: r[6] || '',
        releaseDate: r[7] || '',
        updatedDate: r[8] || '',
        license: r[9] || '',
        access: CODE_TO_ACCESS[r[10]] || 'unverified',
        hfUrl,
        reportUrl: r[11] || hfUrl,
        reportLabel: r[12] || 'HF Card',
        likes: Number(r[13] || 0),
        _hay: [r[2], r[3], id, r[5], r[6], r[9], r[11], catLbl].join(' ').toLowerCase(),
      };
    });
  }
  const systemDarkMQ = window.matchMedia('(prefers-color-scheme: dark)');

  const state = {
    themeMode: (() => {
      try {
        const s = localStorage.getItem(THEME_KEY) || 'system';
        return MODES.includes(s) ? s : 'system';
      } catch (_) { return 'system'; }
    })(),
    view: 'frontier',
    ledgerTab: 'models',
    kind: 'all',
    openOnly: false,
    query: '',
    ledgerQuery: '',
    modelTier: 'all',
    modelSize: 'all',
    modelAccess: 'all',
    modelSort: 'benchmark',
    modelSortAutoDate: false,
    prevModelSort: 'benchmark',
    recentWindow: { models: 'all', datasets: 'all', methods: 'all' },
    briefExpanded: false,
    dsUse: 'all',
    methodStage: 'all',
    benchCat: 'all',
    benchSort: 'likes',
  };

  // ==================== THEME ====================
  function applyTheme(mode) {
    state.themeMode = MODES.includes(mode) ? mode : 'system';
    const resolved = resolveTheme(state.themeMode, { systemDark: systemDarkMQ.matches, now: new Date() });
    document.documentElement.dataset.theme = resolved;
    const meta = $('meta-theme-color');
    if (meta) meta.content = resolved === 'dark' ? '#111317' : '#fafaf8';
    const btn = $('theme-cycle');
    if (btn) btn.textContent = MODE_LABELS[state.themeMode];
    try { localStorage.setItem(THEME_KEY, state.themeMode); } catch (_) {}
  }

  $('theme-cycle').addEventListener('click', () => {
    const next = MODES[(MODES.indexOf(state.themeMode) + 1) % MODES.length];
    applyTheme(next);
    renderLedger();
  });
  systemDarkMQ.addEventListener('change', () => {
    if (state.themeMode === 'system') {
      applyTheme('system');
      renderLedger();
    }
  });
  setInterval(() => {
    if (state.themeMode === 'time') {
      const prev = document.documentElement.dataset.theme;
      applyTheme('time');
      if (document.documentElement.dataset.theme !== prev) renderLedger();
    }
  }, 60000);
  applyTheme(state.themeMode);

  // ==================== DATE, STALENESS & HANGZHOU WEATHER ====================
  const bjtHeaderFmt = new Intl.DateTimeFormat('zh-CN', { timeZone: 'Asia/Shanghai', month: 'numeric', day: 'numeric', weekday: 'short' });
  const bjtDayFmt = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit' });

  function updateMastDate() {
    $('today-label').textContent = bjtHeaderFmt.format(new Date());
    const genMs = Number(data.generatedAt || 0);
    const updEl = $('updated-at');
    if (genMs && updEl) {
      const ageHours = (Date.now() - genMs) / 3600000;
      const label = '更新于 ' + String(data.generatedAtBJT || '').slice(5);
      updEl.textContent = ageHours > 12 ? label + '（超过12h）' : label;
      updEl.classList.toggle('stale-warn', ageHours > 12);
    }
  }
  updateMastDate();

  const CITIES = {
    hangzhou: { lat: 30.2741, lon: 120.1551 },
    beijing: { lat: 39.9042, lon: 116.4074 },
    shanghai: { lat: 31.2304, lon: 121.4737 },
    shenzhen: { lat: 22.5431, lon: 114.0579 },
    guangzhou: { lat: 23.1291, lon: 113.2644 },
    chengdu: { lat: 30.5728, lon: 104.0668 },
  };
  const W_CODES = {
    0: '晴', 1: '晴间多云', 2: '多云', 3: '阴', 45: '雾', 48: '雾凇',
    51: '小雨', 53: '毛毛雨', 55: '雨', 61: '小雨', 63: '中雨', 65: '大雨',
    71: '小雪', 73: '中雪', 75: '大雪', 80: '阵雨', 81: '阵雨', 82: '强阵雨', 95: '雷雨',
  };

  const citySel = $('weather-city');
  try {
    const savedCity = localStorage.getItem(CITY_KEY);
    if (savedCity && CITIES[savedCity]) citySel.value = savedCity;
  } catch (_) {}

  let weatherCtrl = null;
  let weatherReqId = 0;

  async function loadWeather() {
    if (weatherCtrl) weatherCtrl.abort();
    const reqId = ++weatherReqId;
    const city = CITIES[citySel.value] || CITIES.hangzhou;
    const valEl = $('weather-val');
    const ctrl = new AbortController();
    weatherCtrl = ctrl;
    const timer = setTimeout(() => ctrl.abort(), 9000);
    try {
      const q = new URLSearchParams({
        latitude: String(city.lat),
        longitude: String(city.lon),
        current: 'temperature_2m,weather_code',
        timezone: 'Asia/Shanghai',
      });
      const resp = await fetch('https://api.open-meteo.com/v1/forecast?' + q.toString(), {
        signal: ctrl.signal,
        credentials: 'omit',
      });
      if (!resp.ok) throw new Error('HTTP');
      const d = await resp.json();
      if (reqId !== weatherReqId) return;
      const cur = d.current;
      if (!cur || !Number.isFinite(cur.temperature_2m)) throw new Error('Bad');
      const desc = W_CODES[cur.weather_code] || '';
      valEl.textContent = ' ' + Math.round(cur.temperature_2m) + '°' + (desc ? ' ' + desc : '');
    } catch (_) {
      if (reqId === weatherReqId) valEl.textContent = '';
    } finally {
      clearTimeout(timer);
      if (reqId === weatherReqId) weatherCtrl = null;
    }
  }
  citySel.addEventListener('change', () => {
    try { localStorage.setItem(CITY_KEY, citySel.value); } catch (_) {}
    loadWeather();
  });
  loadWeather();

  // ==================== VIEW SWITCHING, SUB-TABS & JUMP TO LEDGER ====================
  function setLedgerTab(tab, updateHash = true) {
    const t = LEDGER_TABS.includes(tab) ? tab : 'models';
    state.ledgerTab = t;
    LEDGER_TABS.forEach(k => {
      const panel = $('ledger-' + k);
      if (panel) panel.hidden = k !== t;
    });
    document.querySelectorAll('[data-ledger-tab]').forEach(b => {
      const active = b.dataset.ledgerTab === t;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    if (updateHash && state.view === 'ledger' && history.replaceState) {
      history.replaceState(null, '', '#ledger-' + t);
    }
    renderLedger();
  }

  function setView(view, updateHash = true) {
    const v = view === 'ledger' ? 'ledger' : 'frontier';
    state.view = v;
    $('view-frontier').hidden = v !== 'frontier';
    $('view-ledger').hidden = v !== 'ledger';
    $('shell').classList.toggle('is-wide', v === 'ledger');
    document.querySelectorAll('.nav-link').forEach(b => {
      const active = b.dataset.view === v;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    if (v === 'ledger') setLedgerTab(state.ledgerTab, false);
    if (updateHash && history.replaceState) {
      history.replaceState(null, '', v === 'ledger' ? '#ledger-' + state.ledgerTab : '#frontier');
    }
  }

  function jumpToLedgerRow(slug) {
    const s = String(slug || '');
    const targetTab = s.startsWith('d-') ? 'datasets' : (s.startsWith('b-') ? 'benchmarks' : 'models');
    state.ledgerTab = targetTab;
    state.modelTier = 'all';
    state.modelSize = 'all';
    state.modelAccess = 'all';
    state.recentWindow.models = 'all';
    state.recentWindow.datasets = 'all';
    state.recentWindow.methods = 'all';
    state.modelSortAutoDate = false;
    state.dsUse = 'all';
    state.methodStage = 'all';
    state.benchCat = 'all';
    state.benchSort = 'likes';
    state.ledgerQuery = '';
    const lf = $('ledger-filter');
    if (lf) lf.value = '';
    syncLedgerControls();
    setView('ledger');
    const target = document.querySelector('[data-slug="' + slug + '"]');
    if (target) {
      document.querySelectorAll('.is-highlighted').forEach(r => r.classList.remove('is-highlighted'));
      target.classList.add('is-highlighted');
      target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }

  document.querySelectorAll('.nav-link').forEach(b => {
    b.addEventListener('click', () => setView(b.dataset.view));
  });
  document.querySelectorAll('[data-ledger-tab]').forEach(b => {
    b.addEventListener('click', () => setLedgerTab(b.dataset.ledgerTab));
  });

  // ==================== RENDER: TODAY'S BRIEF, HOT TOPICS & FRONTIER STREAM ====================
  function applyBriefHeightCollapse() {
    const box = $('brief-box');
    const ul = $('brief-list');
    const wrap = $('brief-toggle-wrap');
    const tog = $('brief-toggle');
    const togTxt = $('brief-toggle-text');
    if (!box || !ul || box.hidden) return;
    const lis = Array.from(ul.children);
    if (!lis.length) {
      if (wrap) wrap.hidden = true;
      return;
    }
    // Temporarily reveal all items to measure true natural height vs 60% of viewport
    lis.forEach(li => { li.hidden = false; });
    if (wrap) wrap.hidden = true;
    const boxRect = box.getBoundingClientRect();
    const totalHeight = box.scrollHeight;
    const bottoms = lis.map(li => Math.round(li.getBoundingClientRect().bottom - boxRect.top));
    const plan = briefCollapseByHeight(bottoms, totalHeight, window.innerHeight || document.documentElement.clientHeight || 800);

    if (!plan.collapsible) {
      state.briefExpanded = false;
      if (wrap) wrap.hidden = true;
      return;
    }
    if (!state.briefExpanded) {
      lis.forEach((li, idx) => { li.hidden = idx >= plan.showCount; });
    }
    if (wrap) wrap.hidden = false;
    if (tog) tog.setAttribute('aria-expanded', String(state.briefExpanded));
    if (togTxt) {
      togTxt.textContent = state.briefExpanded ? '收起' : '展开其余 ' + plan.hiddenCount + ' 条';
    }
  }

  function renderBrief() {
    const box = $('brief-box');
    const ul = $('brief-list');
    const cntEl = $('brief-count');
    const wrap = $('brief-toggle-wrap');
    ul.replaceChildren();
    const bullets = data.dailyBrief || [];
    if (!bullets.length || state.query.trim()) {
      box.hidden = true;
      if (wrap) wrap.hidden = true;
      return;
    }
    box.hidden = false;
    if (cntEl) cntEl.textContent = bullets.length > 4 ? '共 ' + bullets.length + ' 条' : '';

    bullets.forEach(b => {
      const li = el('li');
      const refs = Array.isArray(b.refs) ? b.refs : [];
      if (refs.length && safeUrl(refs[0].link)) {
        const primary = extLink(refs[0].link, 'brief-link', b.text);
        primary.title = '前往原文：' + (refs[0].source || '');
        li.append(primary);
      } else {
        li.append(document.createTextNode(b.text));
      }
      refs.forEach(r => {
        li.append(extLink(r.link, 'brief-ref', '[' + r.source + ']'));
      });
      ul.append(li);
    });
    applyBriefHeightCollapse();
  }

  function formatHotDate(dateStr, nowMs) {
    if (!dateStr || typeof dateStr !== 'string') return '';
    const d10 = dateStr.slice(0, 10);
    const todayStr = bjtDayFmt.format(new Date(nowMs || Date.now()));
    if (d10 === todayStr) return '今天';
    return d10.slice(5);
  }

  let hotPageCount = 1;
  let hotCurrentPage = 0;

  function syncHotPagerUI() {
    const pager = $('hot-list');
    const prev = $('hot-prev');
    const next = $('hot-next');
    const ind = $('hot-page-ind');
    const dots = $('hot-dots');
    if (!pager) return;
    const w = pager.clientWidth || 1;
    const idx = Math.max(0, Math.min(hotPageCount - 1, Math.round(pager.scrollLeft / w)));
    hotCurrentPage = idx;
    if (ind) ind.textContent = (idx + 1) + '/' + hotPageCount;
    if (prev) prev.disabled = idx <= 0;
    if (next) next.disabled = idx >= hotPageCount - 1;
    if (dots) {
      dots.querySelectorAll('.hot-dot').forEach((d, i) => {
        d.classList.toggle('active', i === idx);
        d.setAttribute('aria-selected', String(i === idx));
      });
    }
  }

  function goToHotPage(idx) {
    const pager = $('hot-list');
    if (!pager) return;
    const clamped = Math.max(0, Math.min(hotPageCount - 1, idx));
    pager.scrollTo({
      left: clamped * pager.clientWidth,
      behavior: reducedMotionMQ && reducedMotionMQ.matches ? 'auto' : 'smooth',
    });
  }

  function renderHotTopics() {
    const box = $('hot-box');
    const pager = $('hot-list');
    const sub = $('hot-sub');
    const dots = $('hot-dots');
    const nav = $('hot-nav');
    if (!box || !pager) return;
    pager.replaceChildren();
    if (dots) dots.replaceChildren();
    const topics = data.hotTopics || [];
    if (!topics.length || state.query.trim()) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    const now = Date.now();
    const meta = data.hotMeta || {};
    const pages = chunkHotPages(topics, HOT_PAGE_SIZE);
    hotPageCount = Math.max(1, pages.length);
    hotCurrentPage = 0;
    if (nav) nav.hidden = hotPageCount <= 1;

    if (sub) {
      const days = Number(meta.days || 0);
      const span = days >= 14 ? '近半个月' : (days > 0 ? '近 ' + days + ' 天' : '近期');
      const range = meta.minDate && meta.maxDate && meta.minDate !== meta.maxDate
        ? '（' + meta.minDate.slice(5) + ' → ' + meta.maxDate.slice(5) + '）'
        : '';
      sub.textContent = span + range + ' · 按热度 · ' + topics.length + ' 条';
    }

    pages.forEach((group, pIdx) => {
      const pageEl = el('div', 'hot-page');
      const ol = el('ol', 'hot-list');
      group.forEach((t, i) => {
        const rank = pIdx * HOT_PAGE_SIZE + i + 1;
        const li = el('li', 'hot-item');
        const main = el('div', 'hot-main');
        main.append(el('span', 'hot-rank', String(rank).padStart(2, '0')));
        main.append(el('span', 'hot-sphere' + (t.sphere === '学术' ? ' is-acad' : ''), t.sphere || '社区'));
        const link = extLink(t.link, 'hot-title', t.title);
        if (t.rawTitle && t.rawTitle !== t.title) link.title = t.rawTitle;
        main.append(link);

        const m = el('div', 'hot-meta');
        if (t.date) {
          const dtEl = el('span', 'hot-date', formatHotDate(t.date, now));
          dtEl.title = t.date;
          m.append(dtEl);
        }
        if (t.heat) {
          if (t.date) m.append(el('span', '', '·'));
          m.append(el('span', 'hot-heat', t.heat));
        }
        if (t.discussion && safeUrl(t.discussion) && t.discussion !== t.link) {
          m.append(el('span', '', '·'));
          m.append(extLink(t.discussion, '', '讨论'));
        }
        li.append(main, m);
        ol.append(li);
      });
      pageEl.append(ol);
      pager.append(pageEl);

      if (dots && hotPageCount > 1) {
        const dot = el('button', 'hot-dot' + (pIdx === 0 ? ' active' : ''));
        dot.type = 'button';
        dot.setAttribute('role', 'tab');
        dot.setAttribute('aria-selected', String(pIdx === 0));
        dot.setAttribute('aria-label', '第 ' + (pIdx + 1) + ' 组热议');
        dot.addEventListener('click', () => goToHotPage(pIdx));
        dots.append(dot);
      }
    });
    if (dots) dots.hidden = hotPageCount <= 1;
    pager.scrollLeft = 0;
    requestAnimationFrame(syncHotPagerUI);
  }

  function relTime(iso) {
    const ms = Date.parse(iso || '');
    if (!Number.isFinite(ms)) return '';
    const diff = Date.now() - ms;
    if (diff < 0) return String(iso).slice(5, 10);
    const hrs = Math.floor(diff / 3600000);
    if (hrs < 1) return '刚刚';
    if (hrs < 24) return hrs + ' 小时前';
    const days = Math.floor(diff / DAY);
    if (days <= 6) return days + ' 天前';
    return String(iso).slice(5, 10);
  }

  function dayBucket(iso) {
    const ms = Date.parse(iso || '');
    if (!Number.isFinite(ms)) return 'earlier';
    if (ms > Date.now() + 3600000) return 'earlier';
    const todayStr = bjtDayFmt.format(new Date());
    const yestStr = bjtDayFmt.format(new Date(Date.now() - DAY));
    const twoDaysStr = bjtDayFmt.format(new Date(Date.now() - 2 * DAY));
    const itemStr = bjtDayFmt.format(new Date(ms));
    if (itemStr === todayStr) return 'today';
    if (itemStr === yestStr) return 'yesterday';
    if (itemStr === twoDaysStr) return 'day2';
    return 'earlier';
  }

  function buildStreamItemNode(it) {
    const art = el('article', 'stream-item' + (it.isRl ? ' is-rl' : ''));

    // Line 1: subtle inline tag + Chinese editorial headline
    const h3 = el('h3', 'item-headline');
    if (it.isRl) {
      h3.append(el('span', 'tag-inline tag-rl', 'RL'));
    } else if (it.kind === 'dataset') {
      h3.append(el('span', 'tag-inline tag-open', '开源数据'));
    } else if (it.kind === 'opinion') {
      h3.append(el('span', 'tag-inline tag-soft', '观点'));
    } else if (it.kind === 'community') {
      h3.append(el('span', 'tag-inline tag-soft', '社区'));
    }
    if (it.isOpen && it.kind !== 'dataset') {
      h3.append(el('span', 'tag-inline tag-open', '开源'));
    }
    const headlineLink = extLink(it.link, '', it.zhTitle || it.title);
    if (it.zhTitle && it.zhTitle !== it.title) headlineLink.title = it.title;
    h3.append(headlineLink);

    // Line 2: 1-line why it matters
    const why = el('p', 'item-why', it.why || '');

    // Line 3: compact metadata + alsoSeen + ledger jump
    const meta = el('div', 'item-meta');
    meta.append(el('span', '', it.source));
    const rt = relTime(it.date);
    if (rt) meta.append(el('span', '', '· ' + rt));
    if (it.signalText) meta.append(el('span', '', '· ' + it.signalText));
    if (it.discussion) {
      meta.append(el('span', '', '·'));
      meta.append(extLink(it.discussion, '', '讨论'));
    }
    if (Array.isArray(it.alsoSeen) && it.alsoSeen.length) {
      const also = el('span', 'also-seen', '· 另见 ');
      it.alsoSeen.forEach((a, idx) => {
        if (idx > 0) also.append(document.createTextNode('、'));
        also.append(extLink(a.link, '', a.source));
      });
      meta.append(also);
    }
    if (it.ledgerRef) {
      meta.append(el('span', '', '·'));
      const jump = el('button', 'ledger-jump', '已入表 →');
      jump.type = 'button';
      jump.addEventListener('click', () => jumpToLedgerRow(it.ledgerRef));
      meta.append(jump);
    }

    art.append(h3);
    if (it.why) art.append(why);
    art.append(meta);
    return art;
  }

  function renderStream() {
    renderBrief();
    renderHotTopics();
    const rootEl = $('stream-root');
    rootEl.replaceChildren();
    const q = state.query.trim().toLowerCase();

    const filtered = (data.stream || []).filter(it => {
      if (state.kind !== 'all') {
        if (state.kind === 'rl') {
          if (it.kind !== 'rl' && !it.isRl) return false;
        } else if (it.kind !== state.kind) {
          return false;
        }
      }
      if (state.openOnly && !it.isOpen) return false;
      if (q) {
        const hay = [it.zhTitle, it.title, it.why, it.source, it.link, KIND_LABELS[it.kind] || ''].join(' ').toLowerCase();
        if (!matchesSearchQuery(hay, q)) return false;
      }
      return true;
    });

    if (!filtered.length) {
      rootEl.append(el('p', 'empty-msg', '当前筛选下暂无条目，可切换分类或清空搜索词。'));
      return;
    }

    const groups = { today: [], yesterday: [], day2: [], earlier: [] };
    filtered.forEach(it => groups[dayBucket(it.date)].push(it));

    const frag = document.createDocumentFragment();
    if (groups.today.length) {
      frag.append(el('h2', 'day-heading', '今天'));
      groups.today.forEach(it => frag.append(buildStreamItemNode(it)));
    }
    if (groups.yesterday.length) {
      frag.append(el('h2', 'day-heading', '昨天'));
      groups.yesterday.forEach(it => frag.append(buildStreamItemNode(it)));
    }
    if (groups.day2.length) {
      frag.append(el('h2', 'day-heading', '前天 · 72 小时内'));
      groups.day2.forEach(it => frag.append(buildStreamItemNode(it)));
    }
    if (groups.earlier.length) {
      const recentCount = groups.today.length + groups.yesterday.length + groups.day2.length;
      const openByDefault = recentCount < 6 || !!q;
      const details = el('details', 'earlier-details');
      details.open = openByDefault;
      details.append(el('summary', '', '▸ 更早（近 21 天 · ' + groups.earlier.length + ' 条）'));
      groups.earlier.forEach(it => details.append(buildStreamItemNode(it)));
      frag.append(details);
    }
    rootEl.append(frag);
  }

  // ==================== RENDER: OPEN-SOURCE LEDGER (4 SUB-NAVIGATED TABLES) ====================
  function syncLedgerControls() {
    document.querySelectorAll('[data-model-tier]').forEach(b => b.classList.toggle('active', b.dataset.modelTier === state.modelTier));
    document.querySelectorAll('[data-model-size]').forEach(b => b.classList.toggle('active', b.dataset.modelSize === state.modelSize));
    document.querySelectorAll('[data-model-access]').forEach(b => b.classList.toggle('active', b.dataset.modelAccess === state.modelAccess));
    document.querySelectorAll('[data-model-sort]').forEach(b => b.classList.toggle('active', b.dataset.modelSort === state.modelSort));
    document.querySelectorAll('[data-ds-use]').forEach(b => b.classList.toggle('active', b.dataset.dsUse === state.dsUse));
    document.querySelectorAll('[data-method-stage]').forEach(b => b.classList.toggle('active', b.dataset.methodStage === state.methodStage));
    document.querySelectorAll('[data-bench-cat]').forEach(b => b.classList.toggle('active', b.dataset.benchCat === state.benchCat));
    document.querySelectorAll('[data-bench-sort]').forEach(b => b.classList.toggle('active', b.dataset.benchSort === state.benchSort));

    ['models', 'datasets', 'methods'].forEach(t => {
      const win = state.recentWindow[t] || 'all';
      const inRecent = win !== 'all';
      document.querySelectorAll('[data-recent-target="' + t + '"][data-recent-root]').forEach(b => {
        const isAct = b.dataset.recentRoot === 'all' ? !inRecent : inRecent;
        b.classList.toggle('active', isAct);
      });
      const subBar = $('recent-sub-' + t);
      if (subBar) subBar.hidden = !inRecent;
      document.querySelectorAll('[data-recent-target="' + t + '"][data-recent-win]').forEach(b => {
        b.classList.toggle('active', b.dataset.recentWin === win);
      });
    });
  }

  function applyFreshStyle(tr, dateStr, now, isDark, subtleOnly) {
    const f = calcFreshness(dateStr, now);
    if (!f.ratio) return f;
    if (subtleOnly) {
      // Methods table: keep subtle left bar only for <= 3 days so full-recent views never flood green
      if (f.ageDays > 3) return f;
      tr.classList.add('is-fresh-subtle');
      tr.style.setProperty('--fresh-bar', String(f.barAlpha));
      tr.style.setProperty('--fresh-bar-w', isDark ? f.barWidthDark : f.barWidthLight);
      return f;
    }
    tr.classList.add('is-fresh');
    tr.style.setProperty('--fresh-bar', String(f.barAlpha));
    tr.style.setProperty('--fresh-bg', String(isDark ? f.bgAlphaDark : f.bgAlphaLight));
    tr.style.setProperty('--fresh-bar-w', isDark ? f.barWidthDark : f.barWidthLight);
    return f;
  }

  function appendFreshBadge(parent, f) {
    if (!f || !f.badgeText || f.tier <= 0 || f.tier > 3) return;
    const span = el('span', 'fresh-badge fresh-tier-' + f.tier, f.badgeText);
    if (f.tier === 3) span.style.setProperty('--fresh-text-op', String(f.textOpacity));
    parent.append(span);
  }

  function updateRecentCounts(target, items, getDate, now) {
    const wins = ['6m', '3m', '1m', '15d'];
    const counts = {};
    wins.forEach(w => {
      counts[w] = (items || []).filter(x => matchesRecentWindow(getDate(x), w, now)).length;
      const elCnt = document.querySelector('[data-cnt="' + target + '-' + w + '"]');
      if (elCnt) elCnt.textContent = counts[w] ? ' ' + counts[w] : '';
    });
    const rootBtn = $('recent-root-' + target);
    if (rootBtn) {
      rootBtn.textContent = counts['6m'] ? '近6个月开源 ' + counts['6m'] : '近6个月开源';
    }
  }

  function renderLedger() {
    const q = (state.query + ' ' + state.ledgerQuery).trim().toLowerCase();
    const now = Date.now();
    const isDark = document.documentElement.dataset.theme === 'dark';
    const allModels = data.models || [];
    const allDatasets = data.datasets || [];
    const allMethods = data.methods || [];
    const allBenchmarks = data.benchmarks || [];

    // Shared filter predicates guarantee 100% consistency between cross-tab search counts and rendered rows
    const mBase = allModels.filter(m => {
      if (state.modelTier !== 'all' && m.tier !== state.modelTier) return false;
      if (!matchesModelSize(m, state.modelSize)) return false;
      if (!matchesModelAccess(m, state.modelAccess)) return false;
      return !q || matchesSearchQuery(m._hay || '', q);
    });
    const modelsFiltered = mBase.filter(m => matchesRecentWindow(m.releaseDate, state.recentWindow.models, now));

    const dBase = allDatasets.filter(d => {
      if (state.dsUse !== 'all' && !String(d.use || '').includes(state.dsUse)) return false;
      return !q || matchesSearchQuery(d._hay || '', q);
    });
    const datasetsFiltered = dBase.filter(d => matchesRecentWindow(d.releaseDate, state.recentWindow.datasets, now));

    const methBase = allMethods.filter(m => {
      if (state.methodStage !== 'all' && m.stage !== state.methodStage) return false;
      return !q || matchesSearchQuery(m._hay || '', q);
    });
    const methodsFiltered = methBase.filter(m => matchesRecentWindow(m.date, state.recentWindow.methods, now));

    const benchesFiltered = allBenchmarks.filter(b => {
      if (state.benchCat !== 'all' && b.cat !== state.benchCat) return false;
      return !q || matchesSearchQuery(b._hay || '', q);
    });

    const fmtTab = (label, hit, total) => q ? label + ' (' + hit + '/' + total + ')' : label + ' (' + total + ')';
    const subM = $('subtab-models');
    const subD = $('subtab-datasets');
    const subT = $('subtab-methods');
    const subB = $('subtab-benchmarks');
    if (subM) subM.textContent = fmtTab('开源模型', modelsFiltered.length, allModels.length);
    if (subD) subD.textContent = fmtTab('开源数据', datasetsFiltered.length, allDatasets.length);
    if (subT) subT.textContent = fmtTab('训练方法与算法', methodsFiltered.length, allMethods.length);
    if (subB) subB.textContent = fmtTab('开源评测集', benchesFiltered.length, allBenchmarks.length);

    const activeTab = state.ledgerTab;

    // 1. Open-Source Models
    if (activeTab === 'models') {
      updateRecentCounts('models', mBase, m => m.releaseDate, now);

      if (data.arenaPublishDate) {
        $('models-note').textContent =
          '步长级开源开放稠密中间训练步权重；阶段级开源开放 Base / SFT / RL 等阶段权重。参数优先取自 HF 权重索引，Benchmark 对齐 LMArena 开放榜（' +
          data.arenaPublishDate + '），近半个月（15天）新开源随时间自然淡出，未入榜显示 —。';
      }
      const models = sortModels(modelsFiltered, state.modelSort);
      const mc = $('models-count');
      if (mc) mc.textContent = models.length === allModels.length ? allModels.length + ' 个' : '匹配 ' + models.length + ' / ' + allModels.length;

      const mBody = $('models-tbody');
      mBody.replaceChildren();
      models.forEach(m => {
        const tr = el('tr');
        tr.dataset.slug = m.slug || '';
        const f = applyFreshStyle(tr, m.releaseDate, now, isDark, false);

        const tdName = el('td');
        tdName.append(extLink(m.hfUrl, '', m.name));
        appendFreshBadge(tdName, f);

        const tdOrg = el('td', 'muted', m.org);

        const tdTier = el('td');
        if (m.tier === 'step') {
          tdTier.append(el('span', 'tag-inline tag-open', '步长'));
          if (m.stepBranches >= 5) {
            const sp = el('span', 'mono muted', m.stepBranches + ' 步');
            const vc = Number(m.stepVerifiedCommits || 0);
            sp.title = vc > 0
              ? '共 ' + m.stepBranches + ' 个候选步长提交（已抽验 ' + vc + ' 个独立权重提交与 LLM 配置）'
              : '共 ' + m.stepBranches + ' 个候选步长提交';
            tdTier.append(sp);
          }
        } else {
          tdTier.append(el('span', 'tag-inline tag-soft', '阶段'));
          tdTier.append(el('span', 'muted', (m.stages || []).slice(0, 2).join('/')));
        }

        const tdBench = el('td', 'mono');
        tdBench.textContent = Number.isFinite(m.arenaElo) ? m.arenaElo.toFixed(1) : '—';
        if (m.arenaRank) tdBench.title = 'LMArena #' + m.arenaRank + (m.arenaModel ? ' · ' + m.arenaModel : '');

        const tdDate = el('td', 'mono muted' + (f.tier >= 1 && f.tier <= 2 ? ' fresh-date' : ''), m.releaseDate || '—');
        const tdSpec = el('td', 'muted', (m.params || '') + ' · ' + (m.license || ''));

        const tdLinks = el('td');
        tdLinks.append(extLink(m.reportUrl || m.hfUrl, 'table-link', m.reportLabel || '报告'));
        tdLinks.append(document.createTextNode(' · '));
        tdLinks.append(extLink(m.checkpointUrl || m.hfUrl, 'table-link', m.checkpointUrl ? 'Checkpoints' : 'HF'));

        tr.append(tdName, tdOrg, tdTier, tdBench, tdDate, tdSpec, tdLinks);
        mBody.append(tr);
      });
      if (!models.length) {
        const tr = el('tr');
        const td = el('td', 'empty-msg', '当前筛选下暂无匹配的开源模型。');
        td.colSpan = 7;
        tr.append(td);
        mBody.append(tr);
      }
    }

    // 2. Open-Source Datasets
    if (activeTab === 'datasets') {
      updateRecentCounts('datasets', dBase, d => d.releaseDate, now);
      const datasets = datasetsFiltered;
      const dc = $('datasets-count');
      if (dc) dc.textContent = datasets.length === allDatasets.length ? allDatasets.length + ' 个' : '匹配 ' + datasets.length + ' / ' + allDatasets.length;

      const dBody = $('datasets-tbody');
      dBody.replaceChildren();
      datasets.forEach(d => {
        const tr = el('tr');
        tr.dataset.slug = d.slug || '';
        const f = applyFreshStyle(tr, d.releaseDate, now, isDark, false);

        const tdName = el('td');
        tdName.append(extLink(d.hfUrl, '', d.name));
        appendFreshBadge(tdName, f);
        if (d.note) {
          tdName.append(el('div', 'muted', d.note));
        }

        const tdOrg = el('td', 'muted', d.org);
        const tdDate = el('td', 'mono muted' + (f.tier >= 1 && f.tier <= 2 ? ' fresh-date' : ''), d.releaseDate || '—');
        const tdUse = el('td');
        tdUse.append(el('span', 'tag-inline ' + (String(d.use).includes('RL') ? 'tag-rl' : 'tag-open'), d.use));
        tdUse.append(el('span', 'muted', d.scale || ''));
        const tdLic = el('td', 'muted', d.license || '—');
        const tdLink = el('td');
        tdLink.append(extLink(d.hfUrl, 'table-link', 'HF ↗'));
        if (d.reportUrl && d.reportUrl !== d.hfUrl) {
          tdLink.append(document.createTextNode(' · '));
          tdLink.append(extLink(d.reportUrl, 'table-link', d.reportLabel || '论文'));
        }

        tr.append(tdName, tdOrg, tdDate, tdUse, tdLic, tdLink);
        dBody.append(tr);
      });
      if (!datasets.length) {
        const tr = el('tr');
        const td = el('td', 'empty-msg', '当前筛选下暂无匹配的开源数据集。');
        td.colSpan = 6;
        tr.append(td);
        dBody.append(tr);
      }
    }

    // 3. Model Training Methods & Algorithms (all 6 lifecycle stages + 6m/3m/1m/15d windows)
    if (activeTab === 'methods') {
      updateRecentCounts('methods', methBase, m => m.date, now);
      const methods = methodsFiltered;
      const methC = $('methods-count');
      if (methC) methC.textContent = methods.length === allMethods.length ? allMethods.length + ' 条' : '匹配 ' + methods.length + ' / ' + allMethods.length;

      const tbody = $('methods-tbody');
      tbody.replaceChildren();
      methods.forEach(m => {
        const tr = el('tr');
        const f = applyFreshStyle(tr, m.date, now, isDark, true);
        const tdTitle = el('td');
        const lk = extLink(m.link, '', m.zhTitle || m.title);
        if (m.title && m.title !== m.zhTitle) lk.title = m.title;
        tdTitle.append(lk);
        if (m.why) tdTitle.append(el('div', 'muted', m.why));

        const tdStage = el('td');
        const sm = METHOD_STAGE_META[m.stage] || METHOD_STAGE_META.pretrain;
        tdStage.append(el('span', 'tag-inline ' + sm.cls, sm.label));

        const tdDate = el('td', 'mono muted' + (f.tier >= 1 && f.tier <= 2 ? ' fresh-date' : ''), m.date || '—');
        const sigStr = m.signal > 0 ? ' · ↑' + m.signal : '';
        const tdSrc = el('td', 'muted', (m.form || '论文') + (m.source ? ' · ' + m.source : '') + sigStr);
        tr.append(tdTitle, tdStage, tdDate, tdSrc);
        tbody.append(tr);
      });
      if (!methods.length) {
        const tr = el('tr');
        const td = el('td', 'empty-msg', '当前阶段或时间窗口下暂无匹配的方法条目。');
        td.colSpan = 4;
        tr.append(td);
        tbody.append(tr);
      }
    }

    // 4. Open-Source Benchmarks (6 evaluation sub-categories, honest 3-state access/license provenance)
    if (activeTab === 'benchmarks') {
      const benches = [...benchesFiltered].sort((a, b) => {
        if (state.benchSort === 'date') {
          return String(b.releaseDate || '').localeCompare(String(a.releaseDate || '')) || (b.likes - a.likes);
        }
        return (b.likes - a.likes) || String(b.releaseDate || '').localeCompare(String(a.releaseDate || ''));
      });
      const bc = $('benchmarks-count');
      if (bc) bc.textContent = benches.length === allBenchmarks.length ? allBenchmarks.length + ' 个' : '匹配 ' + benches.length + ' / ' + allBenchmarks.length;

      const bBody = $('benchmarks-tbody');
      bBody.replaceChildren();
      benches.forEach(b => {
        const tr = el('tr');
        tr.dataset.slug = b.slug || '';
        const f = applyFreshStyle(tr, b.releaseDate, now, isDark, false);

        const tdName = el('td');
        tdName.append(extLink(b.hfUrl, '', b.name));
        appendFreshBadge(tdName, f);
        if (b.note) tdName.append(el('div', 'muted', b.note));

        const tdCat = el('td');
        const cm = BENCH_CAT_META[b.cat] || BENCH_CAT_META.general;
        tdCat.append(el('span', 'tag-inline ' + cm.cls, cm.label));

        const tdOrg = el('td', 'muted', b.org);
        const tdDate = el('td', 'mono muted' + (f.tier >= 1 && f.tier <= 2 ? ' fresh-date' : ''), b.releaseDate || '—');
        if (b.updatedDate && b.updatedDate !== b.releaseDate) {
          tdDate.title = '最近更新：' + b.updatedDate;
        }

        const tdSpec = el('td', 'muted');
        tdSpec.append(document.createTextNode((b.scale ? b.scale + ' · ' : '') + (b.license || '未核验')));
        if (b.likes > 0) {
          tdSpec.append(el('span', 'mono muted', ' · ♥' + b.likes));
        }

        const tdLink = el('td');
        tdLink.append(extLink(b.hfUrl, 'table-link', 'HF ↗'));
        if (b.reportUrl && b.reportUrl !== b.hfUrl) {
          tdLink.append(document.createTextNode(' · '));
          tdLink.append(extLink(b.reportUrl, 'table-link', b.reportLabel || '论文'));
        }

        tr.append(tdName, tdCat, tdOrg, tdDate, tdSpec, tdLink);
        bBody.append(tr);
      });
      if (!benches.length) {
        const tr = el('tr');
        const td = el('td', 'empty-msg', '当前分类下暂无匹配的开源评测集。');
        td.colSpan = 6;
        tr.append(td);
        bBody.append(tr);
      }
    }
  }

  // ==================== EVENTS ====================
  document.querySelectorAll('[data-kind]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.kind = btn.dataset.kind;
      document.querySelectorAll('[data-kind]').forEach(b => b.classList.toggle('active', b === btn));
      renderStream();
    });
  });

  $('btn-open-only').addEventListener('click', () => {
    state.openOnly = !state.openOnly;
    const b = $('btn-open-only');
    b.classList.toggle('active', state.openOnly);
    b.setAttribute('aria-pressed', String(state.openOnly));
    renderStream();
  });

  document.querySelectorAll('[data-model-tier]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.modelTier = btn.dataset.modelTier;
      syncLedgerControls();
      renderLedger();
    });
  });
  document.querySelectorAll('[data-model-size]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.modelSize = btn.dataset.modelSize;
      syncLedgerControls();
      renderLedger();
    });
  });
  document.querySelectorAll('[data-model-access]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.modelAccess = btn.dataset.modelAccess;
      syncLedgerControls();
      renderLedger();
    });
  });
  document.querySelectorAll('[data-model-sort]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.modelSort = btn.dataset.modelSort;
      state.modelSortAutoDate = false;
      state.prevModelSort = state.modelSort;
      syncLedgerControls();
      renderLedger();
    });
  });

  function setRecentWindow(target, win) {
    if (!['models', 'datasets', 'methods'].includes(target)) return;
    const prev = state.recentWindow[target] || 'all';
    state.recentWindow[target] = win;
    if (target === 'models') {
      if (prev === 'all' && win !== 'all' && state.modelSort === 'benchmark') {
        state.prevModelSort = state.modelSort;
        state.modelSort = 'date';
        state.modelSortAutoDate = true;
      } else if (prev !== 'all' && win === 'all' && state.modelSortAutoDate) {
        state.modelSort = state.prevModelSort || 'benchmark';
        state.modelSortAutoDate = false;
      }
    }
    syncLedgerControls();
    renderLedger();
  }

  document.querySelectorAll('[data-recent-root]').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.recentTarget;
      const rootKey = btn.dataset.recentRoot;
      if (rootKey === 'all') {
        setRecentWindow(target, 'all');
      } else {
        const cur = state.recentWindow[target] || 'all';
        setRecentWindow(target, cur === 'all' ? '6m' : 'all');
      }
    });
  });
  document.querySelectorAll('[data-recent-win]').forEach(btn => {
    btn.addEventListener('click', () => {
      setRecentWindow(btn.dataset.recentTarget, btn.dataset.recentWin);
    });
  });

  document.querySelectorAll('[data-method-stage]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.methodStage = btn.dataset.methodStage;
      syncLedgerControls();
      renderLedger();
    });
  });
  document.querySelectorAll('[data-bench-cat]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.benchCat = btn.dataset.benchCat;
      syncLedgerControls();
      renderLedger();
    });
  });
  document.querySelectorAll('[data-bench-sort]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.benchSort = btn.dataset.benchSort;
      syncLedgerControls();
      renderLedger();
    });
  });
  const briefToggle = $('brief-toggle');
  if (briefToggle) {
    briefToggle.addEventListener('click', () => {
      state.briefExpanded = !state.briefExpanded;
      applyBriefHeightCollapse();
    });
  }
  const hotPager = $('hot-list');
  const hotPrev = $('hot-prev');
  const hotNext = $('hot-next');
  const reducedMotionMQ = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  if (hotPrev) hotPrev.addEventListener('click', () => goToHotPage(hotCurrentPage - 1));
  if (hotNext) hotNext.addEventListener('click', () => goToHotPage(hotCurrentPage + 1));
  if (hotPager) {
    hotPager.addEventListener('scroll', syncHotPagerUI, { passive: true });
    hotPager.addEventListener('keydown', e => {
      if (e.key === 'ArrowRight') { e.preventDefault(); goToHotPage(hotCurrentPage + 1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); goToHotPage(hotCurrentPage - 1); }
    });
  }

  // Back-to-top floating button + footer top button (never alters location.hash / active view!)
  const backTopBtn = $('btn-back-top');
  const footTopBtn = $('btn-foot-top');
  function scrollToTop() {
    window.scrollTo({
      top: 0,
      behavior: reducedMotionMQ && reducedMotionMQ.matches ? 'auto' : 'smooth',
    });
  }
  function syncBackTopBtn() {
    if (!backTopBtn) return;
    const show = window.scrollY > BACK_TOP_SHOW_Y;
    backTopBtn.setAttribute('aria-hidden', String(!show));
    backTopBtn.tabIndex = show ? 0 : -1;
    if (show) {
      backTopBtn.hidden = false;
      requestAnimationFrame(() => backTopBtn.classList.add('is-visible'));
    } else {
      backTopBtn.classList.remove('is-visible');
      if (window.scrollY <= 40) backTopBtn.hidden = true;
    }
  }
  if (backTopBtn) backTopBtn.addEventListener('click', scrollToTop);
  if (footTopBtn) footTopBtn.addEventListener('click', scrollToTop);
  window.addEventListener('scroll', syncBackTopBtn, { passive: true });
  window.addEventListener('resize', () => {
    syncHotPagerUI();
    applyBriefHeightCollapse();
  }, { passive: true });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      updateMastDate();
      renderLedger();
    }
  });
  document.querySelectorAll('[data-ds-use]').forEach(btn => {
    btn.addEventListener('click', () => {
      state.dsUse = btn.dataset.dsUse;
      syncLedgerControls();
      renderLedger();
    });
  });
  const ledgerFilter = $('ledger-filter');
  if (ledgerFilter) {
    ledgerFilter.addEventListener('input', () => {
      state.ledgerQuery = ledgerFilter.value;
      renderLedger();
    });
  }

  // Minimal search toggle
  const searchRow = $('search-row');
  const searchInput = $('search-input');
  const searchToggle = $('btn-search-toggle');
  function openSearch() {
    searchRow.hidden = false;
    searchToggle.setAttribute('aria-expanded', 'true');
    searchInput.focus();
  }
  function closeSearch() {
    state.query = '';
    searchInput.value = '';
    searchRow.hidden = true;
    searchToggle.setAttribute('aria-expanded', 'false');
    renderStream();
    renderLedger();
  }
  searchToggle.addEventListener('click', () => {
    if (searchRow.hidden) openSearch(); else closeSearch();
  });
  $('search-close').addEventListener('click', closeSearch);
  searchInput.addEventListener('input', () => {
    state.query = searchInput.value;
    renderStream();
    renderLedger();
  });
  document.addEventListener('keydown', e => {
    if ((e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) && document.activeElement !== searchInput) {
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
      e.preventDefault();
      openSearch();
    } else if (e.key === 'Escape' && !searchRow.hidden) {
      closeSearch();
    }
  });

  function applyHash() {
    const r = resolveHashRoute(location.hash, state.view, state.ledgerTab);
    if (r.unchanged) return;
    if (r.view === 'ledger') {
      state.ledgerTab = r.ledgerTab;
      setView('ledger', false);
      setLedgerTab(state.ledgerTab, false);
    } else {
      setView('frontier', false);
    }
  }
  window.addEventListener('hashchange', applyHash);

  applyHash();
  renderStream();
  renderLedger();
  syncBackTopBtn();
})(globalThis);
