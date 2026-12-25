/* UI & Theme deterministic tests for YuGoAI Reading Desk v3.0. Run: node verify-ui.cjs */
'use strict';

const assert = require('node:assert/strict');
const path = require('node:path');

require(path.join(__dirname, 'app.js'));
const {
  LEDGER_TABS,
  resolveTheme,
  safeUrl,
  decodeModelAccess,
  matchesModelAccess,
  matchesModelSize,
  sortModels,
  matchesRecentWindow,
  matchesSearchQuery,
  calcFreshness,
  briefCollapseByHeight,
  chunkHotPages,
  resolveHashRoute,
} = globalThis.YuGoDesk;

// Theme resolution across all 4 modes
assert.equal(resolveTheme('system', { systemDark: false }), 'light');
assert.equal(resolveTheme('system', { systemDark: true }), 'dark');
assert.equal(resolveTheme('light', { systemDark: true }), 'light');
assert.equal(resolveTheme('dark', { systemDark: false }), 'dark');
// Beijing time boundaries (06:30..18:30 light, else dark)
assert.equal(resolveTheme('time', { now: new Date('2026-12-18T02:00:00Z') }), 'light');  // 10:00 BJT
assert.equal(resolveTheme('time', { now: new Date('2026-12-17T22:30:00Z') }), 'light');  // 06:30 BJT
assert.equal(resolveTheme('time', { now: new Date('2026-12-17T22:29:00Z') }), 'dark');   // 06:29 BJT
assert.equal(resolveTheme('time', { now: new Date('2026-12-18T10:30:00Z') }), 'dark');   // 18:30 BJT
assert.equal(resolveTheme('time', { now: new Date('2026-12-18T15:00:00Z') }), 'dark');   // 23:00 BJT

// URL safety
assert.equal(safeUrl('https://arxiv.org/abs/2512.13961'), 'https://arxiv.org/abs/2512.13961');
assert.equal(safeUrl('javascript:alert(1)'), '');
assert.equal(safeUrl('http://insecure.example.com'), '');
assert.equal(safeUrl('https://user:pass@example.com'), '');

// Model size classification & sorting (unknown paramB always sorts last)
const sampleModels = [
  { name: 'Small-7B', paramB: 7, sizeBucket: 'small', arenaElo: 1300, releaseDate: '2026-10-01' },
  { name: 'Mid-32B', paramB: 32, sizeBucket: 'medium', arenaElo: 1410, releaseDate: '2026-11-01' },
  { name: 'Unknown', paramB: null, sizeBucket: 'unknown', arenaElo: 1450, releaseDate: '2026-12-01' },
  { name: 'XL-763B', paramB: 763.2, sizeBucket: 'xlarge', arenaElo: 1500, releaseDate: '2026-12-14' },
];
assert.equal(matchesModelSize(sampleModels[0], 'small'), true);
assert.equal(matchesModelSize(sampleModels[1], 'medium'), true);
assert.equal(matchesModelSize(sampleModels[2], 'small'), false);
assert.equal(matchesModelSize(sampleModels[2], 'all'), true);
assert.deepEqual(sortModels(sampleModels, 'size_desc').map(m => m.name), ['XL-763B', 'Mid-32B', 'Small-7B', 'Unknown']);
assert.deepEqual(sortModels(sampleModels, 'size_asc').map(m => m.name), ['Small-7B', 'Mid-32B', 'XL-763B', 'Unknown']);

// Unified 15-day (ageDays 0..14) BJT freshness fade & 6m/3m/1m/15d recent-window tests
const bjtDec21Noon = Date.parse('2026-12-21T04:00:00Z');       // 2026-12-21 12:00 BJT
const bjtDec22JustPastMid = Date.parse('2026-12-21T16:01:00Z'); // 2026-12-22 00:01 BJT
const f0 = calcFreshness('2026-12-21', bjtDec21Noon);
const f1 = calcFreshness('2026-12-20', bjtDec21Noon);
const f4 = calcFreshness('2026-12-17', bjtDec21Noon);
const f7 = calcFreshness('2026-12-14', bjtDec21Noon);
const f11 = calcFreshness('2026-12-10', bjtDec21Noon);
const f14 = calcFreshness('2026-12-07', bjtDec21Noon);
const f15 = calcFreshness('2026-12-06', bjtDec21Noon);
const fFuture = calcFreshness('2026-12-25', bjtDec21Noon);
const fBad = calcFreshness('', bjtDec21Noon);
const fMid = calcFreshness('2026-12-21', bjtDec22JustPastMid);
assert.equal(f0.tier, 1);
assert.equal(f0.ratio, 1);
assert.equal(f0.badgeText, '新 · 今日');
assert.equal(f1.tier, 1);
assert.equal(f1.badgeText, '新 · 昨天');
assert.equal(f4.tier, 2);
assert.equal(f4.badgeText, '新 · 4天前');
assert.ok(f4.ratio < f1.ratio && f4.ratio > f7.ratio);
assert.equal(f7.tier, 3);
assert.equal(f7.badgeText, '7天前');
assert.equal(f11.tier, 4);
assert.equal(f11.badgeText, '');
assert.equal(f11.bgAlphaLight, 0);
// ageDays=14 is the last day inside 15d window AND retains faint freshness (aligned single source of truth); ageDays=15 drops to 0
assert.ok(f14.ratio > 0 && f14.tier === 4);
assert.equal(f15.ratio, 0);
assert.equal(f15.tier, 0);
assert.equal(f15.barAlpha, 0);
assert.equal(fFuture.ratio, 0);
assert.equal(fBad.ratio, 0);
assert.equal(fMid.ageDays, 1); // BJT midnight rollover works accurately

// matchesRecentWindow exact day boundaries (15d=0..14, 1m=0..29, 3m=0..89, 6m=0..179), BJT timezone & invalid/future dates
assert.equal(matchesRecentWindow('2026-12-21', '15d', bjtDec21Noon), true);
assert.equal(matchesRecentWindow('2026-12-07', '15d', bjtDec21Noon), true);   // ageDays=14 -> IN 15d
assert.equal(matchesRecentWindow('2026-12-06', '15d', bjtDec21Noon), false);  // ageDays=15 -> OUT of 15d
assert.equal(matchesRecentWindow('2026-11-22', '1m', bjtDec21Noon), true);    // ageDays=29 -> IN 1m
assert.equal(matchesRecentWindow('2026-11-21', '1m', bjtDec21Noon), false);   // ageDays=30 -> OUT of 1m
assert.equal(matchesRecentWindow('2026-09-23', '3m', bjtDec21Noon), true);    // ageDays=89 -> IN 3m
assert.equal(matchesRecentWindow('2026-09-22', '3m', bjtDec21Noon), false);   // ageDays=90 -> OUT of 3m
assert.equal(matchesRecentWindow('2026-06-25', '6m', bjtDec21Noon), true);    // ageDays=179 -> IN 6m
assert.equal(matchesRecentWindow('2026-06-24', '6m', bjtDec21Noon), false);   // ageDays=180 -> OUT of 6m
// BJT rollover for UTC ISO timestamp: 2026-12-21T16:30:00Z is 2026-12-22 00:30 BJT (future at Dec 21 noon, today at Dec 22 00:01)
assert.equal(matchesRecentWindow('2026-12-21T16:30:00Z', '15d', bjtDec21Noon), false);
assert.equal(matchesRecentWindow('2026-12-21T16:30:00Z', '15d', bjtDec22JustPastMid), true);
// Malformed, empty & future dates excluded from recent windows, kept in 'all'
for (const bad of ['', '2026-12-25', '2026/12/21', '2026-02-30']) {
  assert.equal(matchesRecentWindow(bad, '6m', bjtDec21Noon), false);
  assert.equal(matchesRecentWindow(bad, '15d', bjtDec21Noon), false);
  assert.equal(matchesRecentWindow(bad, 'all', bjtDec21Noon), true);
}

// Collapsible brief 60% viewport-height threshold tests
// Desktop 900px viewport -> 60% = 540px: 8 bullets taking 310px must NOT collapse
assert.deepEqual(
  briefCollapseByHeight([65, 100, 135, 170, 205, 240, 275, 310], 324, 900),
  { showCount: 8, hiddenCount: 0, collapsible: false },
);
// Compact 600px viewport -> 60% = 360px (usable 322px): 8 bullets taking 440px collapse cleanly to 5 complete items
assert.deepEqual(
  briefCollapseByHeight([90, 145, 200, 255, 310, 365, 420, 475], 490, 600),
  { showCount: 5, hiddenCount: 3, collapsible: true },
);

// Paged swipeable hot-topics list chunking (5 per group)
const hotPages = chunkHotPages(Array.from({ length: 20 }, (_, i) => i + 1), 5);
assert.equal(hotPages.length, 4);
assert.deepEqual(hotPages[0], [1, 2, 3, 4, 5]);
assert.deepEqual(hotPages[3], [16, 17, 18, 19, 20]);

// Regression test: all 4 ledger tabs (including #ledger-benchmarks) route cleanly & #top NEVER switches view
assert.deepEqual(LEDGER_TABS, ['models', 'datasets', 'methods', 'benchmarks']);
assert.deepEqual(resolveHashRoute('#top', 'ledger', 'benchmarks'), { view: 'ledger', ledgerTab: 'benchmarks', unchanged: true });
assert.deepEqual(resolveHashRoute('#top', 'ledger', 'datasets'), { view: 'ledger', ledgerTab: 'datasets', unchanged: true });
assert.deepEqual(resolveHashRoute('#ledger-methods', 'frontier', 'models'), { view: 'ledger', ledgerTab: 'methods', unchanged: false });
assert.deepEqual(resolveHashRoute('#ledger-benchmarks', 'frontier', 'models'), { view: 'ledger', ledgerTab: 'benchmarks', unchanged: false });
assert.deepEqual(resolveHashRoute('#frontier', 'ledger', 'benchmarks'), { view: 'frontier', ledgerTab: 'benchmarks', unchanged: false });

// Regression test: CN/EN synonym search (OR within token group, AND across tokens, strict ASCII word boundaries)
assert.equal(matchesSearchQuery('nanbeige/nanbeige4.3-33b', '南北阁'), true);
assert.equal(matchesSearchQuery('zai-org/glm-5.3 frontier moe', '智谱 5.3'), true);
assert.equal(matchesSearchQuery('zai-org/glm-5.3 frontier moe', '智谱 qwen'), false);
assert.equal(matchesSearchQuery('openai/mrcr 1m context', '长上下文'), true);
assert.equal(matchesSearchQuery('livecodebench code generation', '代码'), true);
assert.equal(matchesSearchQuery('swe-bench verified github', 'swe'), true);
assert.equal(matchesSearchQuery('sweet dessert recipe', 'swe'), false);
assert.equal(matchesSearchQuery('unicode decoder algorithm', 'code'), false);
assert.equal(matchesSearchQuery('unicode decoder algorithm', '代码'), false);
assert.equal(matchesSearchQuery('world model early url check', 'rl'), false);
assert.equal(matchesSearchQuery('grpo rlvr verifiable reward', 'rl'), true);
assert.equal(matchesSearchQuery('olmo-17b instruct', '7b'), false);
assert.equal(matchesSearchQuery('qwen-7b-instruct', '7b'), true);
assert.equal(matchesSearchQuery('rl2 fast policy agent', 'rl'), false);
assert.equal(matchesSearchQuery('my_rl_helper script', 'rl'), false);
assert.equal(matchesSearchQuery('openai/gpt-oss-120b', '20b'), false);
assert.equal(matchesSearchQuery('openai/gpt-oss-20b', '20b'), true);
assert.equal(matchesSearchQuery('arxiv.org/abs/2612.24800 sage-evolve', '2612.24800'), true);

// Regression test (v3.6-r5): model access decoding (strict === 18 legacy guard; truncated/non-string/prototype/unknown never default to 'open') & access filter
assert.equal(decodeModelAccess(Array(17).fill('x')), 'unknown');
assert.equal(decodeModelAccess(Array(18).fill('x')), 'open');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'o']), 'open');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'r']), 'research');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'g']), 'gated');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'z']), 'unknown');
assert.equal(decodeModelAccess([...Array(18).fill('x'), ['o']]), 'unknown');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'constructor']), 'unknown');
assert.equal(decodeModelAccess([...Array(18).fill('x'), 'toString']), 'unknown');
assert.equal(decodeModelAccess([...Array(18).fill('x'), null]), 'unknown');
const accessModels = [
  { id: 'Qwen/Qwen3-4B', access: 'open' },
  { id: 'facebook/MobileLLM-R2-2.5B', access: 'gated' },
  { id: 'google/gemma-4', access: 'research' },
  { id: 'bad/truncated', access: 'unknown' },
];
assert.equal(accessModels.filter(m => matchesModelAccess(m, 'all')).length, 4);
assert.deepEqual(accessModels.filter(m => matchesModelAccess(m, 'open')).map(m => m.id), ['Qwen/Qwen3-4B']);

console.log('[PASS] UI theme, URL safety, model size/access, 15d freshness/6m-3m-1m-15d windows, synonym search, 60% brief collapse, hot pager & 4-tab/#top route tests passed.');
