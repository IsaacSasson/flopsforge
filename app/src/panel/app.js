import { analyzeNotebook, fmtSeconds, fmtSecondsCoarse, fmtRange, fmtInt, fmtPct, pyValue, paramsText, PROFILES, SPEED_CHECK_SNIPPET } from '../engine/index.js';
import { h, rich, icon, copyText } from './dom.js';
import { inExtension, activeTab, readColab, scrollToCell, fingerprint, COLAB_URL } from './colab.js';
import { History, makeStorage, notebookKeyFromUrl, accuracyRows, groupRuns, median, toCSV } from './history.js';
import { GUIDE_URL, PRIVACY_URL } from './config.js';

const POLL_MS = 3000;
// Chrome Web Store listing; set once the listing is approved, and the web version links to it instead of the zip
const STORE_URL = '';
const root = document.getElementById('app');
const VERSION = (() => {
  try { return chrome.runtime.getManifest().version; } catch { return '0.1'; }
})();

const state = {
  mode: inExtension() ? 'extension' : 'web',
  source: null, // 'colab' | 'file' | 'preview'
  machine: 'colab-cpu',
  notebook: null,
  title: '',
  via: null,
  report: null,
  status: 'idle', // idle | reading | ready | not-colab | error
  error: null,
  errorKind: null, // read | file | analyze
  tabId: null,
  nbKey: null, // which notebook the run history belongs to (null: previews, which aren't recorded)
  fp: null,
  view: { name: 'home' }, // or { name: 'search', id, tab: 'why' | 'faster' } or { name: 'history' }
  menu: null, // 'runtime' | 'more'
  showCheck: false,
  checkCopied: false,
  showHow: false,
  allValues: new Set(),
  openLever: new Map(),
  practice: false,
  guesses: {},
  revealed: new Set(),
  guessOpen: null,
  lastRevealed: null,
  data: null,
  editingData: false,
  showDataCode: false,
  lastRead: null,
  theme: null, // null follows the computer; 'light' | 'dark' once the student picks one
};

// ---------- theme ----------
function applyTheme() {
  if (state.theme) document.documentElement.dataset.theme = state.theme;
  else delete document.documentElement.dataset.theme;
}

// ---------- settings ----------
const store = {
  async get() {
    try {
      if (state.mode === 'extension') return await chrome.storage.local.get(['machine', 'practice', 'theme']);
      return JSON.parse(localStorage.getItem('flopsforge-settings') || '{}');
    } catch {
      return {};
    }
  },
  async set(values) {
    try {
      if (state.mode === 'extension') await chrome.storage.local.set(values);
      else localStorage.setItem('flopsforge-settings', JSON.stringify({ ...(await store.get()), ...values }));
    } catch {
      // storage unavailable; settings just won't persist
    }
  },
};

// ---------- run history ----------
const runLog = new History(makeStorage(state.mode), { version: VERSION });
const recordable = () => !!state.nbKey && (state.source === 'colab' || state.source === 'file');
const nbRuns = () => (state.nbKey ? runLog.runsFor(state.nbKey) : []);

function recordRuns() {
  if (!state.report || !state.notebook || !recordable()) return;
  runLog.observe(state.report, {
    nbKey: state.nbKey,
    source: state.source,
    machine: state.machine,
    speedCheck: state.report.calibration.speedCheck,
    cells: state.notebook.cells,
  }).then(n => { if (n) render(); }).catch(err => console.error(err));
}

// ---------- data flow ----------
function analyze() {
  if (!state.notebook) return;
  try {
    state.report = analyzeNotebook(state.notebook, { machine: state.machine, data: state.data || undefined });
    state.status = 'ready';
    state.error = null;
    state.errorKind = null;
    if (state.view.name === 'search' && !findItem(state.view.id)) state.view = { name: 'home' };
  } catch (err) {
    state.status = 'error';
    state.errorKind = 'analyze';
    state.error = err.message;
    console.error(err);
  }
}

async function refreshFromTab(force = false) {
  if (state.mode !== 'extension' || (state.source && state.source !== 'colab')) return;
  let tab;
  try {
    tab = await activeTab();
  } catch {
    tab = null;
  }
  if (!tab || !COLAB_URL.test(tab.url || '')) {
    if (state.status !== 'not-colab') {
      state.status = 'not-colab';
      state.report = null;
      state.notebook = null;
      state.fp = null;
      state.view = { name: 'home' };
      render();
    }
    return;
  }
  if (tab.id !== state.tabId) {
    state.tabId = tab.id;
    state.fp = null;
    state.view = { name: 'home' };
    state.data = null;
  }
  if (!state.report && state.status !== 'reading') {
    state.status = 'reading';
    render();
  }
  let res;
  try {
    res = await readColab(tab.id);
  } catch (err) {
    res = { ok: false, error: err.message };
  }
  if (!res || !res.ok) {
    state.status = 'error';
    state.errorKind = 'read';
    state.error = (res && res.error) || 'The page did not answer.';
    render();
    return;
  }
  const fp = fingerprint(res.notebook);
  if (!force && fp === state.fp && state.report) return;
  state.fp = fp;
  state.source = 'colab';
  state.nbKey = notebookKeyFromUrl(tab.url);
  state.notebook = res.notebook;
  state.title = res.title || 'Colab notebook';
  state.via = res.via;
  state.lastRead = new Date();
  analyze();
  render();
  recordRuns();
}

async function loadFile(file) {
  try {
    const text = await file.text();
    const nb = JSON.parse(text);
    if (!nb || !Array.isArray(nb.cells)) throw new Error('not a notebook');
    useNotebook(nb, file.name.replace(/\.ipynb$/i, ''), 'file');
  } catch {
    state.status = 'error';
    state.errorKind = 'file';
    state.error = null;
    state.report = null;
    render();
  }
}

function useNotebook(nb, title, source) {
  state.source = source;
  state.nbKey = source === 'file' ? `file:${title}` : null;
  state.notebook = nb;
  state.title = title;
  state.via = source;
  state.view = { name: 'home' };
  state.data = null;
  state.editingData = false;
  state.lastRead = new Date();
  analyze();
  render();
  root.scrollTop = 0;
  recordRuns();
}

function backToColab() {
  state.source = null;
  state.notebook = null;
  state.report = null;
  state.fp = null;
  state.status = 'idle';
  state.view = { name: 'home' };
  refreshFromTab(true);
}

// ---------- helpers ----------
const findItem = id => (state.report ? state.report.items.find(i => i.id === id) : null);
const sum = (list, f) => list.reduce((a, x) => a + f(x), 0);
const ran = it => !!(it.measured && !it.interrupted);
const canJump = () => state.mode === 'extension' && state.source === 'colab' && state.tabId;
const rangeText = (lo, hi) => fmtRange(lo, hi).replace(/\s*–\s*/, ' to ');
const shortParam = k => String(k).replace(/^.*__/, '');

function splitTime(s) {
  const t = fmtSecondsCoarse(s);
  const i = t.lastIndexOf(' ');
  return i < 0 ? [t, ''] : [t.slice(0, i), t.slice(i + 1)];
}

function shortTitle(it) {
  return it.title
    .replace(/ regression with degree-(\d+) polynomial features/, ' + degree-$1 features')
    .replace(/ regression with polynomial features/, ' + polynomial features');
}

function kindLabel(it) {
  if (it.kind === 'fit') return 'single fit';
  if (it.kind === 'cv') return it.cls.replace(/_/g, ' ');
  return it.cls;
}

function subLine(it) {
  return `${it.varName || kindLabel(it)} · cell ${it.cellNumber}`;
}

function stripLabel(it, share) {
  if (share >= 0.6) return shortTitle(it);
  const byFamily = { forest: 'Forest', extratrees: 'Extra trees', tree: 'Tree', knn: 'KNN', svm: 'SVM', linear: 'Linear', gboost: 'Boosting', hgb: 'Boosting', xgb: 'XGBoost', mlp: 'MLP' };
  return byFamily[it.est.family] || it.varName || shortTitle(it);
}

function profileName(id) {
  if (id === 'colab-cpu') return 'Free Colab';
  return PROFILES[id].short.split(' · ')[0];
}

function profileSpec(id) {
  const parts = PROFILES[id].short.split(' · ');
  return parts[1] || '';
}

function pillText(id) {
  return id === 'colab-cpu' ? 'Free Colab · 2 vCPU' : PROFILES[id].short;
}

function go(view) {
  state.view = view;
  state.menu = null;
  state.editingData = false;
  render();
  root.scrollTop = 0;
}

function toggleMenu(name) {
  state.menu = state.menu === name ? null : name;
  render();
}

function dot(kind) {
  return h('span', { class: `dot ${kind || ''}` });
}

function sourcesText(it, r) {
  const cal = it.calibration || {};
  if (cal.how === 'check') return 'your speed check';
  if (cal.how === 'profile') return 'the runtime guess';
  const names = (cal.from || []).map(id => {
    const m = r.items.find(x => x.id === id);
    return m ? (m.varName || shortTitle(m)) : null;
  }).filter(Boolean);
  return names.length ? names.join(', ') : 'your other searches';
}

function niceTicks(total) {
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
  const step = steps.find(s => total / s <= 4) || 7200;
  const minutes = total >= 90;
  const fmt = x => (minutes ? String(Math.round(x / 60)) : String(Math.round(x)));
  const ticks = [];
  for (let x = 0; x < total * 0.85; x += step) ticks.push(fmt(x));
  ticks.push(fmtSecondsCoarse(total));
  return ticks;
}

// ---------- rendering ----------
// Before first use, when the course collects run numbers: one screen with the sharing box (checked)
const needsStart = () => runLog.canUpload && runLog.consent === null;

function render() {
  const keep = root.scrollTop;
  if (needsStart()) {
    root.replaceChildren(h('main', { class: 'content' }, startScreen()));
    return;
  }
  root.replaceChildren(toolbar(), h('main', { class: 'content' }, body()));
  root.scrollTop = keep;
  markScrolled();
}

function markScrolled() {
  const top = root.querySelector('.top');
  if (top) top.classList.toggle('scrolled', root.scrollTop > 4);
}

function toolbar() {
  const bar = h('header', { class: 'top' });
  const add = (...nodes) => bar.append(...nodes.filter(Boolean));
  if (state.view.name === 'search' && state.report) {
    const it = findItem(state.view.id);
    add(
      h('button', { class: 'btn small back', onclick: () => go({ name: 'home' }) }, icon('back', 1.8), 'All searches'),
      h('span', { class: 'spacer' }),
      it && canJump() ? h('button', { class: 'btn small go', title: 'Show this cell in the notebook', onclick: () => scrollToCell(state.tabId, it.cell) }, icon('target', 1.8), `Cell ${it.cellNumber}`) : null,
    );
    return bar;
  }
  if (state.view.name === 'history') {
    add(h('button', { class: 'btn small back', onclick: () => go({ name: 'home' }) }, icon('back', 1.8), 'All searches'));
    return bar;
  }
  if (state.mode === 'web') add(h('span', { class: 'brand', title: 'FlopsForge' }, icon('anvil', 1.8), state.report ? null : 'FlopsForge'));
  if (state.report) {
    add(h('button', {
      class: `pill ${state.menu === 'runtime' ? 'on' : ''}`,
      'aria-haspopup': 'menu',
      'aria-expanded': String(state.menu === 'runtime'),
      title: 'Where the notebook runs',
      onclick: e => { e.stopPropagation(); toggleMenu('runtime'); },
    }, icon('cpu', 1.8), h('span', {}, pillText(state.machine)), icon(state.menu === 'runtime' ? 'chevron-up' : 'chevron-down', 2.4)));
  }
  add(h('span', { class: 'spacer' }));
  if (state.report) {
    add(state.practice
      ? h('button', { class: 'btn on guess-on', 'aria-pressed': 'true', title: 'Guess first is on', onclick: togglePractice }, icon('eye', 1.7), 'Guess first')
      : h('button', { class: 'icon-btn', 'aria-pressed': 'false', 'aria-label': 'Guess first', title: 'Guess first', onclick: togglePractice }, icon('eye', 1.6)));
  }
  add(h('button', {
    class: `icon-btn ${state.menu === 'more' ? 'on' : ''}`,
    'aria-label': 'More options',
    title: 'More',
    'aria-haspopup': 'menu',
    'aria-expanded': String(state.menu === 'more'),
    onclick: e => { e.stopPropagation(); toggleMenu('more'); },
  }, icon('dots')));
  if (state.menu === 'runtime' && state.report) add(runtimeMenu());
  if (state.menu === 'more') add(moreMenu());
  return bar;
}

async function togglePractice() {
  state.practice = !state.practice;
  state.revealed.clear();
  state.lastRevealed = null;
  state.guessOpen = null;
  await store.set({ practice: state.practice });
  render();
}

function runtimeMenu() {
  return h('div', { class: 'popover left', role: 'menu', 'aria-label': 'Where will this run?', onclick: e => e.stopPropagation() },
    h('p', { class: 'pop-head' }, 'Where will this run?'),
    Object.entries(PROFILES).map(([id, p]) => h('button', {
      class: `pop-item ${id === state.machine ? 'selected' : ''}`,
      role: 'menuitemradio',
      'aria-checked': String(id === state.machine),
      onclick: async () => {
        state.machine = id;
        state.menu = null;
        await store.set({ machine: id });
        analyze();
        render();
      },
    }, id === state.machine ? icon('check', 2.2) : h('span'),
    h('span', {}, h('span', { class: 'title' }, profileName(id)), h('span', { class: 'sub' }, p.detail)),
    h('span', { class: 'aside' }, profileSpec(id)))),
    h('div', { class: 'pop-sep' }),
    h('button', {
      class: 'pop-item accent-item',
      role: 'menuitem',
      onclick: () => {
        copyText(SPEED_CHECK_SNIPPET, null);
        state.menu = null;
        state.showCheck = true;
        flashCheckCopied();
      },
    }, icon('gauge', 1.7), h('span', {}, h('span', { class: 'title accent' }, 'Measure this runtime'), h('span', { class: 'sub' }, 'Copies a 3-second cell. Run it once.')), icon('copy', 1.7)),
  );
}

function moreMenu() {
  const r = state.report;
  const known = r ? r.items.find(i => i.data && i.data.known) : null;
  const themeBtn = (label, value) => h('button', {
    'aria-pressed': String(state.theme === value),
    onclick: async () => {
      state.theme = value;
      applyTheme();
      await store.set({ theme: value || 'system' });
      render();
    },
  }, label);
  return h('div', { class: 'popover right', role: 'menu', 'aria-label': 'More', onclick: e => e.stopPropagation() },
    h('div', { class: 'theme-block' },
      h('span', { class: 'pop-head', style: { padding: '4px 0 0' } }, 'Theme'),
      h('div', { class: 'seg-control' }, themeBtn('Dark', 'dark'), themeBtn('Light', 'light'), themeBtn('Computer', null))),
    h('div', { class: 'pop-sep' }),
    state.mode === 'extension' && (!state.source || state.source === 'colab') ? h('button', {
      class: 'pop-item', role: 'menuitem',
      onclick: () => { state.menu = null; render(); refreshFromTab(true); },
    }, icon('refresh', 1.7), h('span', {}, h('span', { class: 'title' }, 'Read the notebook again'), h('span', { class: 'sub' }, 'It also re-reads on its own every 3 s')), h('span')) : null,
    r ? h('button', {
      class: 'pop-item', role: 'menuitem',
      onclick: () => { state.menu = null; state.editingData = true; state.view = { name: 'home' }; render(); root.scrollTop = 0; },
    }, icon('table', 1.7), h('span', {},
      h('span', { class: 'title' }, 'Training data size'),
      h('span', { class: 'sub' }, known ? `${fmtInt(known.data.rows)} × ${fmtInt(known.data.cols)}, ${known.data.source === 'entered by you' ? 'entered by you' : 'read from your code'}` : 'Not known yet')),
    h('span', { class: 'aside accent' }, 'Change')) : null,
    h('button', {
      class: 'pop-item', role: 'menuitem',
      onclick: () => {
        state.menu = null;
        state.showHow = true;
        state.view = { name: 'home' };
        render();
        const el = root.querySelector('#how');
        if (el) el.scrollIntoView({ block: 'start' });
      },
    }, icon('info', 1.7), h('span', {}, h('span', { class: 'title' }, 'How these estimates work'), h('span', { class: 'sub' }, 'About 20% off after a check, 1.5× before')), h('span')),
    recordable() ? h('button', {
      class: 'pop-item', role: 'menuitem',
      onclick: () => go({ name: 'history' }),
    }, icon('chart', 1.7), h('span', {}, h('span', { class: 'title' }, 'Your runs'), h('span', { class: 'sub' }, `${nbRuns().length} saved · estimate vs. real, before vs. after`)), h('span')) : null,
    GUIDE_URL ? h('a', { class: 'pop-item', role: 'menuitem', href: GUIDE_URL, target: '_blank', rel: 'noopener' },
      icon('book', 1.7), h('span', {}, h('span', { class: 'title' }, 'Student guide'), h('span', { class: 'sub' }, 'Step by step, with pictures')), icon('external', 1.7)) : null,
    h(PRIVACY_URL ? 'a' : 'div', { class: 'pop-item', role: PRIVACY_URL ? 'menuitem' : 'note', href: PRIVACY_URL || null, target: PRIVACY_URL ? '_blank' : null, rel: PRIVACY_URL ? 'noopener' : null },
      icon('lock', 1.7), h('span', {}, h('span', { class: 'title' }, 'Privacy'), h('span', { class: 'sub' }, privacyLine())), PRIVACY_URL ? icon('external', 1.7) : h('span')),
    h('div', { class: 'pop-sep' }),
    h('p', { class: 'pop-foot' }, `FlopsForge ${VERSION} · estimates, not guarantees`),
  );
}

function flashCheckCopied() {
  state.checkCopied = true;
  render();
  setTimeout(() => { state.checkCopied = false; render(); }, 1800);
}

function body() {
  if (state.status === 'reading' && !state.report) return loadingState();
  if (state.status === 'error' && !state.report) return errorState();
  if (!state.report) return state.mode === 'web' ? welcomeWeb() : welcomeExtension();
  const r = state.report;
  const parts = [];
  if (state.view.name === 'search') {
    const it = findItem(state.view.id);
    if (it) return searchView(it, r);
    state.view = { name: 'home' };
  }
  if (state.view.name === 'history') return historyView();
  if (state.mode === 'extension' && state.source && state.source !== 'colab' && state.source !== 'preview') parts.push(sourceBanner());
  if (!r.items.length) {
    parts.push(nothingFound());
    if (r.unfit.length || r.issues.length) parts.push(footnotes(r), r.issues.length ? issuesSection(r) : null);
    return parts;
  }
  return [...parts, ...homeView(r)];
}

// ---------- empty, loading, error ----------
function filePicker(label, cls = 'drop') {
  const input = h('input', { type: 'file', accept: '.ipynb,application/json', class: 'visually-hidden', onchange: e => e.target.files[0] && loadFile(e.target.files[0]) });
  const zone = h('label', {
    class: cls,
    ondragover: e => { e.preventDefault(); zone.classList.add('over'); },
    ondragleave: () => zone.classList.remove('over'),
    ondrop: e => { e.preventDefault(); zone.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) loadFile(f); },
  }, input, label);
  return zone;
}

function privacyLine() {
  if (runLog.canUpload && runLog.consent) return 'Shares run numbers only. Never your code or name.';
  return 'Runs in your browser. Nothing is sent.';
}

function footLine() {
  const sharing = runLog.canUpload && runLog.consent;
  return h('div', { class: 'foot-line' },
    h('span', {}, dot('hot'), 'Runs in your browser', h('span', { class: 'sep', style: { color: 'var(--t4)' } }, '//'), sharing ? 'shares run numbers' : 'nothing is sent'),
    PRIVACY_URL ? h('a', { href: PRIVACY_URL, target: '_blank', rel: 'noopener' }, 'Privacy') : state.mode === 'web' ? h('a', { href: 'privacy.html' }, 'Privacy') : null);
}

function startScreen() {
  const box = h('input', { type: 'checkbox', checked: true });
  const begin = async () => { await runLog.setConsent(box.checked); render(); };
  return [
    h('section', { class: 'welcome' },
      h('p', { class: 'eyebrow' }, 'FlopsForge', h('span', { class: 'sep' }, '//'), state.mode === 'web' ? 'for notebooks' : 'for Colab'),
      h('h1', {}, 'Before you start'),
      h('p', { class: 'lede' }, 'FlopsForge saves each search you run: the estimate, the real time and the score. You can share those numbers with the course study.')),
    h('label', { class: 'consent-box' }, box,
      h('span', {},
        h('span', { class: 't' }, 'Share my anonymous run numbers'),
        h('span', { class: 's' }, 'Times, scores and model settings, sent as you get results. Never your code, variable names, notebook text or who you are.'))),
    h('div', { class: 'welcome-actions' },
      h('button', { class: 'btn primary', onclick: begin }, 'Start'),
      h('p', { class: 'small', style: { color: 'var(--t3)', textAlign: 'center' } }, 'Change it any time under ⋯ → Your runs. ',
        PRIVACY_URL ? h('a', { href: PRIVACY_URL, target: '_blank', rel: 'noopener', style: { color: 'var(--t2)' } }, 'Privacy') : null)),
  ];
}

function welcomeExtension() {
  return [
    h('section', { class: 'welcome' },
      h('p', { class: 'eyebrow' }, 'FlopsForge', h('span', { class: 'sep' }, '//'), 'for Colab'),
      h('h1', {}, 'Know before you train.'),
      h('p', { class: 'lede' }, state.status === 'not-colab'
        ? 'Open a Colab notebook. FlopsForge reads it and shows how long training will take, what\'s slow, and what to change.'
        : 'Open a Colab notebook, or drop one here. FlopsForge shows how long training will take, what\'s slow, and what to change.')),
    h('div', { class: 'welcome-actions' },
      filePicker([icon('upload', 1.7), 'Drop a .ipynb file'])),
    h('ol', { class: 'steps' },
      step('01', 'Open your notebook in Colab', 'The panel reads it as you edit.'),
      step('02', 'See the time before you run', 'And which search eats it.'),
      step('03', 'Try a faster version, compare', 'Time and score, side by side.')),
    GUIDE_URL ? h('a', { class: 'text-btn', style: { alignSelf: 'center', marginTop: '16px' }, href: GUIDE_URL, target: '_blank', rel: 'noopener' }, 'New here? The 2-minute guide') : null,
    h('span', { class: 'spacer' }),
    footLine(),
  ];
}

function step(n, t, s) {
  return h('li', {}, h('span', { class: 'n' }, n), h('span', {}, h('span', { class: 't' }, t), h('span', { class: 's' }, s)));
}

function welcomeWeb() {
  return [
    h('section', { class: 'welcome', style: { paddingTop: '26px' } },
      h('p', { class: 'eyebrow' }, 'For Colab and Jupyter notebooks'),
      h('h1', { style: { fontSize: '42px' } }, 'Know before you train.'),
      h('p', { class: 'lede' }, 'Drop a notebook to see how many models it trains, how long that takes, and what would make it faster.')),
    h('div', { style: { padding: '22px 20px 0' } },
      filePicker([icon('upload', 1.7), h('span', {}, 'Drop a .ipynb file, or click to choose'), h('span', { class: 'hint' }, 'In Colab: File → Download → Download .ipynb')], 'drop big')),
    h('section', { class: 'card', style: { marginTop: '26px' } },
      h('h2', { style: { fontSize: '18px', fontWeight: '400' } }, 'Get the Chrome extension'),
      h('p', {}, 'It sits next to your notebook in Colab and updates as you run cells, so there\'s nothing to download and drop.'),
      STORE_URL
        ? h('a', { class: 'btn primary', href: STORE_URL, target: '_blank', rel: 'noopener' }, 'Add to Chrome')
        : h('a', { class: 'btn primary', href: 'flopsforge-colab.zip', download: '' }, icon('download', 2), 'Download the extension (.zip)'),
      STORE_URL ? null : h('ol', { class: 'steps tight' },
        step('01', 'Unzip it somewhere you\'ll keep it.', 'Chrome loads it from that folder.'),
        step('02', 'In Chrome, open chrome://extensions and turn on Developer mode.', ''),
        step('03', 'Click Load unpacked and choose the unzipped folder.', ''),
        step('04', 'Pin FlopsForge, open your notebook in Colab, and click the anvil.', ''))),
    h('span', { class: 'spacer' }),
    footLine(),
  ];
}

function loadingState() {
  return h('div', { class: 'empty' }, h('div', { class: 'spinner', role: 'status', 'aria-label': 'Reading' }), h('h2', {}, 'Reading your notebook…'), h('p', {}, 'This takes a second.'));
}

function errorState() {
  const kind = state.errorKind;
  const badge = h('span', { class: 'badge' }, icon('alert', 1.7));
  if (kind === 'file') {
    return h('div', { class: 'empty' }, badge, h('h2', {}, 'That file isn\'t a notebook'),
      h('p', {}, 'FlopsForge reads Jupyter notebooks (.ipynb). In Colab: File → Download → Download .ipynb.'),
      filePicker('Choose another file', 'btn'),
      state.mode === 'extension' ? h('button', { class: 'text-btn', onclick: backToColab }, 'Back to your Colab tab') : null);
  }
  if (kind === 'analyze') {
    return h('div', { class: 'empty' }, badge, h('h2', {}, 'Something went wrong reading this notebook'),
      h('p', {}, state.error || ''),
      state.mode === 'extension' ? h('button', { class: 'btn primary', onclick: () => refreshFromTab(true) }, 'Try again') : null,
      filePicker('Drop the .ipynb instead', 'btn'));
  }
  return h('div', { class: 'empty' }, badge, h('h2', {}, 'Couldn\'t read this notebook'),
    h('p', {}, 'Colab may still be loading it. Click into the notebook, then try again.'),
    h('button', { class: 'btn primary', onclick: () => refreshFromTab(true) }, 'Try again'),
    filePicker('Drop the .ipynb instead', 'btn'),
    state.error ? h('p', { class: 'small muted' }, state.error) : null);
}

function nothingFound() {
  return h('div', { class: 'empty' },
    h('span', { class: 'badge' }, icon('search', 1.7)),
    h('h2', {}, 'No model training found yet'),
    h('p', {}, 'FlopsForge looks for GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, cross_val_score and .fit() calls. Once your notebook has one, its cost shows up here.'));
}

function sourceBanner() {
  const what = [h('strong', {}, state.title), ', opened from a file'];
  return h('div', { class: 'notice banner' },
    h('p', {}, 'You\'re looking at ', what, ', not your notebook.'),
    h('button', { class: 'btn primary small', style: { alignSelf: 'flex-start', height: '36px' }, onclick: backToColab }, icon('back', 2), 'Back to your Colab tab'));
}

// ---------- home ----------
function homeView(r) {
  const ok = r.items.filter(i => i.est.ok);
  const done = ok.filter(ran);
  const executed = ok.filter(i => i.executed && !i.interrupted);
  const pending = ok.filter(i => !i.executed || i.interrupted);
  if (state.practice && ok.some(i => !state.revealed.has(i.id))) return guessHome(r, ok);
  const phase = !executed.length ? 'before' : pending.length ? 'still' : 'done';
  const out = [];
  if (!ok.length && r.needsData) {
    out.push(needsDataHero(r), dataCheckCard(r, 'hero'));
    out.push(sectionHead('Your searches'), rowsList(r, r.items, 'before'));
    out.push(footnotes(r));
    if (r.issues.length) out.push(issuesSection(r));
    return out;
  }
  out.push(hero(r, { ok, done, executed, pending, phase }));
  if (phase !== 'done' && ok.length) out.push(actionButtons(r, phase === 'still' ? pending : ok));
  out.push(calibrationBlock(r, phase));
  if (r.needsData || r.dataCheck) out.push(dataCheckCard(r, r.needsData ? 'urgent' : 'soft'));
  if (state.editingData && !r.needsData) out.push(dataCard(r, 'edit'));
  for (const it of r.items.filter(i => i.compare)) {
    out.push(sectionHead('Before vs. after'), compareCard(it));
  }
  out.push(runsEntry());
  const sorted = [...ok].sort((a, b) => b.seconds - a.seconds).concat(r.items.filter(i => !i.est.ok));
  if (phase === 'before') {
    out.push(sectionHead('Where the time goes'), timeStrip(ok), rowsList(r, sorted, phase));
  } else {
    out.push(sectionHead('Your searches'), legendRow(), rowsList(r, sorted, phase));
  }
  const checks = ok.filter(i => i.check);
  if (checks.length) out.push(accuracySection(r, checks, executed));
  out.push(footnotes(r));
  if (r.issues.length) out.push(issuesSection(r));
  if (state.showHow) out.push(howItWorks(r));
  return out;
}

function eyebrow(...rest) {
  return h('p', { class: 'eyebrow' }, dot('hot'), h('span', { class: 'name', title: state.title }, state.title || 'Notebook'), ...rest.flatMap(t => [h('span', { class: 'sep' }, '//'), t]));
}

function bigNumber(seconds, approx) {
  const [n, unit] = splitTime(seconds);
  return h('div', { class: 'big' }, approx ? h('span', { class: 'approx' }, '≈') : null, h('span', { class: 'n' }, n), h('span', { class: 'unit' }, unit));
}

function hero(r, { ok, done, executed, pending, phase }) {
  const cal = r.calibration;
  const calibrated = cal.sources.length > 0 || !!cal.speedCheck;
  let label;
  let seconds;
  let approx = true;
  let range = null;
  if (phase === 'before') {
    label = 'before you run';
    seconds = r.totals.seconds;
    range = [r.totals.low, r.totals.high];
  } else if (phase === 'still') {
    label = 'still to run';
    seconds = sum(pending, i => i.seconds);
    range = [sum(pending, i => i.low), sum(pending, i => i.high)];
  } else {
    label = 'everything has run';
    seconds = sum(executed, i => (ran(i) ? i.measured.seconds : i.seconds));
    approx = done.length < executed.length;
  }
  const parts = [eyebrow(label), bigNumber(seconds, approx)];
  if (range) {
    parts.push(h('div', { class: 'range-row' },
      h('span', { class: 'range' }, `Likely ${rangeText(range[0], range[1])}`),
      calibrated
        ? h('span', { class: 'chip fitted' }, dot('hot'), 'Fitted to your runtime')
        : h('span', { class: 'chip' }, dot('ring'), 'Rough guess')));
  }
  const lede = ledeText(r, ok, pending, phase, done, executed);
  if (lede) parts.push(h('p', { class: 'lede' }, rich(lede)));
  if (cal.sources.length && phase !== 'done') {
    parts.push(h('p', { class: 'note-line' }, rich(`Fitted from times your notebook printed: ${cal.sources.map(s => `\`${s.label}\` ${fmtSeconds(s.seconds)}`).join(', ')}.`)));
  }
  if (r.needsData && ok.length) {
    const n = r.items.filter(i => i.est.needsData).length;
    parts.push(h('p', { class: 'note-line' }, `Not counted yet: ${n} search${n === 1 ? '' : 'es'} with an unknown data size.`));
  }
  return h('section', { class: 'hero' }, parts);
}

function ledeText(r, ok, pending, phase, done, executed) {
  if (phase === 'done') {
    return done.length === executed.length
      ? `All ${executed.length} search${executed.length === 1 ? '' : 'es'} timed from your output.`
      : `${done.length} search${done.length === 1 ? '' : 'es'} timed from your output, ${executed.length - done.length} estimated.`;
  }
  const models = `Your notebook trains **${fmtInt(r.totals.fits)} models**.`;
  const pool = phase === 'still' ? pending : ok;
  const total = sum(pool, i => i.seconds) || 1;
  const top = pool.reduce((a, i) => (!a || i.seconds > a.seconds ? i : a), null);
  if (!top) return models;
  const name = `**${top.title.toLowerCase()} search**`;
  const share = top.seconds / total;
  if (phase === 'still' && top.interrupted) return `The ${name} was stopped early. Run in full, it takes about ${fmtSecondsCoarse(top.seconds)}.`;
  if (phase === 'still' && pool.length === 1) return `Only the ${name} is left to run.`;
  if (pool.length === 1) return models;
  const of = phase === 'still' ? 'what\'s left' : 'the wait';
  if (share >= 0.995) return `${models} Almost all of ${of} is the ${name}.`;
  if (share >= 0.5) return `${models} The ${name} is ${fmtPct(share)} of ${of}.`;
  const big = pool.filter(i => i.seconds / total >= 0.2).length;
  if (big >= 2) return `${models} No single search dominates: the time is split across ${big} searches.`;
  return `${models} The biggest is the ${name}, at ${fmtPct(share)}.`;
}

function actionButtons(r, pool) {
  const top = pool.reduce((a, i) => (!a || i.seconds > a.seconds ? i : a), null);
  if (!top) return null;
  const hasLevers = usefulLevers(top).length > 0;
  return h('div', { class: 'actions btn-row' },
    hasLevers
      ? h('button', { class: 'btn primary', onclick: () => go({ name: 'search', id: top.id, tab: 'faster' }) }, icon('bolt', 2), 'Make it faster')
      : h('span'),
    h('button', { class: 'btn', onclick: () => go({ name: 'search', id: top.id, tab: 'why' }) }, 'Why so slow?'));
}

function calibrationBlock(r, phase) {
  const cal = r.calibration;
  if (cal.sources.length) return null;
  if (cal.speedCheck) {
    const f = cal.speedCheck.factor;
    const guess = r.machine.speed;
    const how = f < guess * 0.9 ? 'faster than' : f > guess * 1.1 ? 'slower than' : 'about as fast as';
    return h('div', { class: 'checked' }, icon('check', 2.2),
      h('p', {}, rich(`Your speed check took **${cal.speedCheck.seconds.toFixed(2)} s**, so this runtime is ${how} FlopsForge's guess for ${profileName(state.machine)}. Just connected? Run it once more: the first run reads high.`)));
  }
  if (phase === 'done') return null;
  if (state.showCheck || cal.staleSpeedCheck) return speedCheckPanel(cal.staleSpeedCheck);
  return h('div', { class: 'check-row' }, icon('gauge', 1.6),
    h('p', {}, 'A 3-second check fits this to your runtime.'),
    h('button', { class: 'text-btn', onclick: () => { state.showCheck = true; render(); } }, 'See code'),
    h('button', { class: 'btn small', onclick: () => { copyText(SPEED_CHECK_SNIPPET, null); state.showCheck = true; flashCheckCopied(); } }, 'Copy check'));
}

function speedCheckPanel(stale) {
  return h('section', { class: 'card hot' },
    h('div', { class: 'card-head' }, icon('gauge', 1.7), h('h2', {}, 'Fit the estimate to your runtime')),
    h('p', {}, 'Paste this into a new cell near the top and run it. It trains a small forest for about 3 seconds and prints the time.'),
    stale ? h('div', { class: 'cmp-msg', style: { padding: '10px 12px', border: '1px solid var(--line2)', borderRadius: '8px', background: 'var(--fill)' } },
      dot('ring'), h('span', {}, `The speed check in cell ${stale.cellNumber} is from an older FlopsForge, so its time isn't used. Replace it with this one and run it again.`)) : null,
    h('pre', { class: 'code' }, SPEED_CHECK_SNIPPET),
    h('div', { class: 'btn-row' },
      h('button', { class: 'btn primary medium', onclick: e => { copyText(SPEED_CHECK_SNIPPET, e.currentTarget); } }, icon('copy', 2), h('span', { class: 'label' }, state.checkCopied ? 'Copied' : 'Copy cell')),
      h('button', { class: 'btn medium', 'aria-expanded': 'true', onclick: () => { state.showCheck = false; render(); } }, 'Hide code')),
    h('ul', { class: 'why', style: { paddingTop: '12px', borderTop: '1px solid var(--line)', fontSize: '13px' } },
      h('li', {}, h('strong', {}, 'Just connected?'), ' Run it twice. The first run after connecting reads high.'),
      h('li', {}, 'Colab\'s shared CPU drifts, so one check is about ±25%. Once a search prints its own time, FlopsForge uses that instead.')));
}

function sectionHead(title, aside) {
  return h('div', { class: 'section-head' }, h('h2', {}, title), aside ? h('span', { class: 'aside' }, aside) : null);
}

function legendRow() {
  return h('div', { class: 'legend' },
    h('span', {}, dot(), 'ran, time printed'),
    h('span', {}, dot('ring'), 'ran, no time'),
    h('span', {}, h('span', { style: { fontSize: '13px', color: 'var(--t2)' } }, '≈'), 'estimate'));
}

function timeStrip(ok) {
  const total = sum(ok, i => i.seconds) || 1;
  const sorted = [...ok].sort((a, b) => b.seconds - a.seconds);
  let unlabeled = 0;
  let unlabeledSeconds = 0;
  const segs = sorted.map(it => {
    const share = it.seconds / total;
    const grow = String(Math.max(it.seconds, total * 0.002));
    if (share >= 0.2) {
      return h('span', { class: `s label ${share >= 0.6 ? 'wide' : ''}`, style: { flexGrow: grow } },
        h('span', { class: 'sl' }, stripLabel(it, share)), h('span', { class: 'st' }, fmtSeconds(it.seconds)));
    }
    unlabeled++;
    unlabeledSeconds += it.seconds;
    return h('span', { class: 's', style: { flexGrow: grow }, title: `${it.varName || shortTitle(it)}: ${fmtSeconds(it.seconds)}` });
  });
  const labeledCount = sorted.length - unlabeled;
  return h('div', { class: 'strip-wrap' },
    h('div', { class: 'strip', role: 'img', 'aria-label': `Share of time: ${sorted.map(i => `${shortTitle(i)} ${fmtSeconds(i.seconds)}`).join(', ')}` }, segs),
    h('div', { class: 'axis' }, niceTicks(total).map(t => h('span', {}, t))),
    unlabeled && labeledCount ? h('p', { class: 'strip-note' }, `The other ${unlabeled}: ${fmtSecondsCoarse(unlabeledSeconds)} together`) : null);
}

function rowsList(r, items, phase) {
  const ok = items.filter(i => i.est.ok);
  const pool = phase === 'still' ? ok.filter(i => !i.executed || i.interrupted) : ok;
  const top = pool.reduce((a, i) => (!a || i.seconds > a.seconds ? i : a), null);
  const total = sum(ok, i => i.seconds) || 1;
  return h('div', { class: 'rows' }, items.map(it => {
    const right = [];
    if (!it.est.ok) {
      right.push(h('span', { class: 'time' }, '—'), h('span', { class: 'status' }, it.est.needsData ? 'time needs data size' : 'no estimate'));
    } else {
      const hot = top && it.id === top.id && phase !== 'done';
      if (ran(it) && phase !== 'before') {
        right.push(h('span', { class: 'time ran' }, fmtSeconds(it.measured.seconds)), h('span', { class: 'status' }, dot(), 'ran'));
      } else {
        const t = h('span', { class: `time ${hot ? 'hot' : ''}` }, `≈ ${fmtSeconds(it.seconds)}`);
        if (phase === 'before') t.append(h('span', { class: 'share' }, fmtPct(it.seconds / total)));
        right.push(t);
        if (it.interrupted) right.push(h('span', { class: 'status' }, dot('ring'), 'stopped early'));
        else if (it.executed && phase !== 'before') right.push(h('span', { class: 'status' }, dot('ring'), 'no time printed'));
        else if (!it.executed && phase === 'still') right.push(h('span', { class: 'status' }, 'not run yet'));
      }
      if (it.est.rough) right.push(h('span', { class: 'status' }, dot('ring'), `rough: ${rangeText(it.low, it.high)}`));
    }
    return h('button', { class: 'row', onclick: () => go({ name: 'search', id: it.id, tab: 'why' }) },
      h('span', { class: 'names' }, h('span', { class: 'name' }, shortTitle(it)), h('span', { class: 'sub' }, subLine(it))),
      h('span', { class: 'right' }, right),
      icon('chevron', 2));
  }));
}

function accuracySection(r, checks, executed) {
  const untimed = executed.filter(i => !i.measured).length;
  const pair = (a, b) => {
    const A = fmtSeconds(a);
    const B = fmtSeconds(b);
    const ua = A.split(' ').pop();
    const ub = B.split(' ').pop();
    return ua === ub ? `${A.slice(0, A.lastIndexOf(' '))} →` : `${A} →`;
  };
  return [
    sectionHead('How close were the estimates?'),
    h('div', { class: 'legend' }, h('span', {}, dot('hot'), 'within 25%'), h('span', {}, dot('ring'), 'more than 25% off')),
    h('div', { class: 'table' },
      h('div', { class: 'table-grid' },
        h('span', { class: 'th' }, 'Search'), h('span', { class: 'th r' }, 'Predicted → ran'), h('span', { class: 'th r' }, 'Off'),
        [...checks].sort((a, b) => b.check.measured - a.check.measured).map(it => {
          const close = Math.abs(it.check.error) <= 0.25;
          return [
            h('span', { class: 'td' }, h('span', { class: 'nm' }, shortTitle(it)), h('span', { class: 'sub' }, `${it.varName || kindLabel(it)} · from ${sourcesText(it, r)}`)),
            h('span', { class: 'td r' }, h('span', { class: 'p' }, pair(it.check.predicted, it.check.measured)), ' ', fmtSeconds(it.check.measured)),
            h('span', { class: 'td r' }, h('span', { class: 'off' }, dot(close ? 'hot' : 'ring'), `${it.check.error >= 0 ? '+' : '−'}${fmtPct(Math.abs(it.check.error))}`)),
          ];
        })),
      h('p', { class: 'table-foot' }, `"from" names the printed times each prediction was made from, never the search's own.${untimed ? ` ${untimed} more ran without printing a time.` : ''}`)),
  ];
}

function compareCard(it) {
  const c = it.compare;
  const b = c.base;
  const n = c.now;
  const max = Math.max(b.seconds, n.seconds) || 1;
  const scoringName = c.scoring ? c.scoring.replace(/^['"]|['"]$/g, '') : null;
  const scoreLabel = scoringName === 'r2' ? 'CV R²' : scoringName ? `CV ${scoringName}` : 'CV score';
  const fmtScore = s => (s == null ? '—' : s.toFixed(3));
  const row = (who, name, side, after) => [
    h('span', { class: 'who' }, h('span', { class: `w ${after ? 'after' : ''}` }, who), h('code', {}, name)),
    h('span', { class: 'track' }, h('span', { class: after ? 'after' : '', style: { width: `${Math.max(2, (side.seconds / max) * 100)}%` } })),
    h('span', { class: `v ${after ? 'after' : ''}` }, `${side.measured ? '' : '≈ '}${fmtSeconds(side.seconds)}`),
    h('span', { class: `v ${side.score == null ? 'none' : ''}` }, fmtScore(side.score)),
  ];
  const speed = b.seconds / n.seconds;
  const speedText = speed >= 1.05 ? `${speed.toFixed(1)}× faster` : speed <= 0.95 ? `${(1 / speed).toFixed(1)}× slower` : 'About the same time';
  const both = n.measured && b.measured;
  const msgs = [];
  let tail = both ? '' : ', so far';
  let question = null;
  if (b.score != null && n.score != null) {
    const d = n.score - b.score;
    tail += `, for ${Math.abs(d).toFixed(3)} ${d < 0 ? 'less' : 'more'} ${scoreLabel}.`;
    const saved = b.seconds - n.seconds;
    if (both && saved > 0) question = `Is that worth ${fmtSeconds(saved)} saved?`;
  } else {
    tail += b.score == null && n.score != null ? '. Accuracy can\'t be compared yet.' : '.';
  }
  if (!n.measured) msgs.push(h('div', { class: 'cmp-msg' }, dot('ring'), h('span', {}, 'This cell hasn\'t run yet. Run it to fill in its real time and best score.')));
  if (!b.measured) msgs.push(h('div', { class: 'cmp-msg' }, dot('ring'), h('span', {}, 'The original\'s time is an estimate: its cell has no printed time.')));
  if (b.score == null && b.measured) {
    const line = b.globalName ? `print(${b.globalName}.best_score_)` : null;
    msgs.push(h('div', { class: 'cmp-msg' }, dot('ring'), h('span', {}, line ? 'Your original didn\'t print its best score. Run this in a new cell to add it:' : 'Your original didn\'t print its best score. Print its best_score_ after it runs to compare accuracy.')));
    if (line) msgs.push(codeLine(line));
  } else if (n.score == null && n.measured) {
    const line = `print(${n.globalName || it.varName || 'this_search'}.best_score_)`;
    msgs.push(h('div', { class: 'cmp-msg' }, dot('ring'), h('span', {}, 'This search didn\'t print its best score. Run this in a new cell to add it:')), codeLine(line));
  }
  for (const cav of c.caveats) msgs.push(h('div', { class: 'cmp-msg' }, dot('ring'), h('span', {}, cav)));
  const complete = both && b.score != null && n.score != null && !c.caveats.length;
  return h('section', { class: `card ${complete ? 'hot' : ''}` },
    h('div', { class: 'cmp' },
      h('span'), h('span'), h('span', { class: 'h' }, 'Time'), h('span', { class: 'h' }, scoreLabel),
      row('Before', b.varName || 'original', b, false),
      row('After', it.varName || 'this one', n, true)),
    h('div', { class: 'cmp-foot' },
      h('p', { class: 'verdict' }, h('span', { class: 'accent' }, speedText), tail),
      question ? h('p', { class: 'q' }, question) : null,
      msgs));
}

function codeLine(text) {
  return h('div', { class: 'code-line' }, h('code', {}, text),
    h('button', { class: 'btn small', onclick: e => copyText(text, e.currentTarget) }, h('span', { class: 'label' }, 'Copy')));
}

function needsDataHero(r) {
  const n = r.items.length;
  return h('section', { class: 'hero' },
    eyebrow('one thing missing'),
    h('h1', { style: { marginTop: '14px', fontSize: '26px', lineHeight: '1.25', fontWeight: '300', letterSpacing: '-0.015em' } }, 'How big is your training data?'),
    h('p', { class: 'lede', style: { fontSize: '14.5px' } }, rich(`FlopsForge found **${n} search${n === 1 ? '' : 'es'}**, but your code doesn't show how many rows and columns ${n === 1 ? 'it trains' : 'they train'} on. Without that, there's no time.`)));
}

function dataCard(r, mode) {
  const known = r.items.filter(i => i.data.known);
  const first = known[0];
  const guess = r.dataGuess;
  const rowsIn = h('input', { type: 'number', min: '2', inputmode: 'numeric', placeholder: 'e.g. 20000', value: (state.data && state.data.rows) || (mode === 'edit' && first ? first.data.rows : '') || (guess && mode !== 'edit' ? guess.rows : '') || '' });
  const colsIn = h('input', { type: 'number', min: '1', inputmode: 'numeric', placeholder: 'e.g. 10', value: (state.data && state.data.cols) || (mode === 'edit' && first ? first.data.cols : '') || (guess && mode !== 'edit' ? guess.cols : '') || '' });
  const missing = r.items.filter(i => i.est.needsData);
  return h('form', {
    class: 'card hot',
    onsubmit: e => {
      e.preventDefault();
      const rows = Number(rowsIn.value);
      const cols = Number(colsIn.value);
      if (!(rows > 1 && cols > 0)) return;
      state.data = { rows: Math.round(rows), cols: Math.round(cols), force: mode === 'edit' };
      state.editingData = false;
      analyze();
      render();
    },
  },
  mode === 'urgent' ? h('h2', {}, `${missing.length} search${missing.length === 1 ? ' needs' : 'es need'} your data size`) : null,
  mode === 'edit' ? h('h2', {}, 'Training data size') : null,
  h('p', { class: 'small' }, 'The size of the X you pass to ', h('span', { class: 'inline-code' }, '.fit()'), ', usually ', h('span', { class: 'inline-code' }, 'X_train'), '.'),
  h('div', { class: 'form-grid' },
    h('label', { class: 'field' }, 'Rows', rowsIn),
    h('label', { class: 'field' }, 'Columns', colsIn)),
  h('div', { class: mode === 'edit' || state.data ? 'btn-row' : '' },
    h('button', { type: 'submit', class: 'btn primary full' }, mode === 'edit' ? 'Use these' : 'Estimate the time'),
    mode === 'edit' ? h('button', { type: 'button', class: 'btn full', onclick: () => { state.editingData = false; render(); } }, 'Cancel')
      : state.data ? h('button', { type: 'button', class: 'btn full', onclick: () => { state.data = null; analyze(); render(); } }, 'Reset') : null),
  mode === 'edit' ? null : h('div', { style: { paddingTop: '12px', borderTop: '1px solid var(--line)' } },
    h('p', { class: 'small' }, 'Or paste this in a new cell and run it. FlopsForge picks it up by itself.'),
    codeLine(`print(${shapeTarget(missing[0] || first)}.shape)`)));
}

// The data cell (engine/datacheck.js): when the code doesn't show how big the training data is, or how many
// of a one-hot encoded table's columns are 0/1 (cheap for trees), the student runs a cell that measures it.
// The rows-and-columns form stays under ⋯ → Training data size, and for code where no variable can be named.
function dataCheckCard(r, mode) {
  const dc = r.dataCheck;
  if (!dc) return dataCard(r, mode === 'soft' ? 'urgent' : mode);
  const names = dc.names.map(n => `\`${n}\``).join(' and ');
  const where = dc.afterCell ? `below cell ${dc.afterCell}` : 'below the cell that makes your training data';
  const missing = r.items.filter(i => i.est.needsData).length;
  const title = mode === 'soft' ? 'Count the 0/1 columns' : mode === 'hero' ? 'Run one cell to measure it' : `${missing} search${missing === 1 ? ' needs' : 'es need'} your data size`;
  const what = mode === 'soft'
    ? 'Your data was one-hot encoded, and trees split 0/1 columns much faster than others. This cell counts them, so the tree estimates can use that.'
    : `It prints how big ${names} ${dc.names.length === 1 ? 'is' : 'are'}, and FlopsForge reads it from your notebook.`;
  return h('section', { class: mode === 'soft' ? 'card' : 'card hot' },
    h('div', { class: 'card-head' }, icon('table', 1.7), h('h2', {}, title)),
    h('p', {}, rich(`Copy it, paste it **${where}**, and run it. ${what}`)),
    state.showDataCode ? h('pre', { class: 'code' }, dc.code) : null,
    h('div', { class: 'btn-row' },
      h('button', { class: 'btn primary medium', onclick: e => copyText(dc.code, e.currentTarget) }, icon('copy', 2), h('span', { class: 'label' }, 'Copy cell')),
      // Colab doesn't number cells, so take the student there
      dc.afterIndex != null && canJump() ? h('button', { class: 'btn medium', title: 'Show this cell in the notebook', onclick: () => scrollToCell(state.tabId, dc.afterIndex) }, icon('target', 1.8), `Show cell ${dc.afterCell}`) : null),
    h('button', { class: 'text-btn', style: { alignSelf: 'flex-start' }, 'aria-expanded': String(!!state.showDataCode), onclick: () => { state.showDataCode = !state.showDataCode; render(); } }, state.showDataCode ? 'Hide code' : 'See code'));
}

// The variable a search fits on, for a print(...shape) line. Only a plain name: the shape printed for an
// expression like X.iloc[:5000] lands on a new frame, not the one the fit used.
function shapeTarget(it) {
  const x = it && it.fitXText;
  return x && /^[A-Za-z_]\w*$/.test(x) ? x : 'X_train';
}

function footnotes(r) {
  const lines = [];
  if (r.items.some(i => i.est.ok && i.est.rough)) lines.push(h('p', {}, h('strong', {}, 'Rough'), ' means a model family FlopsForge hasn\'t timed in detail. Trust the order of magnitude more than the exact number.'));
  if (r.unfit.length) lines.push(h('p', {}, 'Defined but never fit, so not counted: ', r.unfit.map((u, i) => [i ? ', ' : '', h('span', { class: 'inline-code' }, u.varName || u.cls), u.cellNumber ? ` in cell ${u.cellNumber}` : '']), '.'));
  return lines.length ? h('div', { class: 'footnotes' }, lines) : null;
}

function issuesSection(r) {
  const cellNo = new Map(r.cells.map(c => [c.index, c.cellNumber]));
  const n = r.issues.length;
  return h('details', { class: 'issues' },
    h('summary', {}, `${n} line${n === 1 ? '' : 's'} FlopsForge couldn't follow`),
    h('ul', {}, r.issues.slice(0, 30).map(i => h('li', {},
      `${i.cell != null && cellNo.get(i.cell) ? `Cell ${cellNo.get(i.cell)} · ` : ''}${i.message}`,
      i.text ? h('code', {}, i.text) : null))));
}

function howItWorks(r) {
  return h('section', { id: 'how' },
    sectionHead('How these estimates work'),
    h('div', { class: 'how' },
      h('p', {}, rich('A search trains one model per **combination × fold**, plus one final refit on all training rows. FlopsForge reads your code to count those models and to work out how much data each one sees.')),
      h('p', {}, rich(`The time for each one comes from a model of how scikit-learn's algorithms scale with rows, columns and settings, timed on ${r.reference}. It is then scaled to your runtime.`)),
      h('p', {}, rich('When a search has already run and printed its time, FlopsForge learns your runtime\'s speed from it. Each estimate uses your **other** cells, never its own, so the accuracy check is fair.')),
      h('p', {}, 'Expect estimates within about 20% after calibration, and within a factor of about 1.5 before. Models marked rough are order-of-magnitude.'),
      h('p', {}, rich('**Private by design.** Everything runs in your browser. FlopsForge reads the notebook\'s code and printed output, and sends nothing anywhere.'))));
}

// ---------- guess first ----------
function guessHome(r, ok) {
  const byCell = [...ok].sort((a, b) => a.cell - b.cell);
  const unrevealed = byCell.filter(i => !state.revealed.has(i.id));
  const open = (state.guessOpen && unrevealed.find(i => i.id === state.guessOpen)) || (state.lastRevealed ? null : unrevealed[0]);
  const shown = state.lastRevealed ? findItem(state.lastRevealed) : null;
  const out = [
    h('section', { class: 'hero' },
      eyebrow('guess first'),
      h('div', { class: 'big hidden-num' }, h('span', { class: 'n' }, '?'), h('span', { class: 'unit' }, 'min')),
      h('p', { class: 'lede' }, rich(`Your notebook has **${ok.length} search${ok.length === 1 ? '' : 'es'}**. Guess each one before FlopsForge shows its numbers.`))),
    sectionHead('Your guesses', `${ok.length - unrevealed.length} of ${ok.length}`),
  ];
  if (shown) out.push(revealCard(shown, unrevealed));
  if (open) out.push(guessForm(open));
  out.push(h('div', { class: 'rows' }, byCell.filter(i => i !== open && i !== shown).map(it => {
    const revealed = state.revealed.has(it.id);
    return h('button', { class: 'row', onclick: () => { if (revealed) go({ name: 'search', id: it.id, tab: 'why' }); else { state.guessOpen = it.id; state.lastRevealed = null; render(); } } },
      h('span', { class: 'names' }, h('span', { class: 'name' }, shortTitle(it)), h('span', { class: 'sub' }, subLine(it))),
      h('span', { class: 'right' }, revealed ? h('span', { class: 'time' }, `≈ ${fmtSeconds(it.seconds)}`) : h('span', { class: 'guess-tag' }, 'Guess')),
      h('span'));
  })));
  return out;
}

function guessForm(it) {
  const g = state.guesses[it.id] || {};
  const fitsIn = h('input', { type: 'number', min: '1', inputmode: 'numeric', placeholder: '?', value: g.fits ?? '' });
  const minIn = h('input', { type: 'number', min: '0', step: 'any', inputmode: 'decimal', placeholder: '?', value: g.minutes ?? '' });
  return h('form', {
    class: 'card hot',
    onsubmit: e => {
      e.preventDefault();
      state.guesses[it.id] = { fits: Number(fitsIn.value) || null, minutes: Number(minIn.value) || null };
      state.revealed.add(it.id);
      state.lastRevealed = it.id;
      state.guessOpen = null;
      render();
    },
  },
  h('div', { style: { display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: '10px' } },
    h('span', { style: { fontSize: '15px', fontWeight: '500' } }, shortTitle(it)),
    h('span', { class: 'mono small muted' }, subLine(it))),
  h('p', {}, 'How many models will this search train, and how long will it take?'),
  h('div', { class: 'form-grid' }, h('label', { class: 'field' }, 'Models', fitsIn), h('label', { class: 'field' }, 'Minutes', minIn)),
  h('button', { type: 'submit', class: 'btn primary full' }, 'Reveal'));
}

function revealCard(it, unrevealed) {
  const g = state.guesses[it.id] || {};
  const est = it.est;
  const barRow = (label, guess, actual, fmt) => {
    const max = Math.max(guess || 0, actual) || 1;
    return h('div', { class: 'reveal-bar' },
      h('div', { class: 'top-line' }, h('span', {}, label), h('span', { class: 'vals' }, guess ? h('span', { class: 'g' }, `${fmt(guess)} → `) : null, h('span', { class: 'e' }, fmt(actual)))),
      h('div', { class: 'rb', style: { width: `${(actual / max) * 100}%` } }, guess ? h('span', { style: { width: `${(guess / actual) * 100}%` } }) : null));
  };
  const lines = [];
  if (g.fits) {
    const ratio = g.fits / est.totalFits;
    lines.push(Math.abs(ratio - 1) < 0.05 ? 'exactly the right number of models' : ratio < 1 ? `${(1 / ratio).toFixed(ratio < 0.5 ? 0 : 1)}× more models` : `${ratio.toFixed(1)}× fewer models`);
  }
  if (g.minutes) {
    const ratio = (g.minutes * 60) / it.seconds;
    lines.push(ratio > 0.67 && ratio < 1.5 ? 'about the time you guessed' : ratio < 1 ? `${(1 / ratio).toFixed(1)}× longer` : `${ratio.toFixed(1)}× shorter`);
  }
  const sentence = lines.length ? `${lines.join(' and ').replace(/^./, c => c.toUpperCase())}${lines.some(l => l.includes('×')) ? ' than you guessed.' : '.'}` : null;
  const next = unrevealed[0];
  const equation = est.kind === 'grid' && est.nCandidates && est.folds ? `${fmtInt(est.nCandidates)} mixes × ${est.folds} folds${est.refitFits ? ' + 1 refit' : ''} = ${fmtInt(est.totalFits)}.` : null;
  return h('section', { class: 'card hot' },
    h('p', { style: { fontSize: '11px', letterSpacing: '0.12em', textTransform: 'uppercase', color: 'var(--accent)' } }, `${shortTitle(it)} // the estimate`),
    h('div', { class: 'reveal-bars' },
      barRow('Models', g.fits, est.totalFits, v => fmtInt(v)),
      barRow('Time', g.minutes ? g.minutes * 60 : null, it.seconds, v => fmtSeconds(v))),
    h('div', { class: 'reveal-key' }, h('span', {}, h('i', { style: { background: 'var(--fg)', opacity: '0.85' } }), 'Your guess'), h('span', {}, h('i', { style: { background: 'var(--grad-bar)' } }), 'Estimate')),
    sentence ? h('p', { style: { color: 'var(--fg)', fontSize: '16px', paddingTop: '12px', borderTop: '1px solid var(--line)' } }, sentence) : null,
    equation ? h('p', {}, `Each mix is trained once per fold, plus one final refit: ${equation}`) : null,
    h('div', { class: 'btn-row' },
      h('button', { class: 'btn', onclick: () => go({ name: 'search', id: it.id, tab: 'why' }) }, `Why ${fmtInt(est.totalFits)}?`),
      next ? h('button', { class: 'btn primary', onclick: () => { state.lastRevealed = null; state.guessOpen = next.id; render(); } }, 'Next search', icon('arrow', 2.2))
        : h('button', { class: 'btn primary', onclick: togglePractice }, 'Show everything')));
}

// ---------- a search ----------
function usefulLevers(it) {
  return (it.levers || []).filter(l => l.saved > 0 && l.savedPct >= 0.02).sort((a, b) => b.saved - a.saved);
}

function searchView(it, r) {
  const parts = [detailHead(it, r)];
  if (!it.est.ok) {
    parts.push(h('div', { class: 'notice' }, icon('alert', 1.8), h('span', {}, it.est.needsData ? 'FlopsForge can\'t tell how much data this search trains on.' : it.est.reason)));
    if (it.est.needsData) parts.push(dataCheckCard(r, 'urgent'));
    return parts;
  }
  parts.push(dataLine(it));
  if (state.editingData) parts.push(dataCard(r, 'edit'));
  if (it.est.sparseOneHot) parts.push(sparseWarning());
  if (it.check) parts.push(checkCard(it, r));
  if (it.compare) parts.push(compareCard(it));
  if (it.comparedIn && it.comparedIn.length) {
    parts.push(h('div', { class: 'notice' }, icon('check', 2),
      h('span', {}, 'You tried a faster version: ', it.comparedIn.map((c, i) => [i ? ', ' : '', h('button', { class: 'text-btn', style: { fontSize: '13.5px' }, onclick: () => go({ name: 'search', id: c.id, tab: 'why' }) }, c.varName || `cell ${c.cellNumber}`)]), '. Its screen compares the two.')));
  }
  const levers = usefulLevers(it);
  const tab = levers.length && state.view.tab === 'faster' ? 'faster' : 'why';
  if (levers.length) {
    const tabBtn = (id, label) => h('button', { role: 'tab', 'aria-selected': String(tab === id), onclick: () => { state.view = { ...state.view, tab: id }; render(); } }, label);
    parts.push(h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Search details' }, tabBtn('why', 'Why it\'s slow'), tabBtn('faster', 'Make it faster')));
  }
  parts.push(...(tab === 'faster' ? fasterTab(it, levers) : whyTab(it, levers)));
  return parts;
}

function detailHead(it, r) {
  const parts = [h('p', { class: 'eyebrow' }, kindLabel(it), it.varName ? [h('span', { class: 'sep' }, '//'), h('span', { class: 'code' }, it.varName)] : null)];
  const title = h('h1', {}, shortTitle(it));
  if (!it.est.ok) {
    parts.push(h('div', { class: 'title-row' }, title));
    return h('section', { class: 'detail-head' }, parts);
  }
  const done = ran(it);
  const t = fmtSeconds(done ? it.measured.seconds : it.seconds);
  const n = t.slice(0, t.lastIndexOf(' '));
  const unit = t.slice(t.lastIndexOf(' ') + 1);
  parts.push(h('div', { class: 'title-row' }, title,
    h('span', { class: 'title-time' }, done ? null : h('span', { class: 'approx' }, '≈'), h('span', { class: 'n' }, n), h('span', { class: 'unit' }, unit))));
  if (done) parts.push(h('p', { class: 'status-line' }, dot(), 'Timed from your output.'));
  else if (it.interrupted) parts.push(h('p', { class: 'status-line' }, dot('ring'), `Stopped early. Estimate fitted from ${sourcesText(it, r)}.`));
  else if (it.executed) parts.push(h('p', { class: 'status-line' }, dot('ring'), 'Ran, but no time was printed.'));
  else if (it.est.sparseOneHot) parts.push(h('p', { class: 'status-line' }, `Anywhere from ${fmtSecondsCoarse(it.low)} to `, h('span', { class: 'warn' }, fmtSecondsCoarse(it.high))));
  else parts.push(h('p', { class: 'status-line' }, `Likely ${rangeText(it.low, it.high)}`, it.est.rough ? [' · ', dot('ring'), 'rough estimate'] : null));
  const f = it.est.facts || {};
  const share = r.totals.seconds ? it.seconds / r.totals.seconds : 0;
  parts.push(h('div', { class: 'stats' },
    h('div', {}, h('span', { class: 'k' }, 'Models'), h('span', { class: 'v' }, fmtInt(it.est.totalFits))),
    f.treesInCV ? h('div', {}, h('span', { class: 'k' }, 'Trees grown'), h('span', { class: 'v' }, fmtInt(f.treesInCV)))
      : h('div', {}, h('span', { class: 'k' }, 'Folds'), h('span', { class: 'v' }, it.est.folds ? String(it.est.folds) : '—')),
    h('div', {}, h('span', { class: 'k' }, 'Of the wait'), h('span', { class: 'v accent' }, fmtPct(share)))));
  return h('section', { class: 'detail-head' }, parts);
}

function dataLine(it) {
  return h('div', { class: 'data-line' },
    h('span', { class: 'what' }, 'Trains on ', h('strong', {}, `${fmtInt(it.data.rows)} rows × ${fmtInt(it.data.cols)} columns`), h('span', { class: 'from' }, `from ${it.data.source}`)),
    h('button', { class: 'btn small', onclick: () => { state.editingData = !state.editingData; render(); } }, state.editingData ? 'Close' : 'Change'));
}

function sparseWarning() {
  return h('section', { class: 'card hot-fill', role: 'alert' },
    h('div', { class: 'card-head' }, icon('alert', 1.8), h('h3', {}, 'Expect this to run much longer')),
    h('p', {}, rich('Your OneHotEncoder hands the trees a sparse matrix. Deep trees train **6–9× slower** on it, and shallow ones about 2×. The estimate doesn\'t include that.')),
    h('p', { class: 'small' }, 'To avoid it, add one argument to your ColumnTransformer:'),
    h('div', { class: 'code-line' }, h('code', {}, 'ColumnTransformer([...], ', h('span', { class: 'accent' }, 'sparse_threshold=0'), ')'),
      h('button', { class: 'btn small', onclick: e => copyText('sparse_threshold=0', e.currentTarget) }, h('span', { class: 'label' }, 'Copy'))),
    h('p', { class: 'small' }, 'Or use ', h('span', { class: 'inline-code' }, 'OneHotEncoder(sparse_output=False)'), '.'));
}

function checkCard(it, r) {
  const c = it.check;
  const close = Math.abs(c.error) <= 0.25;
  return h('section', { class: `card ${close ? 'hot' : ''}` },
    h('h3', {}, 'Estimate vs. what happened'),
    h('div', { class: 'check-grid' },
      h('div', {}, h('span', { class: 'k' }, 'Predicted'), h('span', { class: 'v' }, fmtSeconds(c.predicted))),
      h('div', {}, h('span', { class: 'k' }, 'Ran'), h('span', { class: 'v' }, fmtSeconds(c.measured))),
      h('div', {}, h('span', { class: 'k' }, 'Off by'), h('span', { class: 'v', style: { display: 'inline-flex', alignItems: 'center', gap: '6px' } }, dot(close ? 'hot' : 'ring'), `${c.error >= 0 ? '+' : '−'}${fmtPct(Math.abs(c.error))}`))),
    h('p', { class: 'small' }, `Predicted from ${sourcesText(it, r)}, never this search's own time.`));
}

function whyTab(it, levers) {
  const est = it.est;
  const out = [];
  const formula = (it.explain.formula || []).map(l => l.replace(/\bfits\b/g, 'models').replace(/\bfit\b/g, 'model'));
  const eq = (['grid', 'cv'].includes(est.kind) && est.nCandidates && est.folds)
    ? h('p', { class: 'equation' },
      est.kind === 'grid' ? [fmtInt(est.nCandidates), h('span', { class: 'op' }, ' × '), String(est.folds)] : String(est.folds),
      est.refitFits ? [h('span', { class: 'op' }, ' + '), '1'] : null,
      h('span', { class: 'op' }, ' = '), h('span', { class: 'res' }, fmtInt(est.totalFits)))
    : null;
  out.push(h('section', { class: 'block' },
    h('h2', {}, it.kind === 'fit' ? 'One model' : `Why ${fmtInt(est.totalFits)} models?`),
    formula.length ? h('ul', { class: 'formula' }, formula.map(l => h('li', {}, rich(l)))) : null,
    eq,
    fitPicture(it),
    it.verbose ? h('p', { class: 'small' }, `Your output confirms it: "Fitting ${it.verbose.folds} folds for each of ${it.verbose.candidates} candidates, totalling ${it.verbose.fits} fits."`) : null));

  const why = it.explain.why || [];
  const bd = (it.explain.breakdown || []).filter(b => {
    const shares = b.rows.map(x => x.share);
    return shares.length > 1 && Math.max(...shares) - Math.min(...shares) >= 0.05;
  });
  if (why.length || bd.length) {
    const tops = bd.map(b => ({ param: b.param, top: b.rows.reduce((a, x) => (x.share > a.share ? x : a), b.rows[0]) }));
    const open = state.allValues.has(it.id);
    out.push(h('section', { class: 'block' },
      h('h2', {}, 'What makes it slow'),
      why.length ? h('ul', { class: 'why' }, why.map(l => h('li', {}, rich(l)))) : null,
      tops.length ? h('div', { class: 'bars' }, tops.map(t => [
        h('span', { class: 'lab' }, `${t.param}=${t.top.label}`),
        h('span', { class: 'bar' }, h('span', { style: { width: `${Math.max(1, t.top.share * 100)}%` } })),
        h('span', { class: 'pct' }, fmtPct(t.top.share), ' ', h('small', {}, 'of time')),
      ])) : null,
      tops.length > 1 ? h('p', { class: 'small' }, 'These overlap: a model with both settings counts in both.') : null,
      bd.length ? h('div', { class: 'all-values' },
        h('div', { class: 'head' }, h('span', {}, 'Every value'),
          h('button', { class: 'btn small', 'aria-expanded': String(open), onclick: () => { if (open) state.allValues.delete(it.id); else state.allValues.add(it.id); render(); } }, open ? 'Hide' : 'Show')),
        open ? bd.map(b => {
          const max = Math.max(...b.rows.map(x => x.share));
          return h('div', { class: 'value-group' }, h('span', { class: 'param' }, b.param), b.rows.map(x => h('div', { class: 'value-row' },
            h('span', { class: 'v', title: x.label }, x.label),
            h('span', { class: 'bar' }, h('span', { class: x.share === max ? '' : 'cold', style: { width: `${Math.max(1, x.share * 100)}%` } })),
            h('span', { class: 'p' }, fmtPct(x.share)))));
        }) : null) : null));
  }
  const notes = (est.notes || []).filter(n => !/sparse matrix/.test(n));
  if (notes.length) out.push(h('section', { class: 'block' }, h('h2', {}, 'Notes'), h('ul', { class: 'why', style: { fontSize: '13px' } }, notes.map(n => h('li', {}, rich(n))))));
  if (levers.length) {
    out.push(h('div', { class: 'cta' }, h('button', { class: 'btn primary full', onclick: () => { state.view = { ...state.view, tab: 'faster' }; render(); root.scrollTop = 0; } },
      `See ${levers.length} way${levers.length === 1 ? '' : 's'} to make it faster`, icon('arrow', 2.2))));
  }
  return out;
}

// One tile per combination, one stripe per fold, shaded by estimated cost; laid out by the first two settings
// when they fit the panel, otherwise wrapped.
function fitPicture(it) {
  const e = it.est;
  const cands = e.candidates || [];
  if (!['grid', 'cv'].includes(e.kind) || !cands.length || cands.length !== e.nCandidates || !(e.folds >= 1) || e.folds > 20) return null;
  const totals = cands.map(c => c.total);
  const lo = Math.min(...totals);
  const hi = Math.max(...totals);
  const shade = v => `color-mix(in srgb, var(--tile-hot) ${hi > lo ? Math.round(14 + 86 * ((v - lo) / (hi - lo)) ** 0.75) : 60}%, var(--tile-base))`;
  const tile = c => h('span', { class: 'tile', title: `${paramsText(c.params) || 'this combination'}: about ${fmtSeconds((c.fit / e.folds) * it.factor)} per model` },
    Array.from({ length: e.folds }, () => h('i', { style: { background: shade(c.total) } })));
  const key = v => JSON.stringify(v);
  const keys = Object.keys(cands[0].params || {});
  const sameKeys = cands.every(c => Object.keys(c.params || {}).join('|') === keys.join('|'));
  const uniq = k => [...new Map(cands.map(c => [key(c.params[k]), c.params[k]])).values()];
  const parts = [];
  let laidOut = false;
  if (sameKeys && keys.length >= 2) {
    const rowVals = uniq(keys[0]);
    const groupVals = uniq(keys[1]);
    const per = cands.length / (rowVals.length * groupVals.length);
    const groupW = per * 14 + (per - 1) * 2;
    const width = 38 + groupVals.length * groupW + (groupVals.length - 1) * 5;
    if (Number.isInteger(per) && rowVals.length <= 12 && width <= 360) {
      laidOut = true;
      parts.push(h('div', { class: 'fit-row' }, h('span', { class: 'rl axis-name', title: keys[0] }, shortParam(keys[0]))));
      for (const rv of rowVals) {
        parts.push(h('div', { class: 'fit-row' },
          h('span', { class: 'rl', title: `${shortParam(keys[0])}=${pyValue(rv)}` }, pyValue(rv)),
          h('div', { class: 'fit-groups' }, groupVals.map(gv => h('span', { class: 'fit-group' },
            cands.filter(c => key(c.params[keys[0]]) === key(rv) && key(c.params[keys[1]]) === key(gv)).map(tile))))));
      }
      parts.push(h('div', { class: 'fit-row' }, h('span', { class: 'rl' }),
        h('div', { class: 'group-labels' }, groupVals.map(gv => h('span', { style: { width: `${groupW}px` }, title: pyValue(gv) }, pyValue(gv))))));
      const rest = keys.slice(2).map(shortParam);
      parts.push(h('div', { class: 'fit-row' }, h('span', { class: 'rl' }),
        h('span', { class: 'fit-caption' }, `${shortParam(keys[1])}${per > 1 ? ` · ${per} ${rest.length === 1 ? `${rest[0]} values` : 'mixes'} each` : ''}`)));
    }
  } else if (sameKeys && keys.length === 1 && cands.length <= 16) {
    laidOut = true;
    parts.push(h('div', { class: 'fit-row' }, h('span', { class: 'rl axis-name' }, shortParam(keys[0])), h('div', { class: 'fit-groups' }, cands.map(c => h('span', { class: 'fit-group' }, tile(c))))));
    parts.push(h('div', { class: 'fit-row' }, h('span', { class: 'rl' }), h('div', { class: 'group-labels' }, cands.map(c => h('span', { style: { width: '14px' } }, pyValue(c.params[keys[0]]))))));
  }
  if (!laidOut) parts.push(h('div', { class: 'fit-flat' }, cands.slice(0, 120).map(tile)));
  if (e.refitFits) {
    parts.push(h('div', { class: 'fit-row', style: { marginTop: '6px' } }, laidOut ? h('span', { class: 'rl' }) : null,
      h('span', { class: 'tile refit' }), h('span', { class: 'fit-caption', style: { fontSize: '12.5px', color: 'var(--t2)' } }, `+ the winner, retrained on all ${fmtInt(it.data.rows)} rows`)));
  }
  return [
    h('div', { class: 'fitgrid', role: 'img', 'aria-label': `${e.nCandidates} combinations, each trained ${e.folds} times${e.refitFits ? ', plus 1 refit' : ''}; brighter tiles are slower` }, parts),
    h('p', { class: 'small' }, `Each tile is one mix, each stripe one fold. Brighter means slower.${cands.length > 120 && !laidOut ? ` ${fmtInt(cands.length - 120)} more not drawn.` : ''}`),
  ];
}

function riskInfo(l) {
  if (l.risk === 'none') return { kind: 'hot', text: 'Same results' };
  if (l.risk === 'low') return { kind: 'hot', text: 'Low risk' };
  return { kind: 'ring', text: 'Check accuracy' };
}

function fasterTab(it, levers) {
  const base = levers[0].seconds + levers[0].saved;
  const evidence = levers.filter(l => l.evidence);
  const openId = state.openLever.has(it.id) ? state.openLever.get(it.id) : (evidence.length ? null : levers[0].id);
  const out = [h('p', { style: { padding: '18px 20px 12px', fontSize: '14px', color: 'var(--t2)' } }, `Each option replaces the ${fmtSeconds(base)} run. Biggest saving first.`)];
  if (evidence.length) {
    out.push(h('p', { class: 'kicker hot', style: { paddingTop: '4px' } }, 'Based on your notebook'));
    evidence.forEach(l => out.push(leverCard(it, l, base, true)));
    out.push(h('p', { class: 'kicker' }, 'All options', h('span', { style: { color: 'var(--t4)' } }, ' // '), 'biggest saving first'));
  }
  out.push(h('div', { class: 'options' }, levers.map(l => (l.id === openId && !l.evidence ? leverCard(it, l, base, false) : leverRow(it, l)))));
  out.push(h('div', { class: 'judge' }, h('p', { class: 'k' }, 'How to judge a change'),
    h('p', {}, 'Run the faster version. FlopsForge then puts its time and best CV score next to the original\'s, so you can see what you traded.')));
  return out;
}

function leverRow(it, l) {
  const risk = riskInfo(l);
  return h('button', { class: `option ${l.evidence ? 'evidence' : ''}`, onclick: () => { state.openLever.set(it.id, l.id); render(); } },
    h('span', {}, h('span', { class: 't' }, l.title), h('span', { class: 'risk', style: { display: 'flex' } }, dot(risk.kind), risk.text, l.evidence ? ' · from your notebook' : '')),
    h('span', { class: 'save' }, h('span', { class: 'a' }, `saves ${fmtSeconds(l.saved)}`), h('span', { class: 'b' }, `→ ${fmtSeconds(l.seconds)} · ${fmtPct(l.savedPct)}`)));
}

function leverCard(it, l, base, highlight) {
  const risk = riskInfo(l);
  return h('section', { class: `card ${highlight ? 'hot-fill' : 'hot option-open'}` },
    h('div', { class: 'option-top' },
      h('h3', {}, l.title),
      h('span', { class: 'saves' }, h('span', { class: 'k' }, 'saves'), h('span', { class: 'v' }, fmtSeconds(l.saved)))),
    h('p', { class: 'small', style: { fontVariantNumeric: 'tabular-nums' } }, `${fmtSeconds(base)} → ${fmtSeconds(l.seconds)} · ${fmtPct(l.savedPct)} less`),
    h('div', { class: 'chips' }, h('span', { class: 'chip' }, dot(risk.kind), risk.text)),
    h('p', {}, rich(l.how)),
    l.accuracy ? h('p', { class: 'small' }, l.accuracy) : null,
    h('pre', { class: 'code' }, l.code),
    h('div', { class: 'with-copy' },
      h('button', { class: 'btn primary medium', onclick: e => copyText(l.code, e.currentTarget) }, icon('copy', 2), h('span', { class: 'label' }, 'Copy cell')),
      h('span', {}, 'Paste it at the end of your notebook. Your original stays, so you can compare.')));
}

// ---------- your runs ----------
function runsEntry() {
  if (!recordable()) return null;
  const runs = nbRuns();
  if (!runs.length) return null;
  const acc = accuracyRows(runs);
  const pairs = groupRuns(runs).filter(g => g.runs.length >= 2).length;
  const sub = [
    acc.length ? `estimates ${fmtPct(median(acc.map(a => Math.abs(a.err))))} off` : null,
    pairs ? `${pairs} before vs. after` : null,
  ].filter(Boolean).join(' · ') || 'estimate vs. real time';
  return [
    sectionHead('Your runs', `${runs.length} saved`),
    h('div', { class: 'rows' }, h('button', { class: 'row', onclick: () => go({ name: 'history' }) },
      h('span', { class: 'names' }, h('span', { class: 'name' }, 'How close, and what changed'), h('span', { class: 'sub' }, sub)),
      h('span', { class: 'right' }, h('span', { class: 'time hot' }, icon('chart', 1.8))),
      icon('chevron', 2))),
  ];
}

function historyView() {
  const runs = nbRuns();
  const parts = [h('section', { class: 'detail-head' },
    h('p', { class: 'eyebrow' }, 'Your runs', h('span', { class: 'sep' }, '//'), h('span', { class: 'name', title: state.title }, state.title || 'Notebook')),
    h('div', { class: 'title-row' }, h('h1', {}, 'How did it go?')),
    h('p', { class: 'status-line' }, `${runs.length} run${runs.length === 1 ? '' : 's'} saved in this browser`))];
  if (!runs.length) {
    parts.push(h('div', { class: 'notice' }, icon('info', 1.8), h('span', {}, 'Nothing saved yet. Run a search that prints its time. FlopsForge keeps the estimate it showed you and the real time.')));
  }
  const acc = accuracyRows(runs);
  if (acc.length) parts.push(sectionHead('Estimate vs. real'), accuracyStats(acc), estimateChart(acc));
  else if (runs.length) {
    parts.push(sectionHead('Estimate vs. real'), h('div', { class: 'notice' }, icon('info', 1.8), h('span', {}, 'None of your runs printed a time yet. Print the time a search takes to see how close the estimate was.')));
  }
  const groups = groupRuns(runs).filter(g => g.runs.length >= 2);
  parts.push(sectionHead('Before vs. after'));
  if (groups.length) groups.forEach(g => parts.push(versionsCard(g)));
  else parts.push(h('div', { class: 'notice' }, icon('bolt', 1.8), h('span', {}, 'Try a change from Make it faster and run it. Its time and score show up here next to your first run.')));
  parts.push(sharingCard(runs));
  return parts;
}

function accuracyStats(acc) {
  const miss = median(acc.map(a => Math.abs(a.err)));
  const close = acc.filter(a => Math.abs(a.err) <= 0.25).length;
  return h('div', { style: { padding: '0 20px' } },
    h('div', { class: 'stats two', style: { marginTop: '0' } },
      h('div', {}, h('span', { class: 'k' }, 'Typical miss'), h('span', { class: 'v big-v' }, fmtPct(miss))),
      h('div', {}, h('span', { class: 'k' }, 'Within 25%'), h('span', { class: 'v big-v' }, `${close} of ${acc.length}`))));
}

function missText(err) {
  if (Math.abs(err) < 0.005) return 'spot on';
  return `${fmtPct(Math.abs(err))} ${err > 0 ? 'over' : 'under'}`;
}

function barLine(label, seconds, max, cls, prefix) {
  return h('div', { class: 'eb-bar' },
    h('span', { class: 'lbl' }, label),
    h('span', { class: 'track' }, h('span', { class: cls, style: { width: `${Math.max(2, (seconds / max) * 100)}%` } })),
    h('span', { class: 'v' }, `${prefix}${fmtSeconds(seconds)}`));
}

function estimateChart(acc) {
  const rows = [...acc].reverse().slice(0, 8);
  const anyAfter = rows.some(a => !a.shown);
  return h('div', { class: 'eb-list' },
    h('div', { class: 'legend', style: { padding: '12px 0 8px' } },
      h('span', {}, h('span', { class: 'sw est' }), 'Estimate before it ran'),
      h('span', {}, h('span', { class: 'sw real' }), 'Real time')),
    rows.map(a => {
      const max = Math.max(a.est, a.real) || 1;
      const r = a.run;
      return h('div', { class: 'eb' },
        h('div', { class: 'eb-head' },
          h('span', { class: 'nm' }, r.model, r._var ? h('code', {}, r._var) : null),
          h('span', { class: 'off' }, dot(Math.abs(a.err) <= 0.25 ? 'hot' : 'ring'), missText(a.err))),
        barLine(a.shown ? 'Estimate' : 'Estimate*', a.est, max, 'est', '≈ '),
        barLine('Real', a.real, max, 'real', ''));
    }),
    h('p', { class: 'table-foot' }, anyAfter
      ? '* Opened after it ran: this estimate comes from your other cells\' times, not one you saw before running. ● within 25%, ○ more than 25% off.'
      : '● within 25%, ○ more than 25% off.'));
}

function versionsCard(g) {
  const all = g.runs;
  const runs = all.slice(-5);
  const first = all[0];
  const last = all[all.length - 1];
  const timeOf = r => (Number.isFinite(r.real_s) ? r.real_s : Number.isFinite(r.cell_s) ? r.cell_s : null);
  const max = Math.max(...runs.map(r => timeOf(r) || 0)) || 1;
  const scoring = last.scoring || first.scoring;
  const scoreLabel = scoring === 'r2' ? 'CV R²' : scoring ? `CV ${scoring}` : 'CV score';
  const fmtScore = s => (Number.isFinite(s) ? s.toFixed(3) : '—');
  const rows = runs.map(r => {
    const n = all.indexOf(r) + 1;
    const latest = r === last;
    const t = timeOf(r);
    return h('div', { class: 'vr' },
      h('div', { class: 'vr-head' },
        h('span', { class: `who ${latest ? 'latest' : ''}` }, n === 1 ? 'First' : latest ? 'Latest' : `Run ${n}`),
        h('span', { class: 'what', title: r.changes }, n === 1 ? (r._var || r.search_type) : r.changes),
        h('span', { class: `t ${latest ? 'latest' : ''}` }, t == null ? '—' : fmtSeconds(t)),
        h('span', { class: 'sc' }, fmtScore(r.best_score))),
      h('span', { class: 'track' }, h('span', { class: latest ? 'latest' : '', style: { width: `${t == null ? 0 : Math.max(2, (t / max) * 100)}%` } })));
  });
  const t0 = timeOf(first);
  const t1 = timeOf(last);
  let verdict = null;
  let question = null;
  if (t0 && t1) {
    const speed = t0 / t1;
    const speedText = speed >= 1.05 ? `${speed.toFixed(1)}× faster` : speed <= 0.95 ? `${(1 / speed).toFixed(1)}× slower` : 'About the same time';
    let tail = '.';
    if (Number.isFinite(first.best_score) && Number.isFinite(last.best_score)) {
      const d = last.best_score - first.best_score;
      tail = Math.abs(d) < 0.0005 ? `, same ${scoreLabel}.` : `, ${Math.abs(d).toFixed(3)} ${d < 0 ? 'lower' : 'higher'} ${scoreLabel}.`;
      if (t0 > t1 && d < 0) question = `Is that worth ${fmtSeconds(t0 - t1)} saved?`;
    } else {
      tail = '. Print best_score_ in both runs to compare accuracy.';
    }
    verdict = h('p', { class: 'verdict' }, 'Latest vs. first: ', h('span', { class: 'accent' }, speedText), tail);
  }
  return h('section', { class: 'card' },
    h('div', { class: 'vr-top' }, h('h3', {}, first.model), h('span', { class: 'vr-cols' }, h('span', {}, 'Time'), h('span', {}, scoreLabel))),
    h('div', { class: 'vr-list' }, rows),
    verdict ? h('div', { class: 'cmp-foot' }, verdict, question ? h('p', { class: 'q' }, question) : null) : null,
    all.length > runs.length ? h('p', { class: 'small' }, `Showing the last ${runs.length} of ${all.length} runs. The CSV has them all.`) : null);
}

function sharingCard(runs) {
  const s = runLog.stats();
  const seg = (label, value) => h('button', {
    'aria-pressed': String(runLog.consent === value),
    onclick: async () => { await runLog.setConsent(value); render(); },
  }, label);
  let status = 'Off: nothing is sent.';
  if (runLog.consent) status = s.waiting ? `${s.sent} sent, ${s.waiting} waiting${s.lastError ? ' (will retry)' : ''}` : `On: ${s.sent} sent`;
  return h('section', { class: 'card', style: { marginTop: '24px' } },
    h('div', { class: 'card-head' }, icon('lock', 1.7), h('h2', {}, 'Your data')),
    runLog.canUpload ? h('div', { class: 'share-row' },
      h('span', {}, h('span', { class: 'title' }, 'Share run numbers'), h('span', { class: 'sub' }, status)),
      h('div', { class: 'seg-control two' }, seg('On', true), seg('Off', false))) : null,
    h('button', { class: 'btn medium', disabled: !runs.length, onclick: () => downloadRuns(runs) }, icon('download', 2), 'Download my runs (.csv)'),
    h('p', { class: 'small' }, runLog.canUpload
      ? 'Saved in this browser. Shared as one row for you that updates as you run: numbers and model settings only, never your code, variable names, notebook text or who you are.'
      : 'Saved in this browser only. Nothing is sent.'),
    runLog.canUpload && runLog.installId ? h('p', { class: 'small' }, 'Your sharing ID: ', h('code', {}, String(runLog.installId).slice(0, 8)), '. Quote it to have your shared runs deleted.') : null);
}

function downloadRuns(runs) {
  const blob = new Blob([toCSV(runs)], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const name = `flopsforge-runs-${(state.title || 'notebook').replace(/[^\w-]+/g, '_').slice(0, 40)}.csv`;
  const a = h('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ---------- start ----------
async function start() {
  document.body.classList.toggle('web', state.mode === 'web');
  const saved = await store.get();
  if (saved.machine && PROFILES[saved.machine]) state.machine = saved.machine;
  state.practice = !!saved.practice;
  if (saved.theme === 'light' || saved.theme === 'dark') state.theme = saved.theme;
  const params = new URLSearchParams(location.search);
  if (params.get('theme') === 'light' || params.get('theme') === 'dark') state.theme = params.get('theme');
  applyTheme();
  root.addEventListener('scroll', markScrolled, { passive: true });
  document.addEventListener('click', () => { if (state.menu) { state.menu = null; render(); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && state.menu) { state.menu = null; render(); } });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (!state.theme) render(); });
  // used by automated tests and the store-image script to load a notebook without a file dialog;
  // source 'preview' shows it as if it came from Colab (no file banner) without polling the tab
  globalThis.__flopsforge = { load: (nb, title = 'Notebook', source = 'file') => useNotebook(nb, title, source), state, render, go, runLog };
  runLog.onChange = () => { if (state.view.name === 'history') render(); };
  await runLog.ready;
  render();
  runLog.flush(true);
  setInterval(() => runLog.flush(false), POLL_MS * 10);
  if (state.mode === 'extension') {
    await refreshFromTab(true);
    setInterval(() => { if (document.visibilityState === 'visible') refreshFromTab(false); }, POLL_MS);
    chrome.tabs.onActivated.addListener(() => refreshFromTab(true));
    chrome.tabs.onUpdated.addListener((tabId, info) => { if (tabId === state.tabId && (info.status === 'complete' || info.url)) refreshFromTab(true); });
  }
}

start();
