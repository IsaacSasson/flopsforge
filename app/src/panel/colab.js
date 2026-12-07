// Bridge to the Colab tab. Functions passed to chrome.scripting.executeScript run inside the page and
// must be self-contained. They read only notebook cells and the page title.

export const COLAB_URL = /^https:\/\/colab\.research\.google\.com\//;

export function inExtension() {
  return typeof chrome !== 'undefined' && !!(chrome.runtime && chrome.runtime.id && chrome.scripting);
}

export async function activeTab() {
  // ?tab=colab (used by automated tests, where the panel is opened as its own tab) targets any Colab tab
  if (new URLSearchParams(location.search).get('tab') === 'colab') {
    const [colabTab] = await chrome.tabs.query({ url: 'https://colab.research.google.com/*' });
    return colabTab || null;
  }
  const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  return tab || null;
}

// Runs in the page (MAIN world). Prefers Colab's own notebook model, which has exact source and outputs;
// falls back to reading the page if Colab's internals change.
function readNotebookInPage() {
  const MAX_TEXT = 20000;
  const clip = t => {
    const s = Array.isArray(t) ? t.join('') : String(t ?? '');
    return s.length > MAX_TEXT ? s.slice(0, MAX_TEXT) : s;
  };
  const slim = o => {
    const out = { output_type: o.output_type };
    if (o.name) out.name = o.name;
    if (o.text !== undefined) out.text = clip(o.text);
    if (o.data && o.data['text/plain'] !== undefined) out.data = { 'text/plain': clip(o.data['text/plain']) };
    if (o.ename) { out.ename = o.ename; out.evalue = String(o.evalue || '').slice(0, 500); }
    return out;
  };
  const title = document.title.replace(/\s*-\s*Colab(oratory)?\s*$/i, '');
  try {
    const view = window.colab && window.colab.global && window.colab.global.notebook;
    const cells = view && view.cells;
    if (Array.isArray(cells) && cells.length && cells[0].model && typeof cells[0].model.toJson === 'function') {
      const json = cells.map(c => {
        const j = c.model.toJson();
        // Colab's own wall time for the cell's last run; only the number is read (executionInfo also names the user)
        const info = j.metadata && j.metadata.executionInfo;
        return {
          cell_type: j.cell_type,
          source: j.cell_type === 'code' ? (Array.isArray(j.source) ? j.source.join('') : String(j.source || '')) : '',
          execution_count: j.execution_count ?? null,
          outputs: j.cell_type === 'code' ? (j.outputs || []).map(slim) : [],
          elapsed_ms: info && typeof info.elapsed === 'number' ? info.elapsed : null,
        };
      });
      return { ok: true, via: 'model', title, notebook: { cells: json } };
    }
  } catch (e) {
    // fall through to the page text
  }
  try {
    const els = [...document.querySelectorAll('.cell')];
    if (!els.length) return { ok: false, error: 'No notebook cells were found on this page yet.' };
    const json = els.map(el => {
      if (!el.classList.contains('code')) return { cell_type: 'markdown', source: '', outputs: [] };
      const lazy = el.querySelector('.lazy-editor');
      const lines = el.querySelector('.monaco-editor .view-lines');
      const source = ((lazy && lazy.innerText) || (lines && lines.innerText) || '').replace(/ /g, ' ');
      const out = el.querySelector('.output');
      const text = out ? clip(out.innerText) : '';
      return { cell_type: 'code', source, execution_count: text ? 1 : null, outputs: text ? [{ output_type: 'stream', name: 'stdout', text }] : [] };
    });
    return { ok: true, via: 'page', title, notebook: { cells: json } };
  } catch (e) {
    return { ok: false, error: String(e && e.message ? e.message : e) };
  }
}

function scrollToCellInPage(index) {
  const view = window.colab && window.colab.global && window.colab.global.notebook;
  const el = (view && view.cells && view.cells[index] && view.cells[index].element_) || document.querySelectorAll('.cell')[index];
  if (!el) return false;
  // instant jump: smooth scrolling stalls when the tab isn't painting, and it respects reduced motion
  el.scrollIntoView({ block: 'center' });
  try { el.animate([{ outline: '3px solid #f59e0b' }, { outline: '3px solid transparent' }], { duration: 1600 }); } catch (e) { /* cosmetic */ }
  return true;
}

export async function readColab(tabId) {
  const [res] = await chrome.scripting.executeScript({ target: { tabId }, world: 'MAIN', func: readNotebookInPage });
  return res ? res.result : { ok: false, error: 'The page did not answer.' };
}

export async function scrollToCell(tabId, index) {
  try {
    await chrome.scripting.executeScript({ target: { tabId }, world: 'MAIN', func: scrollToCellInPage, args: [index] });
  } catch {
    // tab closed or navigated
  }
}

// cheap fingerprint to skip re-analysis when nothing changed
export function fingerprint(nb) {
  let h = 2166136261;
  const s = JSON.stringify(nb.cells.map(c => [c.source, c.execution_count, (c.outputs || []).length, (c.outputs || []).map(o => (o.text || (o.data && o.data['text/plain']) || '').length)]));
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(16) + ':' + s.length;
}
