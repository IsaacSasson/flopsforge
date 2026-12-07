// Display helpers shared by the engine's explanations and the panel.

export function fmtSeconds(s) {
  if (s == null || !Number.isFinite(s)) return '?';
  if (s < 1) return `${s < 0.1 ? s.toFixed(2) : s.toFixed(1)} s`;
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  if (s < 3600) {
    const m = s / 60;
    const shown = m < 30 ? m.toFixed(1).replace(/\.0$/, '') : String(Math.round(m));
    return `${shown} min`;
  }
  const h = Math.floor(s / 3600);
  const m = Math.round((s - h * 3600) / 60);
  return m ? `${h} h ${m} min` : `${h} h`;
}

// Rounder version for headlines and ranges: whole minutes from 10 minutes up
export function fmtSecondsCoarse(s) {
  if (s == null || !Number.isFinite(s)) return '?';
  if (s >= 600 && s < 3600) return `${Math.round(s / 60)} min`;
  if (s >= 60 && s < 600) return `${(s / 60).toFixed(1).replace(/\.0$/, '')} min`;
  return fmtSeconds(s);
}

// "9–15 min" style range with a shared unit when possible
export function fmtRange(lo, hi) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return '';
  const a = fmtSecondsCoarse(lo);
  const b = fmtSecondsCoarse(hi);
  const ua = a.split(' ').slice(1).join(' ');
  const ub = b.split(' ').slice(1).join(' ');
  if (ua === ub && !a.includes('h')) return `${a.split(' ')[0]}–${b}`;
  return `${a} – ${b}`;
}

export function fmtInt(n) {
  return Number.isFinite(n) ? Math.round(n).toLocaleString('en-US') : '?';
}

export function fmtPct(x, digits = 0) {
  if (!Number.isFinite(x)) return '?';
  const v = x * 100;
  if (v > 0 && v < 1 && digits === 0) return '<1%';
  return `${v.toFixed(digits)}%`;
}

// Python-style repr for grid values
export function pyValue(v) {
  if (v === null || v === undefined) return 'None';
  if (v === true) return 'True';
  if (v === false) return 'False';
  if (typeof v === 'string') return `'${v.replace(/'/g, "\\'")}'`;
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return String(v);
    const s = String(v);
    if (/e-/.test(s)) return s.replace(/e-(\d)$/, 'e-0$1');
    return s;
  }
  if (Array.isArray(v)) return `[${v.map(pyValue).join(', ')}]`;
  if (typeof v === 'object' && v.t === 'estimator') return `${v.cls}()`;
  if (typeof v === 'object' && v.t === 'dist') return `${v.name}(${(v.args || []).map(pyValue).join(', ')})`;
  return String(v);
}

export function paramsText(params) {
  if (!params) return '';
  return Object.entries(params).map(([k, v]) => `${k.replace(/^[^_]+__/, '')}=${pyValue(v)}`).join(', ');
}
