// The probability track: one stem per candidate residue along the protein, thresholds as dashed
// lines, and below the axis the sites UniProt knows and the structure's pLDDT. Colours come from CSS
// classes (r-S / r-T / r-Y), so the theme can change without redrawing.

import {$, clear, debounceFrame, fmt, h, hideTooltip, s, showTooltip} from './util.js';

const PLOT_TOP = 12, PLOT_HEIGHT = 150, AXIS_HEIGHT = 22, LANE_HEIGHT = 14, PAD = 10, LEFT = 54;
const TICK_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000];
const PLDDT_CLASSES = [[90, 'very-high'], [70, 'high'], [50, 'low'], [-Infinity, 'very-low']];
const EVIDENCE = {experimental: 'experimental', 'large-scale': 'large-scale study', similarity: 'by similarity'};

export function plddtClass(value) {
  return PLDDT_CLASSES.find(([limit]) => value >= limit)[1];
}

// `data`: {id, length, sites: [{position, residue, probability, called, threshold, model}] by position}
export function createTrack(container, data, {onSelect}) {
  let zoom = 1, known = null, plddt = null, selected = null, width = 0;
  const sites = data.sites;
  const called = sites.filter(site => site.called).length;

  const legend = h('div', {class: 'legend'});
  const axis = s('svg', {class: 'track-axis', width: LEFT, 'aria-hidden': 'true'});
  const plot = s('svg', {class: 'track-plot', role: 'img',
    'aria-label': `Probability of each S, T and Y along ${data.id}: ${called} of ${sites.length} called. `
      + 'The table below has every value.'});
  const scroller = h('div', {class: 'track-scroll', tabIndex: 0, role: 'group',
    'aria-label': 'Probability track, scrolls horizontally when zoomed'}, plot);
  const zoomOut = h('button', {type: 'button', title: 'Zoom out', 'aria-label': 'Zoom out', onclick: () => setZoom(zoom / 2)}, '−');
  const zoomIn = h('button', {type: 'button', title: 'Zoom in', 'aria-label': 'Zoom in', onclick: () => setZoom(zoom * 2)}, '+');
  const zoomFit = h('button', {type: 'button', onclick: () => setZoom(1)}, 'Fit');
  container.append(
    h('div', {class: 'track-head'}, legend, h('span', {class: 'zoom'}, zoomOut, zoomIn, zoomFit)),
    h('div', {class: 'track'}, axis, scroller));

  const maxZoom = () => Math.max(1, 2 ** Math.ceil(Math.log2(14 * data.length / Math.max(width, 1))));
  const x = position => PAD + (position - 0.5) / data.length * (plotWidth() - 2 * PAD);
  const y = probability => PLOT_TOP + (1 - probability) * PLOT_HEIGHT;
  const plotWidth = () => Math.round(width * zoom);
  const lanes = () => (known ? 1 : 0) + (plddt ? 1 : 0);
  const height = () => PLOT_TOP + PLOT_HEIGHT + AXIS_HEIGHT + lanes() * (LANE_HEIGHT + 4) + 4;

  function setZoom(value) {
    const centre = selected && zoom < value ? x(selected.position) / plotWidth()
      : (scroller.scrollLeft + width / 2) / plotWidth();
    zoom = Math.min(Math.max(1, value), maxZoom());
    draw();
    scroller.scrollLeft = centre * plotWidth() - width / 2;
  }

  function drawLegend() {
    clear(legend);
    // Each residue with the threshold(s) its stems are called at
    for (const residue of 'STY') {
      const thresholds = [...new Set(sites.filter(site => site.residue === residue).map(site => site.threshold))];
      if (!thresholds.length) continue;
      legend.append(h('span', {class: 'key'}, h('span', {class: `swatch r-${residue}`}),
        `${residue} · threshold ${thresholds.map(value => value.toFixed(2)).join(' / ')}`));
    }
    legend.append(
      h('span', {class: 'key'}, h('span', {class: 'swatch dot'}), 'called'),
      h('span', {class: 'key'}, h('span', {class: 'swatch faint'}), 'not called'),
      h('span', {class: 'key'}, h('span', {class: 'swatch dash'}), 'threshold'));
    if (known) {
      legend.append(h('span', {class: 'key'}, h('span', {class: 'swatch tri'}), 'UniProt site'),
        h('span', {class: 'key'}, h('span', {class: 'swatch tri hollow'}), 'by similarity'));
    }
  }

  function drawAxis() {
    clear(axis);
    axis.setAttribute('height', height());
    for (const value of [0, 0.5, 1]) {
      axis.append(s('text', {x: LEFT - 8, y: y(value) + 4, 'text-anchor': 'end', class: 'tick'}, value.toFixed(1)));
    }
    let lane = PLOT_TOP + PLOT_HEIGHT + AXIS_HEIGHT;
    for (const label of [known && 'UniProt', plddt && 'pLDDT'].filter(Boolean)) {
      axis.append(s('text', {x: LEFT - 8, y: lane + LANE_HEIGHT - 3, 'text-anchor': 'end', class: 'tick'}, label));
      lane += LANE_HEIGHT + 4;
    }
  }

  function draw() {
    width = Math.max(200, scroller.clientWidth);
    zoom = Math.min(zoom, maxZoom());
    const w = plotWidth(), bottom = y(0);
    clear(plot);
    plot.setAttribute('width', w);
    plot.setAttribute('height', height());
    plot.setAttribute('viewBox', `0 0 ${w} ${height()}`);
    zoomOut.disabled = zoom <= 1;
    zoomFit.disabled = zoom <= 1;
    zoomIn.disabled = zoom >= maxZoom();

    for (const value of [0.5, 1]) plot.append(s('line', {class: 'grid', x1: 0, x2: w, y1: y(value), y2: y(value)}));

    // x axis: residue numbers at a step that leaves room for the labels
    const step = TICK_STEPS.find(candidate => candidate / data.length * (w - 2 * PAD) >= 64) || 20000;
    for (let position = step; position <= data.length; position += step) {
      plot.append(s('line', {class: 'axis', x1: x(position), x2: x(position), y1: bottom, y2: bottom + 4}),
        s('text', {class: 'tick', x: x(position), y: bottom + 16, 'text-anchor': 'middle'}, fmt.int(position)));
    }

    // Stems: the uncalled ones of a residue are one faint path, the called ones solid with a dot
    for (const residue of 'STY') {
      const mine = sites.filter(site => site.residue === residue);
      const path = group => group.map(site => `M${x(site.position).toFixed(1)} ${bottom}V${y(site.probability).toFixed(1)}`).join('');
      const faint = mine.filter(site => !site.called), solid = mine.filter(site => site.called);
      if (faint.length) plot.append(s('path', {class: `stem faint r-${residue}`, d: path(faint)}));
      if (solid.length) plot.append(s('path', {class: `stem called r-${residue}`, d: path(solid)}));
    }
    plot.append(s('line', {class: 'baseline', x1: 0, x2: w, y1: bottom, y2: bottom}));

    // Thresholds, in the residue's colour when only that residue is called at it
    const thresholds = new Map();
    for (const site of sites) {
      if (!thresholds.has(site.threshold)) thresholds.set(site.threshold, new Set());
      thresholds.get(site.threshold).add(site.residue);
    }
    for (const [value, residues] of thresholds) {
      plot.append(s('line', {class: `threshold ${residues.size === 1 ? `r-${[...residues][0]}` : ''}`,
        x1: 0, x2: w, y1: y(value), y2: y(value)}));
    }
    for (const site of sites) {
      if (site.called) plot.append(s('circle', {class: `head r-${site.residue}`, cx: x(site.position), cy: y(site.probability), r: 4}));
    }

    let lane = bottom + AXIS_HEIGHT;
    if (known) {
      const triangle = site => {
        const cx = x(site.position);
        return `M${(cx - 4).toFixed(1)} ${lane + LANE_HEIGHT - 2}L${cx.toFixed(1)} ${lane + 3}L${(cx + 4).toFixed(1)} ${lane + LANE_HEIGHT - 2}Z`;
      };
      const all = [...known.values()];
      const solid = all.filter(site => site.evidence !== 'similarity'), hollow = all.filter(site => site.evidence === 'similarity');
      if (solid.length) plot.append(s('path', {class: 'known', d: solid.map(triangle).join('')}));
      if (hollow.length) plot.append(s('path', {class: 'known hollow', d: hollow.map(triangle).join('')}));
      lane += LANE_HEIGHT + 4;
    }
    if (plddt) {
      // Runs of one confidence class as one rectangle
      const edge = position => PAD + (position - 1) / data.length * (w - 2 * PAD);
      let start = 1, current = null;
      for (let position = 1; position <= data.length + 1; position++) {
        const value = plddt[position - 1];
        const kind = position > data.length || value == null ? null : plddtClass(value);
        if (kind === current) continue;
        if (current) {
          plot.append(s('rect', {class: `plddt ${current}`, x: edge(start), y: lane + 2,
            width: Math.max(0.5, edge(position) - edge(start)), height: LANE_HEIGHT - 4}));
        }
        start = position;
        current = kind;
      }
    }

    plot.append(s('g', {class: 'cursor hover'}), s('g', {class: 'cursor selected'}));
    drawAxis();
    mark('.cursor.selected', selected);
  }

  function mark(group, site) {
    const target = clear($(group, plot));
    if (!site) return;
    target.append(s('line', {x1: x(site.position), x2: x(site.position), y1: PLOT_TOP - 6, y2: y(0)}),
      s('circle', {cx: x(site.position), cy: y(site.probability), r: 7}));
  }

  function nearest(event) {
    const box = plot.getBoundingClientRect();
    const px = event.clientX - box.left;
    const position = (px - PAD) / (plotWidth() - 2 * PAD) * data.length + 0.5;
    // Binary search for the candidate closest in sequence
    let low = 0, high = sites.length - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (sites[middle].position < position) low = middle + 1;
      else high = middle;
    }
    const best = [sites[low - 1], sites[low]].filter(Boolean)
      .sort((a, b) => Math.abs(a.position - position) - Math.abs(b.position - position))[0];
    return best && Math.abs(x(best.position) - px) <= 12 ? best : null;
  }

  function describe(site) {
    const lines = [`${site.residue}${site.position} · probability ${fmt.prob(site.probability)}`,
      `${site.called ? 'called' : 'not called'} at ${fmt.prob(site.threshold)} (${site.model} model)`];
    const annotation = known?.get(site.position);
    if (annotation) lines.push(`UniProt: ${EVIDENCE[annotation.evidence]}${annotation.note ? `, ${annotation.note}` : ''}`);
    if (plddt?.[site.position - 1] != null) lines.push(`pLDDT ${plddt[site.position - 1].toFixed(0)}`);
    return lines;
  }

  plot.addEventListener('pointermove', event => {
    const site = nearest(event);
    mark('.cursor.hover', site);
    plot.style.cursor = site ? 'pointer' : '';
    if (site) showTooltip(describe(site), event.clientX, event.clientY);
    else hideTooltip();
  });
  plot.addEventListener('pointerleave', () => {
    mark('.cursor.hover', null);
    hideTooltip();
  });
  plot.addEventListener('click', event => {
    const site = nearest(event);
    if (site) onSelect(site.position);
  });

  const observer = new ResizeObserver(debounceFrame(() => {
    if (Math.abs(scroller.clientWidth - width) > 1) draw();
  }));
  observer.observe(scroller);
  drawLegend();
  draw();

  return {
    select(position) {
      selected = sites.find(site => site.position === position) || null;
      mark('.cursor.selected', selected);
      if (!selected) return;
      // Bring it into view when zoomed in
      const px = x(position);
      if (px < scroller.scrollLeft + 20 || px > scroller.scrollLeft + width - 20) scroller.scrollLeft = px - width / 2;
    },
    setKnown(map) {
      known = map;
      drawLegend();
      draw();
    },
    setPlddt(values) {
      plddt = values;
      draw();
    },
    destroy() {
      observer.disconnect();
      hideTooltip();
    },
  };
}
