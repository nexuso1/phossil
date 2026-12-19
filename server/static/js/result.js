// The result page of a finished job: the protein list, and for the selected protein the track, the
// sequence, the table and the structure, which all follow one selected residue.

import {api} from './api.js';
import {MODE_LABELS} from './predict.js';
import {createSequenceView} from './seqview.js';
import {createStructurePanel} from './structure.js';
import {createTrack} from './track.js';
import {accessionOf, fetchEntries} from './uniprot.js';
import {announce, clear, fmt, h, scrollWithin, store} from './util.js';

const EVIDENCE = {experimental: 'experimental', 'large-scale': 'large-scale study', similarity: 'by similarity'};
const WINDOW = 7;       // residues shown on each side of a site in the table
const collator = new Intl.Collator(undefined, {numeric: true, sensitivity: 'base'});

// One protein of the result as a list of sites ordered by position. A site is called by the majority
// vote of its model's fold models: `votes` of `folds` voted for it
function prepare(protein, folds) {
  const sites = protein.positions.map((position, i) => ({position, residue: protein.residues[i],
    probability: protein.probabilities[i], called: protein.phosphosites[i] === 1,
    votes: protein.votes[i], folds: folds.get(protein.models[i]),
    model: protein.models[i]})).sort((a, b) => a.position - b.position);
  const id = accessionOf(protein.id);
  return {id: protein.id, length: protein.length, sequence: protein.sequence, sites,
    called: sites.filter(site => site.called).length,
    // The model lookup takes an isoform's own sequence; UniProt's annotations exist for the canonical one only
    accession: id?.accession || null, isoform: id?.isoform || null, entry: null, known: null, note: null};
}

export function renderResult(root, result, {jobId, ttl, onDeleted}) {
  const folds = new Map(result.models.map(model => [model.model, model.folds.length]));
  const views = result.proteins.map(protein => prepare(protein, folds));
  let current = null, track = null, sequence = null, table = null;
  const lookups = () => store.get('lookups', true);

  // ------------------------------------------------------------------ head
  const job = result.job;
  const lookupBox = h('input', {type: 'checkbox', checked: lookups(), onchange: event => {
    store.set('lookups', event.target.checked);
    if (event.target.checked) lookUp();
    else {
      for (const view of views) Object.assign(view, {entry: null, known: null, note: null});
    }
    show(current.id, {force: true});
  }});
  const hasAccessions = views.some(view => view.accession);
  const remove = h('button', {type: 'button', onclick: async () => {
    if (!confirm('Delete this result from the server? It cannot be restored.')) return;
    try {
      await api.remove(jobId);
    } catch (error) {
      // 404: already gone. Anything else: the result is still on the server, so stay and say so
      if (error.status !== 404) {
        failure.textContent = `The result was not deleted: ${error.message}`;
        failure.hidden = false;
        return;
      }
    }
    onDeleted();
  }}, 'Delete result');
  const failure = h('p', {class: 'banner error', role: 'alert', hidden: true});
  const head = h('div', {class: 'result-head'},
    h('div', null,
      h('h1', {tabIndex: -1}, 'Predicted phosphorylation sites'),
      h('p', {class: 'result-summary'},
        `${fmt.int(result.called)}/${fmt.int(result.candidates)} sites called by the fold models' vote · `
        + `${fmt.int(views.length)} ${views.length === 1 ? 'sequence' : 'sequences'} · model ${job.family}, `
        + `${MODE_LABELS[job.mode] || job.mode}${job.per_residue_thresholds ? ', per-residue thresholds' : ''}`
        + ` · ${fmt.duration(job.elapsed_seconds)}`)),
    h('div', {class: 'actions'},
      h('a', {class: 'button', href: api.resultUrl(jobId, 'tsv'), download: `phosphosites_${jobId.slice(0, 8)}.tsv`}, 'Download TSV'),
      h('a', {class: 'button', href: api.resultUrl(jobId, 'json'), download: `phosphosites_${jobId.slice(0, 8)}.json`}, 'Download JSON'),
      remove, h('a', {class: 'button', href: '#/'}, 'New prediction')));
  const options = h('div', {class: 'result-options hint'},
    hasAccessions ? h('label', {class: 'check inline-check'}, lookupBox,
      h('span', null, 'Look up known sites (UniProt) and structures (AlphaFold DB) for ids that are UniProt accessions'))
      : h('span', null, 'No sequence id is a UniProt accession, so known sites and AlphaFold DB models are not looked up.'),
    h('span', null, `This result is kept until ${fmt.time((job.finished || job.created) + ttl)}.`));

  // ------------------------------------------------------------------ layout
  const filter = h('input', {type: 'search', placeholder: 'Filter ids', 'aria-label': 'Filter sequences by id',
    oninput: () => {
      const needle = filter.value.trim().toLowerCase();
      for (const item of list.children) item.hidden = Boolean(needle) && !item.dataset.id.toLowerCase().includes(needle);
    }});
  const list = h('ul', {class: 'protein-list'});
  for (const view of views) {
    list.append(h('li', {dataset: {id: view.id}},
      h('a', {href: `#/job/${jobId}/${encodeURIComponent(view.id)}`},
        h('span', {class: 'protein-id'}, view.id),
        h('span', {class: 'hint'}, `${fmt.int(view.called)} / ${fmt.int(view.sites.length)} called · ${fmt.int(view.length)} aa`))));
  }
  const sidebar = h('nav', {class: 'proteins', 'aria-label': 'Sequences', hidden: views.length < 2},
    h('h2', null, `Sequences (${views.length})`), views.length > 8 ? filter : null, list);
  const main = h('div', {class: 'protein-main'});
  const structureBox = h('aside', {class: 'structure', 'aria-label': 'Structure'});
  const structure = createStructurePanel(structureBox, {
    onSelect: position => select(position),
    onPlddt: values => track?.setPlddt(values),
    lookups,
  });
  clear(root).append(head, failure, options,
    h('div', {class: `result-grid${views.length < 2 ? ' single' : ''}`}, sidebar, main, structureBox));

  // ------------------------------------------------------------------ lookups
  async function lookUp() {
    const accessions = [...new Set(views.filter(view => view.accession && !view.isoform).map(view => view.accession))];
    for (const view of views) if (view.isoform) view.note = `${view.isoform} is an isoform; UniProt's sites are numbered on the canonical sequence and are not shown.`;
    if (!accessions.length) return;
    let entries;
    try {
      entries = await fetchEntries(accessions);
    } catch (error) {
      for (const view of views) if (view.accession) view.note = `UniProt could not be reached (${error.message})`;
      if (current) describe(current);
      return;
    }
    for (const view of views) {
      if (!view.accession || view.isoform) continue;
      const entry = entries[view.accession];
      if (!entry) view.note = `${view.accession} was not found in UniProt.`;
      else if (entry.sequence !== view.sequence) {
        view.note = `The sequence differs from UniProt ${view.accession} (${entry.sequence.length} residues there), `
          + 'so its known sites are not shown.';
      } else {
        view.entry = entry;
        view.known = entry.sites;
        view.note = null;
      }
    }
    if (current && lookups()) applyKnown(current);
  }

  // ------------------------------------------------------------------ the selected protein
  let title = null, knownSummary = null, tableStatus = null;

  function describe(view) {
    clear(title).append(h('h2', null, view.id));
    const entry = view.entry;
    if (entry) {
      title.append(h('p', {class: 'protein-name'},
        [entry.name, entry.gene && `gene ${entry.gene}`, entry.organism].filter(Boolean).join(' · '), ' · ',
        h('a', {href: `https://www.uniprot.org/uniprotkb/${encodeURIComponent(entry.accession)}`, target: '_blank', rel: 'noopener'},
          `UniProt ${entry.accession}`)));
    }
    title.append(h('p', {class: 'protein-stats'},
      `${fmt.int(view.length)} residues · ${fmt.int(view.sites.length)} S/T/Y candidates · `,
      h('strong', null, `${fmt.int(view.called)} called`)));
    clear(knownSummary);
    if (view.known) {
      const calledKnown = view.sites.filter(site => site.called && view.known.has(site.position)).length;
      knownSummary.append(h('p', null,
        `UniProt annotates ${view.known.size} phosphorylation ${view.known.size === 1 ? 'site' : 'sites'}: `
        + `${calledKnown} called, ${view.known.size - calledKnown} not called. `
        + `${view.called - calledKnown} called ${view.called - calledKnown === 1 ? 'site is' : 'sites are'} not annotated.`),
        h('p', {class: 'hint'}, 'Not a measure of accuracy: annotated sites of well-studied proteins were mostly part '
          + 'of the training data.'));
    } else if (view.note && lookups()) {
      knownSummary.append(h('p', {class: 'hint'}, view.note));
    }
  }

  function applyKnown(view) {
    describe(view);
    track?.setKnown(view.known);
    sequence?.setKnown(view.known);
    table?.setKnown(view.known);
  }

  function select(position) {
    track?.select(position);
    sequence?.select(position);
    table?.select(position);
    structure.select(position);
  }

  function show(id, {force = false} = {}) {
    const view = views.find(candidate => candidate.id === id) || views[0];
    if (view === current && !force) return;
    current = view;
    for (const item of list.children) {
      const active = item.dataset.id === view.id;
      item.classList.toggle('active', active);
      if (active) item.querySelector('a').setAttribute('aria-current', 'true');
      else item.querySelector('a').removeAttribute('aria-current');
    }
    track?.destroy();
    title = h('header', {class: 'protein-title'});
    knownSummary = h('div', {class: 'known-summary'});
    const trackBox = h('section', {class: 'panel'}), sequenceBox = h('section', {class: 'panel'});
    const tableBox = h('section', {class: 'panel'});
    clear(main).append(title, knownSummary, trackBox, sequenceBox, tableBox);
    describe(view);
    if (!view.sites.length) {
      trackBox.append(h('p', null, 'This sequence has no serine, threonine or tyrosine.'));
      track = sequence = table = null;
    } else {
      trackBox.append(h('h3', null, 'Probability along the sequence'));
      track = createTrack(trackBox, view, {onSelect: select});
      sequenceBox.append(h('h3', null, 'Sequence'));
      const holder = h('div');
      sequenceBox.append(holder);
      sequence = createSequenceView(holder, view, {onSelect: select});
      table = createTable(tableBox, view, {onSelect: select});
    }
    structure.setProtein(view);
    if (view.known && lookups()) applyKnown(view);
  }

  // ------------------------------------------------------------------ table
  function createTable(box, view, {onSelect}) {
    const tableId = 'sites-table';
    const columns = [
      {key: 'position', label: 'Position', type: 'number'},
      {key: 'residue', label: 'Residue', type: 'text'},
      {key: 'window', label: `±${WINDOW} residues`},
      {key: 'probability', label: 'Probability', type: 'number'},
      {key: 'votes', label: 'Votes', type: 'number'},
      {key: 'called', label: 'Called', type: 'number'},
      {key: 'model', label: 'Model', type: 'text'},
      {key: 'known', label: 'UniProt', type: 'text'},
    ];
    const headRow = h('tr');
    for (const column of columns) {
      headRow.append(h('th', {scope: 'col', dataset: {type: column.type || '', key: column.key},
        'aria-sort': column.key === 'probability' ? 'descending' : null},
        column.type ? h('button', {type: 'button', commandfor: tableId, command: '--sort', 'aria-description': 'Sortable'},
          column.label, h('span', {class: 'sort-icon', 'aria-hidden': 'true'})) : column.label));
    }
    const body = h('tbody');
    const rows = new Map();
    // The table opens with the most probable sites on top (ties in sequence order); the header shows it
    for (const site of [...view.sites].sort((a, b) => b.probability - a.probability)) {
      const start = Math.max(0, site.position - 1 - WINDOW), end = Math.min(view.length, site.position + WINDOW);
      const row = h('tr', {dataset: {pos: site.position}, class: site.called ? 'called' : ''},
        h('td', {class: 'num', dataset: {value: site.position}},
          h('button', {type: 'button', class: 'link', 'aria-label': `Select ${site.residue}${site.position}`}, String(site.position))),
        h('td', null, h('span', {class: `swatch r-${site.residue}`}), site.residue),
        h('td', {class: 'window'}, view.sequence.slice(start, site.position - 1),
          h('b', null, site.residue), view.sequence.slice(site.position, end)),
        h('td', {class: 'num prob', dataset: {value: site.probability}},
          h('span', {class: `bar r-${site.residue}`, style: {'--w': `${(site.probability * 100).toFixed(1)}%`}}),
          fmt.prob(site.probability)),
        h('td', {class: 'num', dataset: {value: site.votes}}, `${site.votes}/${site.folds}`),
        h('td', {class: 'called-cell', dataset: {value: site.called ? 1 : 0}}, site.called ? 'yes' : ''),
        h('td', null, site.model),
        h('td', {class: 'known-cell'}));
      rows.set(site.position, row);
      body.append(row);
    }
    const element = h('table', {id: tableId, class: 'sites'},
      h('caption', {id: 'sites-caption'}, `Candidate residues of ${view.id}`), h('thead', null, headRow), body);
    const region = h('div', {class: 'table-scroll', role: 'region', 'aria-labelledby': 'sites-caption', tabIndex: 0}, element);

    // Long proteins start with the called sites only
    const calledOnly = h('input', {type: 'checkbox', checked: view.sites.length > 400, onchange: applyFilter});
    const knownOnly = h('input', {type: 'checkbox', onchange: applyFilter});
    const knownLabel = h('label', {class: 'check inline-check', hidden: true}, knownOnly, h('span', null, 'UniProt sites only'));
    tableStatus = h('span', {class: 'hint'});
    box.append(h('div', {class: 'table-head'}, h('h3', null, 'Candidate residues'),
      h('label', {class: 'check inline-check'}, calledOnly, h('span', null, 'Called only')), knownLabel, tableStatus), region);

    let known = null;
    function applyFilter() {
      let shown = 0;
      for (const [position, row] of rows) {
        row.hidden = (calledOnly.checked && !row.classList.contains('called')) || (knownOnly.checked && !known?.has(position));
        shown += row.hidden ? 0 : 1;
      }
      tableStatus.textContent = `${fmt.int(shown)} of ${fmt.int(rows.size)} shown`;
    }

    function sortBy(button) {
      const th = button.closest('th');
      const direction = th.getAttribute('aria-sort') === 'ascending' ? 'descending' : 'ascending';
      for (const header of headRow.cells) header.removeAttribute('aria-sort');
      th.setAttribute('aria-sort', direction);
      const factor = direction === 'ascending' ? 1 : -1, index = th.cellIndex, numeric = th.dataset.type === 'number';
      // Each row's value is read once, then the existing rows are moved (focus and selection survive)
      const keyed = [...body.rows].map(row => {
        const cell = row.cells[index];
        return {row, value: cell.dataset.value ?? cell.textContent.trim()};
      });
      keyed.sort((a, b) => factor * (numeric ? a.value - b.value : collator.compare(a.value, b.value)));
      for (const {row} of keyed) {
        if (body.moveBefore) body.moveBefore(row, null);
        else body.append(row);
      }
      region.scrollTop = 0;
      announce(`Sorted by ${button.textContent.trim()}, ${direction}, ${keyed.length} rows`);
    }
    element.addEventListener('command', event => {
      if (event.command === '--sort') sortBy(event.source);
    });
    // Without invoker commands the `command` event never fires; with them, a click listener would sort twice
    if (!('commandForElement' in HTMLButtonElement.prototype)) {
      for (const button of headRow.querySelectorAll('button')) button.addEventListener('click', () => sortBy(button));
    }
    body.addEventListener('click', event => {
      const row = event.target.closest('tr');
      if (row) onSelect(Number(row.dataset.pos));
    });
    applyFilter();

    let selectedRow = null;
    return {
      select(position) {
        selectedRow?.classList.remove('sel');
        selectedRow = rows.get(position) || null;
        if (!selectedRow) return;
        selectedRow.classList.add('sel');
        if (!selectedRow.hidden) scrollWithin(region, selectedRow);
      },
      setKnown(map) {
        known = map;
        knownLabel.hidden = !map;
        if (!map) knownOnly.checked = false;
        element.classList.toggle('with-known', Boolean(map));
        for (const [position, row] of rows) {
          const site = map?.get(position);
          row.querySelector('.known-cell').textContent = site ? `${EVIDENCE[site.evidence]}${site.note ? `; ${site.note}` : ''}` : '';
        }
        applyFilter();
      },
    };
  }

  if (lookups()) lookUp();
  return {
    show,
    destroy() {
      track?.destroy();
      structure.destroy();
    },
  };
}
