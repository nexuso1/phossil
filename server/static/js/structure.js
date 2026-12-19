// The 3D structure of the selected protein, coloured by the predictions: the AlphaFold DB model when
// the sequence id is a UniProt accession with exactly this sequence, or a PDB/mmCIF file the user
// loads (read here in the browser, never uploaded). 3Dmol.js is loaded on first use.

import {findAlphaFoldModel} from './uniprot.js';
import {plddtClass} from './track.js';
import {clear, h} from './util.js';

const THREE_TO_ONE = {ALA: 'A', ARG: 'R', ASN: 'N', ASP: 'D', CYS: 'C', GLN: 'Q', GLU: 'E', GLY: 'G', HIS: 'H',
  ILE: 'I', LEU: 'L', LYS: 'K', MET: 'M', PHE: 'F', PRO: 'P', SER: 'S', THR: 'T', TRP: 'W', TYR: 'Y', VAL: 'V',
  SEC: 'U', PYL: 'O', MSE: 'M',
  // Phosphorylated residues of experimental structures are the residue they modify
  SEP: 'S', TPO: 'T', PTR: 'Y'};
// The hydroxyl oxygen that takes the phosphate; a sphere on it marks a called site
const ACCEPTOR = {S: 'OG', T: 'OG1', Y: 'OH'};
const PLDDT_COLORS = {'very-high': '#0053d6', high: '#65cbf3', low: '#ffdb13', 'very-low': '#ff7d45'};
const MAX_FILE = 30e6;

let library = null;
function load3Dmol() {
  library ??= new Promise((resolve, reject) => {
    const script = h('script', {src: 'vendor/3Dmol-min.js'});
    script.onload = () => window.$3Dmol ? resolve(window.$3Dmol) : reject(new Error('3Dmol.js did not load.'));
    script.onerror = () => reject(new Error('3Dmol.js could not be loaded.'));
    document.head.append(script);
  });
  return library;
}

const cssColor = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function mix(from, to, amount) {
  const parse = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const a = parse(from), b = parse(to);
  return '#' + a.map((value, i) => Math.round(value + (b[i] - value) * amount).toString(16).padStart(2, '0')).join('');
}

// Which chain of a structure is this protein, and how its residue numbers map to positions. A chain is
// taken when at least MIN_IDENTITY of its residues agree with the sequence at one constant shift of the
// numbering, so that an expression tag or a few mutations do not rule a structure out; the residues
// that disagree are left out of `ok` and get no prediction. The shift is tried as 0 and as wherever
// short stretches from along the chain occur in the sequence.
const MIN_IDENTITY = 0.95, WINDOW = 8;
export function matchChain(atoms, sequence) {
  const chains = new Map();
  for (const atom of atoms) {
    if (atom.atom !== 'CA' || !(atom.resn in THREE_TO_ONE) || !Number.isInteger(atom.resi)) continue;
    if (!chains.has(atom.chain)) chains.set(atom.chain, new Map());
    chains.get(atom.chain).set(atom.resi, THREE_TO_ONE[atom.resn]);
  }
  let best = null;
  for (const [chain, residues] of chains) {
    if (residues.size < 5) continue;
    const numbers = [...residues.keys()].sort((a, b) => a - b);
    const offsets = new Set([0]);
    const last = Math.max(0, numbers.length - WINDOW);
    for (const start of new Set([0, 0.2, 0.4, 0.6, 0.8, 1].map(share => Math.round(share * last)))) {
      const stretch = numbers.slice(start, start + WINDOW);
      if (stretch.length < 5 || stretch[stretch.length - 1] - stretch[0] !== stretch.length - 1) continue;   // a gap
      const fragment = stretch.map(number => residues.get(number)).join('');
      for (let at = sequence.indexOf(fragment); at !== -1; at = sequence.indexOf(fragment, at + 1)) offsets.add(at + 1 - stretch[0]);
    }
    for (const offset of offsets) {
      const ok = new Set(numbers.filter(number => sequence[number + offset - 1] === residues.get(number)));
      if (ok.size >= MIN_IDENTITY * numbers.length && (!best || ok.size > best.ok.size)) {
        best = {chain, offset, residues: numbers.length, ok};
      }
    }
  }
  return best;
}

// `view`: {id, sequence, length, sites, accession} of the selected protein
export function createStructurePanel(container, {onSelect, onPlddt, lookups}) {
  let viewer = null, view = null, generation = 0, match = null, source = null, mode = 'calls';
  let residueColours = false;     // the probability view in S/T/Y hues instead of its one scale
  let hoverLabel = null, selection = null, selectedPosition = null, siteAt = new Map();
  const listeners = new AbortController();
  // The sequence position of an atom; null for other chains and for residues that differ from the sequence
  const positionOf = atom => match && atom.chain === match.chain && match.ok.has(atom.resi) ? atom.resi + match.offset : null;

  // Never display:none -- WebGL cannot draw into a canvas without a size; `empty` only makes it low
  const canvas = h('div', {class: 'viewer empty'});
  const message = h('p', {class: 'structure-message'});
  const caption = h('p', {class: 'hint structure-source'});
  const legend = h('div', {class: 'legend'});
  const modes = h('div', {class: 'segmented', role: 'radiogroup', 'aria-label': 'Colour the structure by', hidden: true});
  for (const [value, label] of [['calls', 'Calls'], ['probability', 'Probability'], ['plddt', 'pLDDT']]) {
    modes.append(h('label', null, h('input', {type: 'radio', name: 'structure-colour', value, checked: value === mode,
      onchange: () => { mode = value; paint(); }}), h('span', null, label)));
  }
  const residueToggle = h('label', {class: 'check inline-check structure-toggle', hidden: true},
    h('input', {type: 'checkbox', onchange: event => { residueColours = event.target.checked; paint(); }}),
    h('span', null, 'Colour by residue type (S, T, Y)'));
  const reset = h('button', {type: 'button', hidden: true, onclick: () => { viewer?.zoomTo({chain: match?.chain}, 300); }}, 'Reset view');
  const fileInput = h('input', {type: 'file', accept: '.pdb,.ent,.cif,.mmcif', hidden: true,
    onchange: event => { loadFile(event.target.files[0]); event.target.value = ''; }});
  const fileButton = h('button', {type: 'button', onclick: () => fileInput.click()}, 'Load structure file…');
  container.append(h('h2', null, 'Structure'), h('div', {class: 'structure-controls'}, modes, reset), residueToggle,
    h('div', {class: 'viewer-wrap'}, canvas, message), legend, caption, h('div', {class: 'structure-file'}, fileButton, fileInput,
      h('span', {class: 'hint'}, 'PDB or mmCIF; it stays in your browser.')));

  for (const type of ['dragenter', 'dragover']) {
    container.addEventListener(type, event => {
      if (![...event.dataTransfer.types].includes('Files')) return;
      event.preventDefault();
      container.classList.add('dropping');
    });
  }
  container.addEventListener('dragleave', () => container.classList.remove('dropping'));
  container.addEventListener('drop', event => {
    container.classList.remove('dropping');
    if (!event.dataTransfer.files[0]) return;
    event.preventDefault();
    loadFile(event.dataTransfer.files[0]);
  });

  function say(text) {
    message.textContent = text;
    message.hidden = !text;
  }

  function reset3D() {
    match = source = selection = hoverLabel = null;
    modes.hidden = reset.hidden = residueToggle.hidden = true;
    canvas.classList.add('empty');
    clear(legend);
    clear(caption);
    viewer?.removeAllModels();
    viewer?.removeAllShapes();
    viewer?.removeAllLabels();
    // Not rendered again: the stylesheet hides the emptied canvas. (3Dmol 3.0 logs a harmless WebGL
    // warning, "no buffer is bound to enabled attribute", on the renders after a model was removed.)
    onPlddt(null);
  }

  async function loadAlphaFold(token) {
    say('Looking for an AlphaFold DB model…');
    try {
      const model = await findAlphaFoldModel(view.accession, view.sequence);
      if (token !== generation) return;
      if (!model) {
        return say(`AlphaFold DB has no model of exactly this sequence for ${view.accession}. `
          + 'You can load a structure file of your own.');
      }
      const response = await fetch(model.url);
      if (!response.ok) throw new Error(`AlphaFold DB answered ${response.status}.`);
      const text = await response.text();
      if (token !== generation) return;
      await show(text, 'pdb', {kind: 'alphafold', ...model}, token);
    } catch (error) {
      if (token === generation) say(`The AlphaFold DB model could not be loaded (${error.message}) You can load a structure file of your own.`);
    }
  }

  async function loadFile(file) {
    if (!file || !view) return;
    const token = ++generation;
    reset3D();
    if (file.size > MAX_FILE) return say(`${file.name} is too large to show here.`);
    const format = /\.(cif|mmcif)$/i.test(file.name) ? 'cif' : 'pdb';
    say(`Reading ${file.name}…`);
    try {
      await show(await file.text(), format, {kind: 'file', name: file.name}, token);
    } catch (error) {
      if (token === generation) say(`${file.name} could not be read as a ${format === 'cif' ? 'mmCIF' : 'PDB'} file.`);
    }
  }

  async function show(text, format, origin, token) {
    const $3Dmol = await load3Dmol();
    if (token !== generation) return;
    canvas.classList.remove('empty');
    viewer ??= $3Dmol.createViewer(canvas, {backgroundColor: cssColor('--surface-2')});
    viewer.resize();
    viewer.removeAllModels();
    const model = viewer.addModel(text, format);
    const atoms = model.selectedAtoms({});
    match = matchChain(atoms, view.sequence);
    if (!match) {
      reset3D();
      return say(origin.kind === 'file'
        ? `No chain of ${origin.name} agrees with ${view.id} in at least 95 % of its residues, so the predictions cannot be placed on it.`
        : 'The AlphaFold DB model does not match this sequence.');
    }
    source = origin;
    say('');
    modes.hidden = reset.hidden = false;
    modes.querySelector('input[value="plddt"]').closest('label').hidden = origin.kind !== 'alphafold';
    if (mode === 'plddt' && origin.kind !== 'alphafold') {
      mode = 'calls';
      modes.querySelector('input[value="calls"]').checked = true;
    }

    clear(caption);
    if (origin.kind === 'alphafold') {
      caption.append('AlphaFold DB model ', h('a', {href: origin.page, target: '_blank', rel: 'noopener'}, origin.id),
        ` (version ${origin.version}, mean pLDDT ${Number(origin.meanPlddt).toFixed(0)}). A prediction, not an experiment.`);
      // B-factors of AlphaFold models are the per-residue confidence
      const plddt = new Array(view.length).fill(null);
      for (const atom of atoms) if (atom.atom === 'CA' && positionOf(atom) != null) plddt[positionOf(atom) - 1] = atom.b;
      onPlddt(plddt);
    } else {
      const differ = match.residues - match.ok.size;
      const covered = match.ok.size < view.length ? `, covering ${match.ok.size} of ${view.length} residues` : '';
      caption.append(`${origin.name}, chain ${match.chain || '(unnamed)'}${covered}`
        + `${match.offset ? `; its numbering is shifted by ${-match.offset}` : ''}.`
        + (differ ? ` ${differ} ${differ === 1 ? 'residue differs' : 'residues differ'} from the sequence (a tag or `
          + 'mutations) and carry no prediction.' : ''));
    }

    viewer.setHoverable({}, true, atom => {
      if (hoverLabel) viewer.removeLabel(hoverLabel);
      const at = positionOf(atom), site = siteAt.get(at);
      const text = at == null ? `${atom.resn} ${atom.resi}, chain ${atom.chain || '(unnamed)'}`
        : `${THREE_TO_ONE[atom.resn] || atom.resn}${at}${site ? ` · ${site.probability.toFixed(3)}${site.called ? ' called' : ''}` : ''}`;
      hoverLabel = viewer.addLabel(text, {position: {x: atom.x, y: atom.y, z: atom.z}, fontSize: 12,
        fontColor: 'white', backgroundColor: 'black', backgroundOpacity: 0.8, inFront: true});
    }, () => {
      if (hoverLabel) viewer.removeLabel(hoverLabel);
      hoverLabel = null;
    });
    viewer.setClickable({}, true, atom => {
      const at = positionOf(atom);
      if (at != null && siteAt.has(at)) onSelect(at);
    });
    paint();
    viewer.zoomTo({chain: match.chain});
    viewer.render();
    if (selectedPosition != null) highlight(selectedPosition, false);
  }

  function paint() {
    if (!viewer || !match) return;
    const base = cssColor('--structure-base'), high = cssColor('--prob-high');
    const hue = {S: cssColor('--series-s'), T: cssColor('--series-t'), Y: cssColor('--series-y')};
    const colour = atom => {
      if (atom.chain !== match.chain) return base;
      if (mode === 'plddt') return PLDDT_COLORS[plddtClass(atom.b)];
      const site = siteAt.get(positionOf(atom));
      if (!site) return base;
      if (mode === 'calls') return site.called ? hue[site.residue] : base;
      // Probability, 0 to 1, from the neutral colour of the rest of the protein: to one green for every
      // residue, or to the residue's own colour
      return mix(base, residueColours ? hue[site.residue] : high, site.probability);
    };
    residueToggle.hidden = mode !== 'probability';
    viewer.setBackgroundColor(cssColor('--surface-2'));
    viewer.setStyle({}, {cartoon: {colorfunc: colour, opacity: 0.35}});
    viewer.setStyle({chain: match.chain}, {cartoon: {colorfunc: colour}});
    const calledNumbers = view.sites.filter(site => site.called).map(site => site.position - match.offset)
      .filter(number => match.ok.has(number));
    if (calledNumbers.length) {
      // The markers of called sites follow the view, except on pLDDT, where they keep the residue's colour
      const siteColour = mode === 'probability' ? colour : atom => hue[siteAt.get(positionOf(atom))?.residue] || base;
      viewer.addStyle({chain: match.chain, resi: calledNumbers, not: {atom: ['N', 'C', 'O']}}, {stick: {radius: 0.18, colorfunc: siteColour}});
      viewer.addStyle({chain: match.chain, resi: calledNumbers, atom: Object.values(ACCEPTOR)}, {sphere: {radius: 1.25, colorfunc: siteColour}});
    }
    viewer.render();

    clear(legend);
    if (mode === 'plddt') {
      for (const [kind, label] of [['very-high', '> 90'], ['high', '70–90'], ['low', '50–70'], ['very-low', '< 50']]) {
        legend.append(h('span', {class: 'key'}, h('span', {class: `swatch plddt ${kind}`}), label));
      }
      legend.append(h('span', {class: 'key'}, 'sticks: called sites'));
    } else if (mode === 'probability' && !residueColours) {
      legend.append(h('span', {class: 'key'}, 'probability 0',
        h('span', {class: 'swatch ramp'}), '1'),
        h('span', {class: 'key'}, 'sticks: called sites'));
    } else {
      for (const residue of 'STY') {
        if (view.sites.some(site => site.residue === residue)) legend.append(h('span', {class: 'key'}, h('span', {class: `swatch r-${residue}`}), residue));
      }
      legend.append(h('span', {class: 'key'}, mode === 'calls' ? 'called sites; sphere on the hydroxyl oxygen'
        : 'deeper colour: higher probability; sticks: called sites'));
    }
  }

  function highlight(at, move = true) {
    if (!viewer || !match) return;
    if (selection) {
      viewer.removeShape(selection.shape);
      viewer.removeLabel(selection.label);
      selection = null;
    }
    const site = siteAt.get(at);
    const residue = match.ok.has(at - match.offset) ? viewer.selectedAtoms({chain: match.chain, resi: at - match.offset}) : [];
    if (site && residue.length) {
      const anchor = residue.find(atom => atom.atom === ACCEPTOR[site.residue]) || residue.find(atom => atom.atom === 'CA') || residue[0];
      const centre = {x: anchor.x, y: anchor.y, z: anchor.z};
      selection = {
        shape: viewer.addSphere({center: centre, radius: 2.2, color: cssColor('--text-primary'), opacity: 0.35}),
        label: viewer.addLabel(`${site.residue}${at} · ${site.probability.toFixed(3)}`, {position: centre, fontSize: 13,
          fontColor: 'white', backgroundColor: 'black', backgroundOpacity: 0.85, inFront: true}),
      };
      if (move) viewer.center({chain: match.chain, resi: at - match.offset}, 400);
    }
    viewer.render();
  }

  // The colours are read from the CSS, so follow the system theme
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => paint(), {signal: listeners.signal});
  const resizes = new ResizeObserver(() => viewer?.resize());
  resizes.observe(canvas);

  return {
    setProtein(next) {
      view = next;
      siteAt = new Map(view.sites.map(site => [site.position, site]));
      selectedPosition = null;
      const token = ++generation;
      reset3D();
      if (view.accession && lookups()) loadAlphaFold(token);
      else if (view.accession) say('Lookups are switched off. You can load a structure file of your own.');
      else say('The sequence id is not a UniProt accession, so no AlphaFold DB model is looked up. You can load a structure file of your own.');
    },
    select(position) {
      selectedPosition = position;
      highlight(position);
    },
    // The media query list outlives the page's elements: without this every result opened would stay in memory
    destroy() {
      generation++;
      listeners.abort();
      resizes.disconnect();
      viewer?.destroy?.();
      viewer = match = null;
    },
  };
}
