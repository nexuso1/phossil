// The Predict view: sequence input, model and mode, submission, and the list of recent jobs.

import {api, ApiError} from './api.js';
import {parseFasta, toFasta} from './fasta.js';
import {EXAMPLE} from './example.js';
import {fetchEntries, parseAccessions} from './uniprot.js';
import {$, clear, fmt, h, store} from './util.js';

export const METHODS = {ft_selective: 'selective finetuning', lora_model: 'LoRA', llrd_model: 'full finetuning'};
export const MODE_LABELS = {single: 'S, T and Y separately', st_y: 'S/T jointly, Y separately',
  sty: 'S/T/Y jointly'};
const MAX_RECENT = 15;

let models = null;          // GET /api/models
let touched = false;        // errors are shown once the user has left the field or tried to submit

const el = id => document.getElementById(id);

// ---------------------------------------------------------------------------------- recent jobs

export function recentJobs() {
  return store.get('jobs', []);
}

export function rememberJob(job, label) {
  const jobs = recentJobs().filter(other => other.id !== job.id);
  jobs.unshift({id: job.id, created: job.created, proteins: job.proteins, residues: job.residues,
    family: job.family, mode: job.mode, label});
  store.set('jobs', jobs.slice(0, MAX_RECENT));
}

export function forgetJob(id) {
  store.set('jobs', recentJobs().filter(job => job.id !== id));
}

// The server's measured speed in earlier jobs of this browser, for the estimate under the button
export function rememberRate(job) {
  if (!job.elapsed_seconds || !job.residues) return;
  const rates = store.get('rates', {});
  rates[`${job.family}|${job.mode}`] = job.residues / job.elapsed_seconds;
  store.set('rates', rates);
}

async function renderRecent() {
  const jobs = recentJobs();
  el('recent').hidden = !jobs.length;
  if (!jobs.length) return;
  const list = clear(el('recent-list'));
  for (const job of jobs) {
    const status = h('span', {class: 'chip'}, '…');
    list.append(h('li', null,
      h('a', {href: `#/job/${job.id}`}, job.label || job.id.slice(0, 8)),
      status,
      h('span', {class: 'hint'}, `${fmt.int(job.proteins)} ${job.proteins === 1 ? 'sequence' : 'sequences'}, `
        + `${fmt.int(job.residues)} residues · ${job.family}, ${MODE_LABELS[job.mode] || job.mode} · ${fmt.time(job.created)}`)));
    api.job(job.id).then(current => {
      status.textContent = current.status;
      status.dataset.status = current.status;
    }).catch(error => {
      if (error instanceof ApiError && error.status === 404) {
        // Expired, deleted, or the server was restarted
        forgetJob(job.id);
        status.closest('li').remove();
        el('recent').hidden = !el('recent-list').children.length;
      } else {
        status.textContent = 'unknown';
      }
    });
  }
  el('recent-note').textContent = 'Kept in this browser. The server keeps results for '
    + `${fmt.duration(models.limits.result_ttl_seconds)} and loses them when it restarts.`;
}

// ---------------------------------------------------------------------------------- input

function currentInput() {
  return parseFasta(el('sequences').value, models.limits);
}

function showFieldError(field, message) {
  const error = el(field.dataset.error);
  error.textContent = message || '';
  error.hidden = !message;
  field.setAttribute('aria-invalid', message ? 'true' : 'false');
  // The message is referenced only while it applies; hidden text would be announced otherwise
  if (message) field.setAttribute('aria-describedby', error.id);
  else field.removeAttribute('aria-describedby');
}

function updateInput() {
  const text = el('sequences').value;
  const {proteins, residues, errors} = currentInput();
  const limits = models.limits;
  const summary = el('sequences-summary');
  if (!text.trim()) {
    summary.textContent = `Up to ${fmt.int(limits.max_proteins)} sequences and ${fmt.int(limits.max_residues)} `
      + 'residues per job.';
  } else {
    const candidates = proteins.reduce((n, p) => n + (p.sequence.match(/[STY]/g) || []).length, 0);
    summary.textContent = `${fmt.int(proteins.length)} ${proteins.length === 1 ? 'sequence' : 'sequences'} · `
      + `${fmt.int(residues)} residues · ${fmt.int(candidates)} S/T/Y candidates`
      + ` (limits: ${fmt.int(limits.max_proteins)} sequences, ${fmt.int(limits.max_residues)} residues)`;
  }
  const message = !text.trim() ? 'Enter at least one sequence.' : errors.join(' ');
  showFieldError(el('sequences'), touched ? message : '');
  updateEstimate(residues);
  return !message;
}

function setInput(text, {append = false} = {}) {
  const field = el('sequences');
  const before = append && field.value.trim() ? field.value.replace(/\s*$/, '\n') : '';
  field.value = before + text;
  touched = true;
  updateInput();
}

async function readFile(file) {
  if (!file) return;
  if (file.size > 2 * models.limits.max_characters) {
    touched = true;
    showFieldError(el('sequences'), `The file ${file.name} is too large for one job `
      + `(at most ${fmt.int(models.limits.max_residues)} residues).`);
    return;
  }
  try {
    setInput(await file.text());
  } catch {
    // A folder, or a file the browser may not read
    touched = true;
    showFieldError(el('sequences'), `${file.name} could not be read.`);
  }
}

async function fetchAccessions() {
  const field = el('accessions'), button = el('fetch-accessions');
  const {accessions, invalid} = parseAccessions(field.value);
  if (invalid.length) return showFieldError(field, `Not UniProt accessions: ${invalid.slice(0, 5).join(', ')}.`);
  if (!accessions.length) return showFieldError(field, 'Enter one or more UniProt accessions.');
  showFieldError(field, '');
  button.disabled = true;
  button.textContent = 'Fetching…';
  try {
    const entries = await fetchEntries(accessions);
    const have = new Set(currentInput().proteins.map(protein => protein.id));
    const found = accessions.filter(accession => entries[accession]);
    const fresh = found.filter(accession => !have.has(accession));
    if (fresh.length) {
      setInput(fresh.map(accession => {
        const entry = entries[accession];
        return toFasta(accession, `${entry.entryName} ${entry.name}`, entry.sequence);
      }).join(''), {append: true});
    }
    const missing = accessions.filter(accession => !entries[accession]);
    const notes = [];
    if (missing.length) notes.push(`Not found in UniProt: ${missing.join(', ')}.`);
    if (found.length > fresh.length) notes.push('Already in the input: '
      + `${found.filter(accession => have.has(accession)).join(', ')}.`);
    showFieldError(field, notes.join(' '));
    if (!missing.length) field.value = '';
  } catch (error) {
    showFieldError(field, `UniProt could not be reached (${error.message})`);
  } finally {
    button.disabled = false;
    button.textContent = 'Fetch sequences';
  }
}

// ---------------------------------------------------------------------------------- model and mode

function selected(name) {
  return document.querySelector(`input[name="${name}"]:checked`)?.value;
}

function choice(name, value, title, detail, {checked = false, disabled = false} = {}) {
  return h('label', {class: 'choice'},
    h('input', {type: 'radio', name, value, checked, disabled}),
    h('span', {class: 'choice-body'}, h('span', {class: 'choice-title'}, title),
      h('span', {class: 'hint'}, detail)));
}

function renderFamilies() {
  const box = clear(el('family-choices'));
  const preferred = store.get('family', models.default_family);
  const usable = models.families.filter(family => family.available);
  const initial = (usable.find(family => family.name === preferred) || usable[0])?.name;
  for (const family of models.families) {
    const detail = [family.backbone ? `ESM${family.backbone.endsWith('-C') ? '-C' : '2'} ${family.backbone.replace('-C', '')}` : null,
      METHODS[family.entry] || family.entry,
      family.synthetic ? 'synthetic test models' : null,
      family.available ? null : 'not available'].filter(Boolean).join(' · ');
    box.append(choice('family', family.name, family.name, detail,
      {checked: family.name === initial, disabled: !family.available}));
  }
  el('family-field').hidden = models.families.length < 2;
  renderModes();
}

// The range of the fold models' own thresholds, per model
function thresholdsText(mode) {
  return mode.models.map(model => {
    const values = Object.values(model.fold_thresholds).map(Number);
    const low = Math.min(...values).toFixed(2), high = Math.max(...values).toFixed(2);
    return `${model.model} ${low === high ? low : `${low}–${high}`}`;
  }).join(', ');
}

function renderModes() {
  const family = models.families.find(candidate => candidate.name === selected('family'));
  const chosen = selected('mode');
  const box = clear(el('mode-choices'));
  if (!family) return;
  // The mode already chosen stays when the model changes; the stored one is only the starting point
  const preferred = chosen || store.get('mode', 'single');
  const initial = family.modes[preferred] ? preferred : Object.keys(family.modes)[0];
  for (const name of models.modes) {
    const mode = family.modes[name];
    const detail = mode ? `${mode.members} fold models · their thresholds ${thresholdsText(mode)}`
      : 'not available for this model';
    box.append(choice('mode', name, MODE_LABELS[name] || name, detail, {checked: name === initial, disabled: !mode}));
  }
  updateOptions();
}

function updateOptions() {
  const family = models.families.find(candidate => candidate.name === selected('family'));
  const mode = family?.modes[selected('mode')];
  const box = el('per-residue-thresholds');
  box.disabled = !mode?.per_residue_thresholds;
  if (box.disabled) box.checked = false;
  updateEstimate();
}

function updateEstimate(residues = currentInput().residues) {
  const rate = store.get('rates', {})[`${selected('family')}|${selected('mode')}`];
  el('estimate').textContent = rate && residues
    ? `About ${fmt.duration(Math.max(1, residues / rate))} once it starts, going by your last job with this model.`
    : '';
}

// ---------------------------------------------------------------------------------- submit

async function submit(event) {
  event.preventDefault();
  touched = true;
  const banner = el('submit-error');
  banner.hidden = true;
  if (!updateInput()) {
    el('sequences').focus();
    return;
  }
  const button = el('submit');
  button.disabled = true;
  button.textContent = 'Submitting…';
  const family = selected('family'), mode = selected('mode');
  // Read now: the box may change while the request is under way
  const sequences = el('sequences').value, proteins = currentInput().proteins;
  try {
    const job = await api.submit({sequences, family, mode,
      per_residue_thresholds: el('per-residue-thresholds').checked, members: el('members').checked});
    store.set('family', family);
    store.set('mode', mode);
    rememberJob(job, proteins.length === 1 ? proteins[0].id : `${proteins[0].id} + ${proteins.length - 1}`);
    location.hash = `#/job/${job.id}`;
  } catch (error) {
    banner.textContent = error.status === 503 ? `${error.message} The queue is full or the model is unavailable.`
      : error.message;
    banner.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = 'Predict';
  }
}

// ---------------------------------------------------------------------------------- setup

async function renderServer() {
  const info = clear(el('server-info'));
  const row = (term, value) => info.append(h('dt', null, term), h('dd', null, value));
  try {
    const health = await api.health();
    for (const [family, state] of Object.entries(health.families)) row(family, state);
    row('Jobs waiting or running', String(health.jobs_active));
    row('CPU threads', String(health.threads));
  } catch (error) {
    row('Status', error.message);
  }
  row('Results kept for', fmt.duration(models.limits.result_ttl_seconds));
}

export function initPredict(serverModels) {
  models = serverModels;
  const sequences = el('sequences');
  sequences.setAttribute('aria-invalid', 'false');
  sequences.addEventListener('input', updateInput);
  sequences.addEventListener('blur', () => {
    if (sequences.value.trim()) touched = true;
    updateInput();
  });
  for (const type of ['dragenter', 'dragover']) {
    sequences.addEventListener(type, event => {
      if (![...event.dataTransfer.types].includes('Files')) return;
      event.preventDefault();
      sequences.classList.add('dropping');
    });
  }
  sequences.addEventListener('dragleave', () => sequences.classList.remove('dropping'));
  sequences.addEventListener('drop', event => {
    sequences.classList.remove('dropping');
    const file = event.dataTransfer.files[0];
    if (!file) return;
    event.preventDefault();
    readFile(file);
  });

  el('load-example').addEventListener('click', () => setInput(EXAMPLE));
  el('clear-input').addEventListener('click', () => {
    sequences.value = '';
    touched = false;
    updateInput();
    sequences.focus();
  });
  el('choose-file').addEventListener('click', () => el('file-input').click());
  el('file-input').addEventListener('change', event => {
    readFile(event.target.files[0]);
    event.target.value = '';
  });
  el('fetch-accessions').addEventListener('click', fetchAccessions);
  el('accessions').addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.isComposing) {
      event.preventDefault();       // not the form's submit
      fetchAccessions();
    }
  });
  el('lookups').addEventListener('change', event => store.set('lookups', event.target.checked));
  el('family-choices').addEventListener('change', renderModes);
  el('mode-choices').addEventListener('change', updateOptions);
  el('predict-form').addEventListener('submit', submit);

  const limits = $('#help-limits');
  limits.append(h('li', null, `At most ${fmt.int(models.limits.max_proteins)} sequences and `
    + `${fmt.int(models.limits.max_residues)} residues per job.`),
    h('li', null, 'Letters: the 20 amino acids and X, B, Z, U, O, in upper or lower case. Ids: letters, digits '
      + 'and _ . | : -, at most 100 characters.'));
  $('#help-retention').textContent = `Results are kept for ${fmt.duration(models.limits.result_ttl_seconds)} `
    + 'in the server\'s memory and are lost when it restarts. The address of a result page is the only key '
    + 'to it: anyone with the link can see the result, nobody else can.';

  renderFamilies();
  updateInput();
}

export function showPredict() {
  el('lookups').checked = store.get('lookups', true);       // the result page has the same switch
  renderRecent();
  renderServer();
  updateEstimate();
}
