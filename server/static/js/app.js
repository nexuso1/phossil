// Routing and the job page. Routes: #/ (predict), #/job/<id>[/<sequence id>], #/help.

import {api, apiBase, ApiError} from './api.js';
import {forgetJob, initPredict, rememberRate, showPredict} from './predict.js';
import {renderResult} from './result.js';
import {announce, clear, fmt} from './util.js';

const TITLE = 'PhosFT – phosphorylation site prediction';
let models = null;
let watch = 0;                  // bumped on every route change; a poll of an older value stops
let shown = null;               // {id, controller} of the result on screen
let currentView = null;

const el = id => document.getElementById(id);

function showView(name) {
  for (const view of ['predict', 'job', 'help']) el(`view-${view}`).hidden = view !== name;
  // Keyboard and screen-reader users land in the new view, not on a control that was just hidden
  if (currentView && currentView !== name) el('main').focus({preventScroll: true});
  currentView = name;
  for (const link of document.querySelectorAll('[data-nav]')) {
    if (link.dataset.nav === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
}

// Forgets the result on screen; its panels hold listeners that would keep it in memory
function dropResult() {
  shown?.controller.destroy();
  shown = null;
  clear(el('result'));
}

function jobPanel(name) {
  for (const panel of ['job-status', 'job-problem', 'result']) el(panel).hidden = panel !== name;
}

function problem(title, text) {
  el('problem-title').textContent = title;
  el('problem-text').textContent = text;
  jobPanel('job-problem');
  document.title = `${title} – PhosFT`;
}

async function showJob(id, proteinId) {
  showView('job');
  if (shown?.id === id) {        // another sequence of the result already on screen
    jobPanel('result');
    shown.controller.show(proteinId);
    document.title = 'Result – PhosFT';
    return;
  }
  dropResult();
  const token = watch;
  const progress = el('job-progress');
  progress.removeAttribute('value');
  el('job-title').textContent = 'Prediction';
  el('job-message').textContent = 'Asking the server…';
  el('job-detail').textContent = '';
  el('job-error').hidden = true;
  jobPanel('job-status');
  el('job-cancel').onclick = async () => {
    try {
      await api.remove(id);
    } catch (error) {
      // 404: already gone. Anything else: the job is still on the server, so stay and say so
      if (!(error instanceof ApiError && error.status === 404)) {
        el('job-error').textContent = `The job was not cancelled: ${error.message}`;
        el('job-error').hidden = false;
        return;
      }
    }
    forgetJob(id);
    location.hash = '#/';
  };
  let announced = null;         // the last state read out; the visible text changes far more often
  const say = (key, text) => {
    if (key !== announced) announce(text);
    announced = key;
  };

  const started = Date.now();
  while (token === watch) {
    let job;
    try {
      job = await api.job(id);
    } catch (error) {
      if (token !== watch) return;
      if (error instanceof ApiError && error.status === 404) {
        forgetJob(id);
        return problem('This result is no longer available',
          `Results are kept for ${fmt.duration(models.limits.result_ttl_seconds)} and are lost when the server restarts.`);
      }
      // The server may be restarting or the network may be down: say so and keep trying
      el('job-message').textContent = `${error.message} Trying again…`;
      await new Promise(resolve => setTimeout(resolve, 4000));
      continue;
    }
    if (token !== watch) return;
    const size = `${fmt.int(job.proteins)} ${job.proteins === 1 ? 'sequence' : 'sequences'}, ${fmt.int(job.residues)} residues`;
    if (job.status === 'queued') {
      progress.removeAttribute('value');
      el('job-message').textContent = job.queue_position
        ? `Waiting: ${job.queue_position} ${job.queue_position === 1 ? 'job is' : 'jobs are'} ahead.` : 'Waiting to start.';
      el('job-detail').textContent = `${size}. This page can be closed; the address leads back to the job.`;
      say('queued', el('job-message').textContent);
      document.title = `Waiting – PhosFT`;
    } else if (job.status === 'running') {
      // Before the first batch is done there is no progress to show (with --lazy the models load first)
      if (job.progress > 0) progress.value = job.progress;
      else progress.removeAttribute('value');
      el('job-message').textContent = job.progress > 0 ? `Predicting: ${Math.round(job.progress * 100)} %` : 'Starting…';
      el('job-detail').textContent = `${size} · ${fmt.duration(job.elapsed_seconds)} elapsed`
        + (job.eta_seconds != null ? ` · about ${fmt.duration(job.eta_seconds)} left` : '');
      document.title = `${Math.round(job.progress * 100)} % – PhosFT`;
      const quarter = Math.floor(job.progress * 4) * 25;
      say(`running ${quarter}`, quarter ? `Predicting: ${quarter} %` : 'Prediction started');
    } else if (job.status === 'done') {
      rememberRate(job);
      let result;
      try {
        result = await api.result(id);
      } catch (error) {
        if (token !== watch) return;
        return problem('The result could not be loaded', error.message);
      }
      if (token !== watch) return;
      const controller = renderResult(el('result'), result, {jobId: id, ttl: models.limits.result_ttl_seconds,
        onDeleted: () => {
          forgetJob(id);
          dropResult();
          location.hash = '#/';
        }});
      shown = {id, controller};
      jobPanel('result');
      controller.show(proteinId);
      document.title = `Result – PhosFT`;
      announce('The result is ready.');
      el('result').querySelector('h1')?.focus({preventScroll: true});
      return;
    } else {
      return problem('The prediction failed', job.error || 'The server could not complete this job.');
    }
    // Quick at first for short jobs, then slower
    await new Promise(resolve => setTimeout(resolve, Date.now() - started < 20000 ? 700 : 2000));
  }
}

function route() {
  watch++;
  const parts = location.hash.replace(/^#\/?/, '').split('/');
  document.title = TITLE;
  if (parts[0] === 'job' && parts[1]) {
    let proteinId;
    try {
      proteinId = parts[2] ? decodeURIComponent(parts.slice(2).join('/')) : undefined;
    } catch { /* a mangled address: show the first sequence */ }
    showJob(parts[1], proteinId);
  } else if (parts[0] === 'help') {
    showView('help');
    document.title = `Help – PhosFT`;
  } else {
    showView('predict');
    showPredict();
  }
}

async function start() {
  try {
    models = await api.models();
  } catch (error) {
    showView('job');
    return problem('The server cannot be reached', `${error.message} Reload the page to try again.`);
  }
  const synthetic = models.families.filter(family => family.synthetic).map(family => family.name);
  if (synthetic.length) {
    const banner = el('synthetic-banner');
    banner.textContent = `Test setup: the ${synthetic.join(' and ')} ${synthetic.length === 1 ? 'model is' : 'models are'} `
      + 'synthetic (a pretrained backbone with noise). Their predictions have no meaning.';
    banner.hidden = false;
  }
  // With the frontend on another host than the API, the API's own pages are there too
  if (apiBase) for (const link of document.querySelectorAll('a[href="docs"]')) link.href = `${apiBase}/docs`;
  if (models.docs === false) {
    // The server does not serve its API pages (--no_docs); the API itself is still there
    el('api-link').hidden = true;
    el('api-help').textContent = 'The same predictions are available over HTTP with the same sign-in; ask the '
      + 'operator of this server for the description.';
  }
  initPredict(models);
  window.addEventListener('hashchange', route);
  route();
}

start();
