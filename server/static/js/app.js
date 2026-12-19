// Routing and the job page. Routes: #/ (predict), #/job/<id>[/<sequence id>], #/help.

import {api, ApiError} from './api.js';
import {forgetJob, initPredict, rememberRate, showPredict} from './predict.js';
import {renderResult} from './result.js';
import {clear, fmt} from './util.js';

const TITLE = 'PhosFT – phosphorylation site prediction';
let models = null;
let watch = 0;                  // bumped on every route change; a poll of an older value stops
let shown = null;               // {id, controller} of the result on screen

const el = id => document.getElementById(id);

function showView(name) {
  for (const view of ['predict', 'job', 'help']) el(`view-${view}`).hidden = view !== name;
  for (const link of document.querySelectorAll('[data-nav]')) {
    if (link.dataset.nav === name) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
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
  shown = null;
  clear(el('result'));
  const token = watch;
  const progress = el('job-progress');
  progress.removeAttribute('value');
  el('job-title').textContent = 'Prediction';
  el('job-message').textContent = 'Asking the server…';
  el('job-detail').textContent = '';
  jobPanel('job-status');
  el('job-cancel').onclick = async () => {
    await api.remove(id).catch(() => {});
    forgetJob(id);
    location.hash = '#/';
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
      document.title = `Waiting – PhosFT`;
    } else if (job.status === 'running') {
      // Before the first batch is done there is no progress to show (with --lazy the models load first)
      if (job.progress > 0) progress.value = job.progress;
      else progress.removeAttribute('value');
      el('job-message').textContent = job.progress > 0 ? `Predicting: ${Math.round(job.progress * 100)} %` : 'Starting…';
      el('job-detail').textContent = `${size} · ${fmt.duration(job.elapsed_seconds)} elapsed`
        + (job.eta_seconds != null ? ` · about ${fmt.duration(job.eta_seconds)} left` : '');
      document.title = `${Math.round(job.progress * 100)} % – PhosFT`;
    } else if (job.status === 'done') {
      rememberRate(job);
      let result;
      try {
        result = await api.result(id);
      } catch (error) {
        return problem('The result could not be loaded', error.message);
      }
      if (token !== watch) return;
      const controller = renderResult(el('result'), result, {jobId: id, ttl: models.limits.result_ttl_seconds,
        onDeleted: () => {
          forgetJob(id);
          shown = null;
          location.hash = '#/';
        }});
      shown = {id, controller};
      jobPanel('result');
      controller.show(proteinId);
      document.title = `Result – PhosFT`;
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
  initPredict(models);
  window.addEventListener('hashchange', route);
  route();
}

start();
