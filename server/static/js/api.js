// The server's HTTP API (server/README.md).

export const apiBase = (document.querySelector('meta[name="api-base"]')?.content || '').replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${apiBase}${path}`, options);
  } catch {
    throw new ApiError(0, 'The server cannot be reached.');
  }
  if (response.ok) return response.status === 204 ? null : response.json();
  let detail = response.statusText;
  try {
    // 400/404/409/503 carry a text, 422 FastAPI's list of validation errors
    const body = await response.json();
    detail = Array.isArray(body.detail) ? body.detail.map(item => item.msg).join('; ') : body.detail || detail;
  } catch { /* not JSON, e.g. a proxy's error page */ }
  throw new ApiError(response.status, detail);
}

export const api = {
  models: () => request('/api/models'),
  health: () => request('/api/health'),
  submit: body => request('/api/jobs', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}),
  job: id => request(`/api/jobs/${encodeURIComponent(id)}`),
  result: id => request(`/api/jobs/${encodeURIComponent(id)}/result`),
  remove: id => request(`/api/jobs/${encodeURIComponent(id)}`, {method: 'DELETE'}),
  resultUrl: (id, format) => `${apiBase}/api/jobs/${encodeURIComponent(id)}/result?format=${format}`,
};
