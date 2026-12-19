// Small DOM and formatting helpers. Everything the page shows from outside (sequence ids, UniProt
// text, file names) goes through text nodes here, never through innerHTML.

const SVG_NS = 'http://www.w3.org/2000/svg';

function build(element, attrs, children) {
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value == null || value === false) continue;
    if (name.startsWith('on')) element.addEventListener(name.slice(2), value);
    else if (name === 'dataset') Object.assign(element.dataset, value);
    else if (name === 'style') {
      for (const [property, setting] of Object.entries(value)) {
        if (property.startsWith('--')) element.style.setProperty(property, setting);
        else element.style[property] = setting;
      }
    }
    else if (name === 'class') element.setAttribute('class', value);
    else if (name in element && !(element instanceof SVGElement)) element[name] = value;
    else element.setAttribute(name, value === true ? '' : value);
  }
  element.append(...children.flat(Infinity).filter(child => child != null && child !== false));
  return element;
}

export const h = (tag, attrs, ...children) => build(document.createElement(tag), attrs, children);
export const s = (tag, attrs, ...children) => build(document.createElementNS(SVG_NS, tag), attrs, children);
export const $ = (selector, root = document) => root.querySelector(selector);

export function clear(node) {
  node.replaceChildren();
  return node;
}

export const fmt = {
  int: n => Number(n).toLocaleString('en-US'),
  prob: p => Number(p).toFixed(3),
  duration(seconds) {
    if (seconds > 0 && seconds < 1) return 'under 1 s';
    seconds = Math.max(0, Math.round(seconds));
    if (seconds < 60) return `${seconds} s`;
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return `${minutes} min ${String(seconds % 60).padStart(2, '0')} s`;
    return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')} min`;
  },
  time: epoch => new Date(epoch * 1000).toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'}),
};

// localStorage as JSON; a browser that refuses storage just forgets
export const store = {
  get(key, fallback) {
    try {
      const value = localStorage.getItem(`phosft.${key}`);
      return value == null ? fallback : JSON.parse(value);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`phosft.${key}`, JSON.stringify(value));
    } catch { /* storage is full or disabled */ }
  },
};

export function announce(text) {
  $('#live').textContent = text;
}

// One tooltip element for the track; a popover where supported, so it is above everything else
const tip = () => $('#tooltip');
export function showTooltip(lines, x, y) {
  const element = tip();
  element.replaceChildren(...lines.map(line => h('div', null, line)));
  if (element.showPopover && !element.matches(':popover-open')) {
    try { element.showPopover(); } catch { element.classList.add('open'); }
  } else if (!element.showPopover) {
    element.classList.add('open');
  }
  const box = element.getBoundingClientRect();
  const left = Math.min(Math.max(8, x + 14), window.innerWidth - box.width - 8);
  const top = y + 18 + box.height > window.innerHeight ? y - box.height - 12 : y + 18;
  element.style.left = `${left}px`;
  element.style.top = `${Math.max(8, top)}px`;
}
export function hideTooltip() {
  const element = tip();
  element.classList.remove('open');
  if (element.hidePopover && element.matches(':popover-open')) element.hidePopover();
}

// Scrolls `container` (not the page) so that `element` is visible in it
export function scrollWithin(container, element) {
  const box = container.getBoundingClientRect(), target = element.getBoundingClientRect();
  if (target.top < box.top + 30) container.scrollTop += target.top - box.top - 40;
  else if (target.bottom > box.bottom) container.scrollTop += target.bottom - box.bottom + 12;
}

export function debounceFrame(fn) {
  let pending = 0;
  return (...args) => {
    cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => fn(...args));
  };
}
