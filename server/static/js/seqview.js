// The sequence in blocks of ten. Called sites have a solid background in their residue's colour, the
// letters of the other candidates take on that colour with the number of fold models voting for them; sites UniProt
// knows are underlined.

import {clear, h, scrollWithin} from './util.js';

const BLOCK = 10;

// `data`: {length, sequence, sites: [{position, residue, probability, called, votes, folds}]}
export function createSequenceView(container, data, {onSelect}) {
  const byPosition = new Map(data.sites.map(site => [site.position, site]));
  const cells = new Map();
  let selected = null;

  const box = h('div', {class: 'sequence', role: 'group', 'aria-label': 'Sequence with the predictions', tabIndex: 0});
  for (let start = 0; start < data.length; start += BLOCK) {
    const block = h('span', {class: 'blk', dataset: {end: Math.min(start + BLOCK, data.length)}});
    let plain = '';
    for (let i = start; i < Math.min(start + BLOCK, data.length); i++) {
      const site = byPosition.get(i + 1);
      if (!site) {
        plain += data.sequence[i];
        continue;
      }
      if (plain) block.append(plain);
      plain = '';
      const cell = h('span', {class: `c r-${site.residue}${site.called ? ' called' : ''}`,
        dataset: {pos: site.position},
        title: `${site.residue}${site.position}: ${site.probability.toFixed(3)}, ${site.votes} of ${site.folds} votes`
          + (site.called ? ', predicted site' : '')},
        data.sequence[i]);
      // An uncalled letter's colour shows how close the residue came to a call: the plain text colour
      // with no vote, the residue's colour one vote short of the majority
      if (!site.called) {
        cell.style.setProperty('--a', Math.min(1, site.votes / Math.max(1, Math.floor(site.folds / 2))).toFixed(2));
      }
      cells.set(site.position, cell);
      block.append(cell);
    }
    if (plain) block.append(plain);
    box.append(block);
  }
  box.addEventListener('click', event => {
    const cell = event.target.closest('.c');
    if (cell) onSelect(Number(cell.dataset.pos));
  });

  const legend = h('div', {class: 'legend'},
    h('span', {class: 'key'}, h('span', {class: 'c called r-S sample'}, 'S'), h('span', {class: 'c called r-T sample'}, 'T'),
      h('span', {class: 'c called r-Y sample'}, 'Y'), 'predicted site'),
    h('span', {class: 'key'}, [0.1, 0.55, 1].map(a => h('span', {class: 'c r-S sample', style: {'--a': String(a)}}, 'S')),
      'other candidates: the letter gains colour with the votes of the fold models'));
  const knownKey = h('span', {class: 'key', hidden: true}, h('span', {class: 'c known sample'}, 'S'), 'UniProt site',
    h('span', {class: 'c known similarity sample'}, 'S'), 'by similarity');
  legend.append(knownKey);
  clear(container).append(legend, box);

  return {
    select(position) {
      selected?.classList.remove('sel');
      selected = cells.get(position) || null;
      if (!selected) return;
      selected.classList.add('sel');
      scrollWithin(box, selected);
    },
    setKnown(known) {
      knownKey.hidden = !known;
      for (const [position, cell] of cells) {
        const site = known?.get(position);
        cell.classList.toggle('known', Boolean(site));
        cell.classList.toggle('similarity', site?.evidence === 'similarity');
      }
    },
  };
}
