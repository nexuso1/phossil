// The server's input rules (parse_sequences in app.py), applied in the browser so that mistakes show
// while typing. The server checks again; `limits` is what GET /api/models reports.

// Line breaks and whitespace as Python sees them in ASCII text (str.splitlines, str.strip, str.split):
// the server's parser is built on those, and they include control characters that JavaScript's \s and
// a split on CR/LF leave alone.
const LINE_BREAK = /\r\n|[\n\r\x0b\x0c\x1c-\x1e]/;
const SPACE = '[\\t\\n\\x0b\\x0c\\r\\x1c-\\x1f ]';
const SPACES = new RegExp(`${SPACE}+`, 'g'), EDGES = new RegExp(`^${SPACE}+|${SPACE}+$`, 'g');
const strip = text => text.replace(EDGES, '');

export function parseFasta(text, limits) {
  const errors = [];
  const proteins = [];
  const seen = new Set();
  const idPattern = new RegExp(`^(?:${limits.id_pattern})$`);
  const allowed = new Set(limits.residues);
  let current = null;

  if (text.length > limits.max_characters) {
    errors.push(`The input is too long, at most ${limits.max_residues.toLocaleString('en-US')} residues per job.`);
    return {proteins, residues: 0, errors};
  }
  // eslint-disable-next-line no-control-regex
  if (/[^\x00-\x7f]/.test(text)) errors.push('The input has characters that are not ASCII.');

  for (const raw of text.split(LINE_BREAK)) {
    const line = strip(raw);
    if (!line) continue;
    if (line.startsWith('>')) {
      const id = strip(line.slice(1)).split(SPACES)[0] || `sequence_${proteins.length + 1}`;
      if (!idPattern.test(id)) {
        errors.push(`Sequence ids (the header up to the first space) can have letters, digits and _ . | : - `
          + `and at most 100 characters; got "${id.slice(0, 40)}".`);
      } else if (seen.has(id)) {
        errors.push(`The sequence id ${id} is repeated.`);
      }
      seen.add(id);
      current = {id, parts: []};
      proteins.push(current);
    } else {
      if (!current) {
        current = {id: 'sequence_1', parts: []};
        seen.add(current.id);       // a later record may not take the name of the leading bare sequence
        proteins.push(current);
      }
      current.parts.push(line.replace(SPACES, '').toUpperCase());
    }
  }

  let residues = 0;
  for (const protein of proteins) {
    protein.sequence = protein.parts.join('').replace(/\*+$/, '');
    delete protein.parts;
    residues += protein.sequence.length;
    if (!protein.sequence) {
      errors.push(`The sequence ${protein.id} is empty.`);
      continue;
    }
    const unknown = [...new Set(protein.sequence)].filter(letter => !allowed.has(letter)).sort();
    if (unknown.length) {
      errors.push(`The sequence ${protein.id} has characters that are not amino acids: ${unknown.slice(0, 10).join(' ')}.`);
    }
  }
  if (proteins.length > limits.max_proteins) {
    errors.push(`The input has ${proteins.length} sequences, at most ${limits.max_proteins} per job.`);
  }
  if (residues > limits.max_residues) {
    errors.push(`The input has ${residues.toLocaleString('en-US')} residues in total, at most `
      + `${limits.max_residues.toLocaleString('en-US')} per job.`);
  }
  return {proteins, residues, errors: [...new Set(errors)]};
}

export function toFasta(id, description, sequence) {
  // Only the id is read by the server; the description is for the reader and must be ASCII
  const text = (description || '').replace(/[^\x20-\x7e]/g, '').trim();
  const lines = sequence.match(/.{1,60}/g) || [];
  return `>${id}${text ? ' ' + text : ''}\n${lines.join('\n')}\n`;
}
