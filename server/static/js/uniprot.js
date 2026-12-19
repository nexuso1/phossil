// Lookups the browser makes itself, for sequence ids that are UniProt accessions: the UniProt entry
// (sequence, names, annotated phosphosites) and the AlphaFold DB model. Only accessions are sent.

const ACCESSION = /^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$/;
const UNIPROT = 'https://rest.uniprot.org/uniprotkb/search';
const ALPHAFOLD = 'https://alphafold.ebi.ac.uk/api/prediction/';
const FIELDS = 'accession,id,protein_name,gene_primary,organism_name,sequence,ft_mod_res';
const PHOSPHO = {Phosphoserine: 'S', Phosphothreonine: 'T', Phosphotyrosine: 'Y'};

// The accession in a sequence id: `P04637`, `sp|P04637|P53_HUMAN`, `tr|A0A024R161|...`; an isoform
// suffix (`P04637-2`) is kept apart, as the entry's features are numbered on the canonical sequence.
export function accessionOf(id) {
  const parts = id.split('|');
  const candidate = (parts.length >= 2 && /^(sp|tr)$/i.test(parts[0]) ? parts[1] : id).toUpperCase();
  const [accession, isoform] = candidate.split('-');
  if (!ACCESSION.test(accession) || (isoform !== undefined && !/^\d+$/.test(isoform))) return null;
  return {accession, isoform: isoform === undefined ? null : `${accession}-${isoform}`};
}

export function parseAccessions(text) {
  const tokens = text.split(/[\s,;]+/).filter(Boolean).map(token => token.toUpperCase());
  const invalid = tokens.filter(token => !ACCESSION.test(token));
  return {accessions: [...new Set(tokens.filter(token => ACCESSION.test(token)))], invalid};
}

function evidenceClass(codes) {
  if (codes.has('ECO:0000269')) return 'experimental';      // a paper on this protein
  if (codes.has('ECO:0007744')) return 'large-scale';       // large-scale (mass spectrometry) studies
  return 'similarity';                                      // by similarity, rules, sequence analysis
}

function parseEntry(entry) {
  if (!entry.sequence?.value) return null;                  // inactive (merged or deleted) entries
  const description = entry.proteinDescription || {};
  const name = description.recommendedName?.fullName?.value
    || description.submissionNames?.[0]?.fullName?.value || '';
  const sites = new Map();
  for (const feature of entry.features || []) {
    if (feature.type !== 'Modified residue') continue;
    const [kind, ...rest] = (feature.description || '').split(';').map(part => part.trim());
    const residue = PHOSPHO[kind];
    const position = feature.location?.start?.value;
    if (!residue || !position || entry.sequence.value[position - 1] !== residue) continue;
    const codes = new Set((feature.evidences || []).map(evidence => evidence.evidenceCode));
    sites.set(position, {position, residue, evidence: evidenceClass(codes), note: rest.join('; '),
      papers: new Set((feature.evidences || []).filter(e => e.source === 'PubMed').map(e => e.id)).size});
  }
  return {accession: entry.primaryAccession, entryName: entry.uniProtkbId, name,
    gene: entry.genes?.[0]?.geneName?.value || '', organism: entry.organism?.scientificName || '',
    reviewed: /reviewed/.test(entry.entryType || '') && !/unreviewed/.test(entry.entryType || ''),
    sequence: entry.sequence.value, sites};
}

const cache = new Map();        // accession -> entry or null (not found)

// {accession: entry} for the accessions UniProt has. Throws when UniProt cannot be reached.
export async function fetchEntries(accessions) {
  const missing = accessions.filter(accession => !cache.has(accession));
  for (let i = 0; i < missing.length; i += 40) {
    const batch = missing.slice(i, i + 40);
    const query = batch.map(accession => `accession:${accession}`).join(' OR ');
    const url = `${UNIPROT}?query=${encodeURIComponent(`(${query})`)}&fields=${FIELDS}&format=json&size=${batch.length + 10}`;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`UniProt answered ${response.status}.`);
    const body = await response.json();
    for (const accession of batch) cache.set(accession, null);
    for (const raw of body.results || []) {
      const entry = parseEntry(raw);
      // A secondary accession gives the entry it was merged into, under another accession: not used
      if (entry && cache.has(entry.accession)) cache.set(entry.accession, entry);
    }
  }
  return Object.fromEntries(accessions.filter(a => cache.get(a)).map(a => [a, cache.get(a)]));
}

const models = new Map();       // accession -> the API's list of models

// The AlphaFold DB model built from exactly this sequence (the list also has isoform models), or null
export async function findAlphaFoldModel(accession, sequence) {
  if (!models.has(accession)) {
    const response = await fetch(ALPHAFOLD + encodeURIComponent(accession));
    if (response.status === 404) models.set(accession, []);
    else if (!response.ok) throw new Error(`AlphaFold DB answered ${response.status}.`);
    else models.set(accession, await response.json());
  }
  const model = models.get(accession).find(entry =>
    entry.sequence === sequence && entry.sequenceStart === 1 && entry.pdbUrl && !entry.isComplex);
  if (!model) return null;
  return {id: model.entryId, version: model.latestVersion, url: model.pdbUrl, meanPlddt: model.globalMetricValue,
    page: `https://alphafold.ebi.ac.uk/entry/${encodeURIComponent(accession)}`};
}
