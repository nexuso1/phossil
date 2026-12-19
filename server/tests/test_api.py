# The API end to end through FastAPI's test client: input errors, the queue limit, cancelling, results as
# JSON and TSV. Defaults to the tiny bundles; any bundle directory and family can be given:
#   ../../venv/bin/python test_api.py [<bundles dir> <family>]
import sys, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fastapi.testclient import TestClient
from app import Settings, create_app
bundles = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'bundles')
family = sys.argv[2] if len(sys.argv) > 2 else 'ft'
t = time.time()
app = create_app(Settings(bundles=bundles, lazy=True, max_proteins=3, max_residues=4000, max_queue=2))
with TestClient(app) as c:
    print('health', c.get('/api/health').json())
    m = c.get('/api/models').json()
    print('models', m['default_family'], [(f['name'], f['synthetic'], list(f['modes'])) for f in m['families']], m['limits'])
    def bad(body, code):
        r = c.post('/api/jobs', json=body); assert r.status_code == code, (r.status_code, r.text); print(' ', code, r.json()['detail'])
    bad({'sequences': ''}, 400); bad({'sequences': '>a\nMK1\n'}, 400); bad({'sequences': '>a\nMKS\n>a\nMKT'}, 400)
    bad({'sequences': '><b>x</b>\nMKS'}, 400); bad({'sequences': '>a\nMK\u00df'}, 400); bad({'sequences': '>' + 'a' * 101 + '\nMKS'}, 400)
    bad({'sequences': 'MKS', 'family': 'nope'}, 400); bad({'sequences': 'MKS', 'mode': 'x'}, 422)
    bad({'sequences': 'M' * 5000}, 400); bad({'sequences': '>a\nM\n>b\nM\n>c\nM\n>d\nM'}, 400); bad({'sequences': 'M' * 50000}, 413)
    seqs = '>p1 desc\nMSDVAIVKEGWLHKRGEYIKTWRPRYFLLKNDGTFIGYKERPQDVDQREAPLNNFSVAQ\nCQLMKTERPRPNTFIIRCLQ*\n>p2\nMAAGG\n>p3\n' + 'MSTYAKLE' * 150
    ids = {}
    for mode in ['single', 'st_y']:
        r = c.post('/api/jobs', json={'sequences': seqs, 'family': family, 'mode': mode, 'members': mode == 'single', 'per_residue_thresholds': True})
        assert r.status_code == 202, r.text; ids[mode] = r.json()['id']; print('submitted', mode, r.json()['status'], r.json()['queue_position'])
    assert c.post('/api/jobs', json={'sequences': 'MKS', 'family': family}).status_code == 503
    assert c.get(f'/api/jobs/{ids["st_y"]}/result').status_code == 409
    c.delete(f'/api/jobs/{ids["st_y"]}'); assert c.get(f'/api/jobs/{ids["st_y"]}').status_code == 404
    r = c.post('/api/jobs', json={'sequences': seqs, 'family': family, 'mode': 'sty'}); ids['sty'] = r.json()['id']
    for mode in ['single', 'sty']:
        while True:
            s = c.get(f'/api/jobs/{ids[mode]}').json()
            if s['status'] not in ('queued', 'running'): break
            time.sleep(0.5)
        print(mode, {k: s[k] for k in ['status', 'progress', 'elapsed_seconds', 'proteins', 'residues', 'error']})
        res = c.get(f'/api/jobs/{ids[mode]}/result').json()
        print('  models', [(x['model'], x['fold_thresholds']) for x in res['models']], 'candidates', res['candidates'], 'called', res['called'], 'synthetic', res['synthetic'])
        for p in res['proteins']:
            assert all(p['sequence'][pos - 1] == r for pos, r in zip(p['positions'], p['residues']))
            assert all(call == (votes >= 3) for call, votes in zip(p['phosphosites'], p['votes']))
            assert len(p['positions']) == sum(p['sequence'].count(x) for x in 'STY'), p['id']
            print('  ', p['id'], p['length'], len(p['positions']), sorted(set(p['models'])), list(p.get('members', {})), p['probabilities'][:3])
        tsv = c.get(f'/api/jobs/{ids[mode]}/result?format=tsv'); print('  tsv', tsv.headers['content-type'], tsv.text.splitlines()[:2])
    # cancel a running job
    r = c.post('/api/jobs', json={'sequences': seqs, 'family': family, 'mode': 'single'}).json()
    time.sleep(0.3); c.delete(f'/api/jobs/{r["id"]}'); time.sleep(0.2)
    r2 = c.post('/api/jobs', json={'sequences': 'MKSSSTY', 'family': family, 'mode': 'sty'}).json()
    while c.get(f'/api/jobs/{r2["id"]}').json()['status'] in ('queued', 'running'): time.sleep(0.2)
    print('after cancel:', c.get(f'/api/jobs/{r2["id"]}').json()['status'], c.get(f'/api/jobs/{r["id"]}').status_code, c.get('/api/health').json())
print('API OK', round(time.time() - t), 's')
