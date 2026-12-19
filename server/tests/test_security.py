# The access checks of the server (access.py) through FastAPI's test client: sign-in, the limit on failed
# sign-ins, requests from other sites, the body limit, the per-user job limit, the headers, --no_docs.
# Uses the tiny bundles and a temporary users file:
#   ../../venv/bin/python test_security.py
import os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from fastapi.testclient import TestClient
import access
from app import Settings, create_app

folder = tempfile.mkdtemp()
users_file = os.path.join(folder, 'users.txt')
access.write_users(users_file, {'alice': access.hash_password('correct horse battery'),
                                'bob': access.hash_password('another long password')})
assert oct(os.stat(users_file).st_mode & 0o777) == '0o600'
alice, bob = ('alice', 'correct horse battery'), ('bob', 'another long password')

def make(**changes):
    return create_app(Settings(bundles=os.path.join(HERE, 'bundles'), lazy=True, users=users_file, **changes))

# A users file that is missing or empty stops the server; it never starts open
for bad in [os.path.join(folder, 'missing.txt'), os.path.join(folder, 'empty.txt')]:
    if 'empty' in bad:
        open(bad, 'w').close()
    try:
        create_app(Settings(bundles=os.path.join(HERE, 'bundles'), lazy=True, users=bad)); raise AssertionError(bad)
    except SystemExit as error:
        print('refused to start:', str(error)[:70])

with TestClient(make(docs=False, max_user_jobs=2)) as c:
    # Nothing without a sign-in: the pages, the API, the files
    for path in ['/', '/js/app.js', '/api/health', '/api/models', '/docs', '/openapi.json']:
        r = c.get(path); assert r.status_code == 401 and r.headers['www-authenticate'].startswith('Basic'), (path, r.status_code)
    assert c.post('/api/jobs', json={'sequences': 'MKS'}).status_code == 401
    assert c.get('/api/health', headers={'Authorization': 'Basic !!!'}).status_code == 401
    assert c.get('/api/health', headers={'Authorization': 'Bearer x'}).status_code == 401
    t = time.time(); assert c.get('/api/health', auth=alice).status_code == 200; first = time.time() - t
    t = time.time(); assert c.get('/api/health', auth=alice).status_code == 200; again = time.time() - t
    print(f'signed in; first check {first * 1000:.0f} ms, later ones {again * 1000:.0f} ms')
    assert c.get('/', auth=alice).status_code == 200 and c.get('/js/app.js', auth=bob).status_code == 200
    # --no_docs
    assert c.get('/docs', auth=alice).status_code == 404 and c.get('/openapi.json', auth=alice).status_code == 404
    assert c.get('/api/models', auth=alice).json()['docs'] is False
    # Headers
    r = c.get('/api/health', auth=alice, headers={'X-Forwarded-Proto': 'https'})
    for name, value in [('x-content-type-options', 'nosniff'), ('x-frame-options', 'DENY'), ('referrer-policy', 'no-referrer'),
                        ('cache-control', 'no-store'), ('strict-transport-security', 'max-age=31536000')]:
        assert r.headers[name] == value, (name, r.headers.get(name))
    r = c.get('/', auth=alice); assert r.headers['cache-control'] == 'no-cache' and 'strict-transport-security' not in r.headers
    assert c.get('/api/health').headers['x-frame-options'] == 'DENY'       # also on a refusal
    # Requests from other sites
    job = {'sequences': 'MKSSSTY', 'mode': 'sty'}
    assert c.post('/api/jobs', json=job, auth=alice, headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 403
    assert c.post('/api/jobs', json=job, auth=alice, headers={'Sec-Fetch-Site': 'same-site'}).status_code == 403
    assert c.post('/api/jobs', json=job, auth=alice, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert c.delete('/api/jobs/abc', auth=alice, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert c.get('/api/health', auth=alice, headers={'Sec-Fetch-Site': 'cross-site'}).status_code == 200    # reading changes nothing
    # The body limit, declared and undeclared
    limit = 2 * (2 * 50_000 + 300 * 100) + 4096
    assert c.post('/api/jobs', content=b'x' * (limit + 1), auth=alice, headers={'Content-Type': 'application/json'}).status_code == 413
    def chunks():
        for _ in range(limit // 65536 + 2):
            yield b'x' * 65536
    assert c.post('/api/jobs', content=chunks(), auth=alice, headers={'Content-Type': 'application/json'}).status_code == 413
    assert c.post('/api/jobs', json={'sequences': 'M' * 60_000}, auth=alice).status_code == 400     # under the limit: the app's own check
    # The per-user limit: two jobs each, and a job of one user is readable by the other with its address
    long = {'sequences': '\n'.join(f'>p{i}\n' + 'MSTYAKLE' * 120 for i in range(8)), 'mode': 'single',
            'family': 'lora'}
    ids = [c.post('/api/jobs', json=long, auth=alice, headers={'Sec-Fetch-Site': 'same-origin'}) for _ in range(3)]
    assert [r.status_code for r in ids] == [202, 202, 429], [r.status_code for r in ids]
    print('per-user limit:', ids[2].json()['detail'])
    assert c.post('/api/jobs', json=long, auth=bob).status_code == 202
    assert c.get(f'/api/jobs/{ids[0].json()["id"]}', auth=bob).status_code == 200
    for r in ids[:2]:
        assert c.delete(f'/api/jobs/{r.json()["id"]}', auth=alice).status_code == 204
    # An account removed while the server runs stops working, a new one works
    access.write_users(users_file, {'alice': access.hash_password('correct horse battery'),
                                    'carol': access.hash_password('carols long password')})
    assert c.get('/api/health', auth=bob).status_code == 401
    assert c.get('/api/health', auth=('carol', 'carols long password')).status_code == 200
    assert c.get('/api/health', auth=alice).status_code == 200

# Failed sign-ins: 10 per client in 10 minutes, then 429 even with the right password; a client that is
# already signed in keeps working, and another address is not affected (address from the proxy's header)
with TestClient(make(client_ip_header='CF-Connecting-IP')) as c:
    here, there = {'CF-Connecting-IP': '203.0.113.5'}, {'CF-Connecting-IP': '203.0.113.9'}
    assert c.get('/api/health', auth=alice, headers=there).status_code == 200
    codes = [c.get('/api/health', auth=('alice', f'wrong {i}'), headers=here).status_code for i in range(12)]
    assert codes == [401] * 10 + [429] * 2, codes
    r = c.get('/api/health', auth=('carol', 'carols long password'), headers=here)
    assert r.status_code == 429 and int(r.headers['retry-after']) > 0
    assert c.get('/api/health', auth=alice, headers=here).status_code == 200      # verified before: not a new attempt
    assert c.get('/api/health', auth=('carol', 'carols long password'), headers=there).status_code == 200
    assert c.get('/api/health', auth=('nobody', 'x' * 20), headers=there).status_code == 401
    print('failed sign-ins limited:', codes)

# Without a users file nothing asks for a sign-in, and the other checks still apply
with TestClient(create_app(Settings(bundles=os.path.join(HERE, 'bundles'), lazy=True))) as c:
    assert c.get('/api/health').status_code == 200 and c.get('/docs').status_code == 200
    assert c.post('/api/jobs', json={'sequences': 'MKS'}, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert c.get('/api/health').headers['x-content-type-options'] == 'nosniff'
    r = c.post('/api/jobs', json={'sequences': 'MKSSSTY', 'mode': 'sty'}); assert r.status_code == 202
print('SECURITY OK')
