# Access control of the prediction server, for when it is reachable from outside this machine:
# personal accounts (HTTP Basic, to be used over HTTPS only) and the checks that go with them.
#
# Accounts live in a users file, one `name:hash` line each, managed with this script:
#
#   python server/access.py add alice            asks for a password (at least 12 characters)
#   python server/access.py add bob --generate   makes a random password and prints it once
#   python server/access.py remove alice
#   python server/access.py list
#
# (`--users FILE` picks the file; the default is server/users.txt, which is not in git.) The server
# reads the file again when it changes, so accounts can be added and removed while it runs.
#
# Passwords are stored as salted scrypt hashes. Every request of a browser carries the password again,
# and scrypt is slow by design, so a password that was verified once is recognised afterwards by a
# keyed digest held in memory.
#
# `Guard` is the ASGI middleware app.py puts around everything (API, frontend, /docs):
#   - requests that change something (POST, DELETE) are refused when a browser sends them from
#     another site; Basic credentials are attached by the browser on its own, so without this any
#     web page could submit jobs in the name of a signed-in colleague
#   - request bodies are limited while they are read, not after
#   - sign-in, with failed attempts limited per client and overall
#   - security headers on every response

import argparse
import base64
import binascii
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
from collections import deque

from starlette.concurrency import run_in_threadpool

USER_PATTERN = re.compile(r'[A-Za-z0-9_.\-]{1,32}')
DEFAULT_USERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'users.txt')
MIN_PASSWORD = 12
# scrypt cost: 2^15 with r = 8 takes 32 MiB and roughly 0.1 s per check
LOG_N, R, P = 15, 8, 1
USER_KEY = 'phosft_user'    # where Guard leaves the signed-in user in the ASGI scope


def hash_password(password, salt=None, log_n=LOG_N, r=R, p=P):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=2 ** log_n, r=r, p=p, maxmem=2 ** 27, dklen=32)
    return f'scrypt${log_n}${r}${p}${salt.hex()}${digest.hex()}'


def check_password(password, stored):
    try:
        scheme, log_n, r, p, salt, _ = stored.split('$')
        if scheme != 'scrypt' or not 10 <= int(log_n) <= 20:
            return False
        candidate = hash_password(password, bytes.fromhex(salt), int(log_n), int(r), int(p))
    except ValueError:
        return False
    return hmac.compare_digest(candidate, stored)


def read_users(path):
    """{name: hash} of a users file; raises ValueError on a line that is neither."""
    users = {}
    with open(path, encoding='utf-8') as file:
        for number, line in enumerate(file, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            name, _, stored = line.partition(':')
            if not USER_PATTERN.fullmatch(name) or not stored.startswith('scrypt$'):
                raise ValueError(f'{path}, line {number}: not a `name:hash` entry (use access.py to add users).')
            users[name] = stored
    return users


def write_users(path, users):
    # Created readable by the owner only; the hashes are slow to attack, not impossible
    temporary = f'{path}.tmp'
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as file:
        file.write('# PhosFT accounts, managed with `python server/access.py`. One `name:hash` per line.\n')
        for name, stored in sorted(users.items()):
            file.write(f'{name}:{stored}\n')
    os.replace(temporary, path)


class Users:
    """The accounts of a users file, read again whenever the file changes."""
    def __init__(self, path):
        self.path = path
        self._users, self._stamp = {}, None
        self._verified = {}                     # name -> (stored hash, keyed digest of the password)
        self._key = secrets.token_bytes(32)     # of this process; the digests are useless elsewhere
        self._dummy = hash_password(secrets.token_urlsafe(16))
        self._lock = threading.Lock()
        self._load()
        if not self._users:
            raise ValueError(f'{path} has no accounts; add one with `python server/access.py add <name>`.')

    def _load(self):
        status = os.stat(self.path)
        stamp = (status.st_mtime_ns, status.st_size)
        if stamp == self._stamp:
            return
        try:
            users = read_users(self.path)
        except (ValueError, OSError) as error:
            # A half-written or broken file while the server runs: keep the accounts it had
            if self._stamp is None:
                raise
            print(f'users file not reloaded: {error}')
            return
        self._users, self._stamp = users, stamp
        self._verified = {name: entry for name, entry in self._verified.items() if users.get(name) == entry[0]}

    def _digest(self, name, password):
        return hmac.new(self._key, f'{name}\0{password}'.encode('utf-8'), 'sha256').digest()

    def known(self, name, password):
        """Whether this password was verified before (cheap). False says nothing about a new one."""
        with self._lock:
            try:
                self._load()
            except OSError:
                return False                    # the file is gone: nobody is let in
            entry = self._verified.get(name)
        return entry is not None and hmac.compare_digest(entry[1], self._digest(name, password))

    def verify(self, name, password):
        """The full check (slow on purpose). An unknown name costs the same time as a wrong password."""
        with self._lock:
            try:
                self._load()
            except OSError:
                return False
            stored = self._users.get(name)
        if not check_password(password, stored or self._dummy) or stored is None:
            return False
        with self._lock:
            self._verified[name] = (stored, self._digest(name, password))
        return True


class Throttle:
    """Failed sign-ins per client and overall, within a sliding window."""
    def __init__(self, per_client=10, overall=200, window=600.0):
        self.per_client, self.overall, self.window = per_client, overall, window
        self._clients, self._all = {}, deque()
        self._lock = threading.Lock()

    def _trim(self, times, now):
        while times and times[0] <= now - self.window:
            times.popleft()

    def wait(self, client):
        """Seconds until this client may try again; 0 when it may now."""
        now = time.monotonic()
        with self._lock:
            self._trim(self._all, now)
            times = self._clients.get(client)
            if times is not None:
                self._trim(times, now)
                if not times:
                    del self._clients[client]
            if times and len(times) >= self.per_client:
                return times[0] + self.window - now
            if len(self._all) >= self.overall:
                return self._all[0] + self.window - now
        return 0.0

    def fail(self, client):
        now = time.monotonic()
        with self._lock:
            if len(self._clients) > 10_000:     # an attack from very many addresses: the overall limit holds
                self._clients.clear()
            self._clients.setdefault(client, deque()).append(now)
            self._all.append(now)


class Guard:
    """ASGI middleware around the whole application; see the top of this file."""
    def __init__(self, app, users=None, max_body=1 << 20, client_ip_header=None, allowed_origins=(), throttle=None):
        self.app = app
        self.users = users
        self.max_body = max_body
        self.client_ip_header = client_ip_header.lower() if client_ip_header else None
        self.allowed_origins = set(allowed_origins)
        self.throttle = throttle or Throttle()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = {name.decode('latin-1').lower(): value.decode('latin-1') for name, value in scope['headers']}
        send = self._with_headers(send, scope, headers)
        method = scope['method']
        changes = method not in ('GET', 'HEAD', 'OPTIONS')

        if changes and self._cross_site(headers):
            return await self._reply(send, 403, 'Requests from other sites are not accepted.')
        length = headers.get('content-length')
        if length is not None and (not length.isdigit() or int(length) > self.max_body):
            return await self._reply(send, 413, 'The request is too large.')

        # A CORS preflight carries no credentials by design; it changes nothing and is answered by the CORS layer
        preflight = method == 'OPTIONS' and 'access-control-request-method' in headers
        if self.users is not None and not preflight:
            client = headers.get(self.client_ip_header) if self.client_ip_header else None
            client = client or (scope['client'][0] if scope.get('client') else 'unknown')
            user, problem = await self._sign_in(headers.get('authorization'), client)
            if problem:
                return await self._reply(send, *problem)
            scope[USER_KEY] = user

        if changes:
            # Read here, with the limit, and handed on: a body without a declared length is counted too
            body, more = bytearray(), True
            while more:
                message = await receive()
                if message['type'] != 'http.request':
                    return                      # the client went away
                body += message.get('body', b'')
                more = message.get('more_body', False)
                if len(body) > self.max_body:
                    return await self._reply(send, 413, 'The request is too large.')
            sent = False

            async def replay():
                nonlocal sent
                if sent:
                    return await receive()
                sent = True
                return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
            receive = replay
        await self.app(scope, receive, send)

    def _cross_site(self, headers):
        origin = headers.get('origin')
        if origin in self.allowed_origins:
            return False
        site = headers.get('sec-fetch-site')
        if site is not None:                    # what the browser itself says about the request's source
            return site not in ('same-origin', 'none')
        if origin is None:                      # not a browser (curl, a script): it had to sign in like anyone
            return False
        hosts = {headers.get('host'), headers.get('x-forwarded-host')} - {None}
        return origin.split('://', 1)[-1] not in hosts

    async def _sign_in(self, authorization, client):
        """(user, None), or (None, (status, message, extra headers))."""
        challenge = [('WWW-Authenticate', 'Basic realm="PhosFT", charset="UTF-8"')]
        name = password = None
        if authorization and authorization[:6].lower() == 'basic ':
            try:
                name, _, password = base64.b64decode(authorization[6:], validate=True).decode('utf-8').partition(':')
            except (binascii.Error, UnicodeDecodeError):
                name = None
        if not name or not USER_PATTERN.fullmatch(name) or len(password) > 1024:
            return None, (401, 'Sign in to use this server.', challenge)
        if self.users.known(name, password):
            return name, None
        wait = self.throttle.wait(client)
        if wait > 0:
            return None, (429, 'Too many failed sign-ins; try again later.', [('Retry-After', str(int(wait) + 1))])
        if await run_in_threadpool(self.users.verify, name, password):
            return name, None
        self.throttle.fail(client)
        print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} failed sign-in as {name} from {client}')
        return None, (401, 'The user name or the password is wrong.', challenge)

    @staticmethod
    def _with_headers(send, scope, request_headers):
        extra = [('X-Content-Type-Options', 'nosniff'), ('X-Frame-Options', 'DENY'),
                 ('Referrer-Policy', 'no-referrer'), ('Cross-Origin-Opener-Policy', 'same-origin'),
                 ('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')]
        if request_headers.get('x-forwarded-proto') == 'https' or scope.get('scheme') == 'https':
            extra.append(('Strict-Transport-Security', 'max-age=31536000'))
        if scope['path'].startswith('/api/'):
            extra.append(('Cache-Control', 'no-store'))     # results and job states are nobody's to keep

        async def wrapped(message):
            if message['type'] == 'http.response.start':
                present = {name.lower() for name, _ in message.get('headers', [])}
                message = dict(message, headers=list(message.get('headers', [])) + [
                    (name.encode('latin-1'), value.encode('latin-1')) for name, value in extra
                    if name.lower().encode('latin-1') not in present])
            await send(message)
        return wrapped

    @staticmethod
    async def _reply(send, status, message, headers=()):
        body = json.dumps({'detail': message}).encode('utf-8')
        await send({'type': 'http.response.start', 'status': status, 'headers': [
            (b'content-type', b'application/json'), (b'content-length', str(len(body)).encode('ascii')),
            *((name.encode('latin-1'), value.encode('latin-1')) for name, value in headers)]})
        await send({'type': 'http.response.body', 'body': body})


def main():
    parser = argparse.ArgumentParser(description='Accounts of the prediction server.')
    parser.add_argument('--users', default=DEFAULT_USERS, help='The users file (default: server/users.txt).')
    commands = parser.add_subparsers(dest='command', required=True)
    add = commands.add_parser('add', help='Add an account, or give an existing one a new password.')
    add.add_argument('name')
    add.add_argument('--generate', action='store_true', help='Make a random password and print it once.')
    commands.add_parser('remove', help='Remove an account.').add_argument('name')
    commands.add_parser('list', help='List the account names.')
    cli = parser.parse_args()

    users = read_users(cli.users) if os.path.exists(cli.users) else {}
    if cli.command == 'list':
        print('\n'.join(sorted(users)) or 'no accounts')
        return
    if not USER_PATTERN.fullmatch(cli.name):
        sys.exit('User names can have letters, digits and _ . - and at most 32 characters.')
    if cli.command == 'remove':
        if users.pop(cli.name, None) is None:
            sys.exit(f'No account {cli.name}.')
        write_users(cli.users, users)
        print(f'Removed {cli.name}. A running server stops accepting the account at its next request.')
        return

    if cli.generate:
        password = secrets.token_urlsafe(18)
    else:
        password = getpass.getpass(f'Password for {cli.name}: ')
        if len(password) < MIN_PASSWORD:
            sys.exit(f'Use at least {MIN_PASSWORD} characters.')
        if getpass.getpass('Again: ') != password:
            sys.exit('The two entries differ.')
    replaced = cli.name in users
    users[cli.name] = hash_password(password)
    write_users(cli.users, users)
    print(f'{"Changed the password of" if replaced else "Added"} {cli.name} in {cli.users}.')
    if cli.generate:
        print(f'Password (shown this once, pass it on over a private channel): {password}')


if __name__ == '__main__':
    main()
