"""Private GitHub Actions wrapper: durable journal writes BEFORE broker POST.
No secrets in repository. Default read-only. Never use alongside Colab submitter.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
REL = 'private/trading_state.json'


def git(root, *args):
    r = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError('Git checkpoint failed: ' + args[0] + '. Stop; inspect remote journal before retrying.')
    return r.stdout.strip()


def verify_head(root):
    if git(root, 'branch', '--show-current') != 'main':
        raise RuntimeError('Cloud runner requires main branch')
    remote = git(root, 'ls-remote', 'origin', 'refs/heads/main').split()
    if len(remote) != 2 or remote[0] != git(root, 'rev-parse', 'HEAD'):
        raise RuntimeError('Remote main differs from local state; stop')


def checkpoint(root):
    verify_head(root)
    git(root, 'add', '--', REL)
    staged = git(root, 'diff', '--cached', '--name-only').splitlines()
    if not staged:
        return
    if staged != [REL]:
        raise RuntimeError('Unexpected staged files; stop')
    git(root, 'commit', '-m', 'Checkpoint paper trading journal')
    git(root, 'push', 'origin', 'HEAD:refs/heads/main')
    verify_head(root)


def durable_writer(original, root, state):
    def write(path, data):
        original(path, data)
        if Path(path).resolve() == state.resolve():
            checkpoint(root)  # synchronous: any failure prevents next broker POST
    return write


def require_private_repo():
    import requests
    repo = os.environ.get('GITHUB_REPOSITORY', '')
    token = os.environ.get('GH_TOKEN', '')
    if os.environ.get('GITHUB_ACTIONS') != 'true' or not token or repo.count('/') != 1:
        raise RuntimeError('Use only the configured private GitHub Actions runner')
    r = requests.get('https://api.github.com/repos/' + repo,
                     headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'},
                     timeout=30, allow_redirects=False)
    if r.status_code != 200 or r.json().get('private') is not True or r.json().get('visibility') != 'private' or r.json().get('default_branch') != 'main':
        raise RuntimeError('Private repository/main verification failed')
    expected = 'https://github.com/' + repo
    origin = git(ROOT, 'remote', 'get-url', 'origin').rstrip('/')
    if origin not in (expected, expected + '.git'):
        raise RuntimeError('Unexpected Git origin')


def run(submit, out):
    require_private_repo()
    verify_head(ROOT)
    state = ROOT / REL
    if not state.is_file() or state.is_symlink():
        raise RuntimeError('Existing private journal missing. Never initialize a replacement.')
    git(ROOT, 'ls-files', '--error-unmatch', REL)
    if git(ROOT, 'status', '--porcelain', '--', REL):
        raise RuntimeError('Local journal not clean; stop')
    if submit and (os.environ.get('ENABLE_PAPER_TRADING') != 'YES' or os.environ.get('PAPER_KILL_SWITCH') != 'OFF'):
        raise RuntimeError('Explicit paper authorization and inactive kill switch required')
    from src import trading_bot as bot
    import run_pipeline
    with patch.object(bot, 'atomic', durable_writer(bot.atomic, ROOT, state)):
        result = run_pipeline.run(state, out, submit)
    # Confirm all successful state mutations have reached private remote.
    verify_head(ROOT)
    if git(ROOT, 'status', '--porcelain', '--', REL):
        raise RuntimeError('Uncommitted journal; stop')
    return result


def self_test():
    # Local bare Git remote: prove remote intent exists before next operation.
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp); remote = base/'remote.git'; work = base/'work'
        git(base, 'init', '--bare', '--initial-branch=main', str(remote))
        git(base, 'clone', str(remote), str(work))
        git(work, 'config', 'user.name', 'Test'); git(work, 'config', 'user.email', 'test@example.invalid')
        p = work/REL; p.parent.mkdir(); p.write_text('{"attempted":false}')
        git(work, 'add', '--', REL); git(work, 'commit', '-m', 'Initial journal'); git(work, 'push', 'origin', 'main')
        def write(path, obj): Path(path).write_text(json.dumps(obj))
        fn = durable_writer(write, work, p)
        fn(p, {'attempted': True})
        assert json.loads(git(remote, 'show', 'main:'+REL))['attempted'] is True
        before = git(remote, 'rev-parse', 'main')
        fn(work/'result.json', {'not_state': True})
        assert git(remote, 'rev-parse', 'main') == before
        with patch(__name__+'.checkpoint', side_effect=RuntimeError('test push failure')):
            try: fn(p, {'attempted': False})
            except RuntimeError: pass
            else: raise AssertionError('Checkpoint failure was swallowed')
        assert json.loads(git(remote, 'show', 'main:'+REL))['attempted'] is True
    print('CLOUD JOURNAL SELF TEST PASSED (remote write-before-return, output isolation, fail closed)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--submit-paper', action='store_true')
    p.add_argument('--out', type=Path, default=Path('run_output'))
    a = p.parse_args()
    if a.self_test: self_test()
    else: run(a.submit_paper, a.out)
