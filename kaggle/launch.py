"""One private, version-pinned Kaggle T4 job. Offline prepare needs only Python."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory

MACHINE = 'NvidiaTeslaT4'


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def prepare(src, owner, dest, internet=False):
    """Build from one reviewed file only. Never copy a project directory."""
    check(re.fullmatch(r'[A-Za-z0-9_-]+', owner), 'Invalid owner')
    check(src.suffix in ('.py', '.ipynb') and not src.is_symlink(),
          'Supply a standalone .py or .ipynb file')
    notebook = src.suffix == '.ipynb'
    body = src.read_text(encoding='utf-8')
    if notebook:
        cells = []
        for cell in json.loads(body)['cells']:
            kind = cell['cell_type']
            if kind not in ('code', 'markdown'):
                continue
            c = dict(cell_type=kind, source=''.join(cell['source']), metadata={})
            if kind == 'code':
                c.update(outputs=[], execution_count=None)
            cells.append(c)
        body = json.dumps(dict(nbformat=4, nbformat_minor=4, metadata={}, cells=cells))
    else:
        compile(body, src.name, 'exec')
    check(not re.search(r'KAGGLE_(?:API_TOKEN|KEY)|KGAT_[a-zA-Z0-9_-]{10,}|'
                        r'(?:OPENAI_API_KEY|MODAL_TOKEN_SECRET|HF_TOKEN)|'
                        r'\b(?:sk-|hf_|ghp_)[a-zA-Z0-9_-]{20,}|BEGIN .*PRIVATE KEY', body),
          'Remove credential references or possible secrets from the source')
    tag = secrets.token_hex(6)
    metadata = dict(id=f'{owner}/mirage-vision-{tag}', title=f'Mirage Vision {tag}',
                    code_file='study'+src.suffix, language='python',
                    kernel_type='notebook' if notebook else 'script',
                    is_private=True, enable_gpu=True, enable_tpu=False,
                    enable_internet=bool(internet), machine_shape=MACHINE,
                    dataset_sources=[], competition_sources=[], kernel_sources=[])
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (dest / metadata['code_file']).write_text(body, encoding='utf-8')
    (dest / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Code SHA256', hashlib.sha256(body.encode()).hexdigest(), flush=True)
    return metadata['id']


def authenticate(env_file, temp):
    if env_file:
        from dotenv import dotenv_values
        config = dotenv_values(env_file, interpolate=False)
        for key in ('KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY'):
            if config.get(key):
                os.environ[key] = config[key].strip()
    token = os.environ.get('KAGGLE_API_TOKEN')
    if token:
        os.environ.pop('KAGGLE_USERNAME', None)
        os.environ.pop('KAGGLE_KEY', None)
    check(token or (os.getenv('KAGGLE_USERNAME') and os.getenv('KAGGLE_KEY')),
          'Set KAGGLE_API_TOKEN in the environment or supply --env-file PATH')
    # Avoid accidental fallback to another account's saved OAuth session.
    os.environ.update(HOME=str(temp), KAGGLE_CONFIG_DIR=str(temp / 'config'))
    from kaggle import api  # official package authenticates upon import
    if not api.config_values.get(api.CONFIG_NAME_AUTH_METHOD):
        api.authenticate()
    owner = api.config_values.get(api.CONFIG_NAME_USER)
    check(owner and api.config_values.get(api.CONFIG_NAME_AUTH_METHOD),
          'Kaggle authentication failed')
    if not token:
        api.kernels_list(mine=True, page_size=1)
    return api, owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('whoami')
    for action in ('prepare', 'push'):
        cmd = actions.add_parser(action)
        cmd.add_argument('source', type=Path)
        cmd.add_argument('--internet', action='store_true', help='Allow Internet in the remote job')
        if action == 'prepare':
            cmd.add_argument('owner')
            cmd.add_argument('dest', type=Path)
        else:
            cmd.add_argument('--seconds', default=3600, type=int)
    for action in ('status', 'output'):
        cmd = actions.add_parser(action)
        cmd.add_argument('ref', help='OWNER/SLUG/VERSION printed after push')
        if action == 'output':
            cmd.add_argument('dest', type=Path)
    opts = parser.parse_args()
    if opts.action == 'prepare':
        print(prepare(opts.source, opts.owner, opts.dest, opts.internet))
        return
    with TemporaryDirectory() as work:
        api, owner = authenticate(opts.env_file, Path(work))
        if opts.action == 'whoami':
            print(owner)
        elif opts.action == 'push':
            check(1 <= opts.seconds <= 43200, 'Use 1 to 43200 seconds')
            folder = Path(work) / 'upload'
            ref = prepare(opts.source, owner, folder, opts.internet)
            print('Requesting private GPU run', ref, flush=True)
            result = api.kernels_push(str(folder), timeout=str(opts.seconds), acc=MACHINE)
            check(result and not result.error and result.version_number,
                  'Kaggle did not confirm a version. Check account quota and My Code before retrying.')
            print(f'{ref}/{result.version_number}')
        else:
            check(re.fullmatch(re.escape(owner)+r'/[a-zA-Z0-9_-]+/[1-9][0-9]*', opts.ref),
                  'Use your own OWNER/SLUG/VERSION')
            status = api.kernels_status(opts.ref).status.name
            print(status)
            if opts.action == 'output':
                check(status in ('COMPLETE', 'ERROR'), 'Wait for completion')
                opts.dest.mkdir(mode=0o700, parents=True, exist_ok=False)
                files, _ = api.kernels_output(opts.ref, str(opts.dest), page_size=200)
                print(f'Downloaded {len(files)} files including any available log')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Keep signed URLs, request data, credentials and remote log texts private.
        code = getattr(getattr(exc, 'response', None), 'status_code', '')
        raise SystemExit(f'{type(exc).__name__} {code}. Check inputs, login, network, '
                         'verification and available GPU quota before retrying.') from None
