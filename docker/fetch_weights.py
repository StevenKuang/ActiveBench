#!/usr/bin/env python3
"""Stage the weights that the evaluator and the baselines read from the data directory.

    python docker/fetch_weights.py [--data /data] [--check] [NAME ...]

NAME is `evaluator` (default) or a baseline directory of docker/methods (r3con, activegs, activegamer, trace,
magician; fisherrf and gavis need no weights). Every file is declared in docker/methods/NAME/weights.json
with its size, sha256, target and terms, and is staged at DATA/methods/NAME/TARGET, where the images look for it.
No weight is part of an image.

- A file with a direct public address is downloaded and checked (the AlexNet weights of torchvision that the
  evaluator's LPIPS and four baselines load: 244 MB, once; further copies are links to the first).
- A file its authors distribute through a shared folder is not downloaded: the tool prints where it comes from,
  its sha256 and where to put it, and checks it once it is there. Read the terms it prints; some weights may not
  be passed on.

--check downloads nothing and reports what is staged. Exit status 1 when a required file is absent or differs.
Standard library only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
DIRECT = ('https://download.pytorch.org/',)          # addresses that serve the file itself
# The evaluator's LPIPS reads the file R3CON's declaration names (TORCH_HOME of the images links to it),
# and TRACE reads R3CON's copy too: both are staged in R3CON's directory.
STAGED_IN = {'evaluator': 'r3con', 'trace': 'r3con'}
DECLARED_IN = {'evaluator': 'r3con'}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b''):
            digest.update(chunk)
    return digest.hexdigest()


def state(path, entry):
    if not path.is_file():
        return 'absent'
    if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
        return 'differs'
    return 'ok'


def download(url, target, entry):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.download')
    digest, received = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={'User-Agent': 'activebench-fetch-weights'})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as handle:
            for chunk in iter(lambda: response.read(1 << 20), b''):
                handle.write(chunk)
                digest.update(chunk)
                received += len(chunk)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit('%s: %s. Run the command again, or put the file at %s yourself.' % (url, exc, target))
    if received != entry['bytes'] or digest.hexdigest() != entry['sha256']:
        temporary.unlink(missing_ok=True)
        raise SystemExit('%s: fetched %d bytes with sha256 %s; declared are %d bytes with sha256 %s. Nothing was '
                         'staged.' % (url, received, digest.hexdigest(), entry['bytes'], entry['sha256']))
    os.replace(temporary, target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('names', nargs='*', default=['evaluator'], metavar='NAME')
    parser.add_argument('--data', type=Path, default=Path('/data'), help='the data directory (default /data)')
    parser.add_argument('--check', action='store_true', help='download nothing; report what is staged')
    args = parser.parse_args(argv)
    staged, missing = {}, 0
    for name in args.names:
        declaration = HERE / 'methods' / DECLARED_IN.get(name, name) / 'weights.json'
        if not declaration.is_file():
            raise SystemExit('unknown name %s: no %s' % (name, declaration))
        entries = json.loads(declaration.read_text())
        if not entries:
            print('%s: needs no weights' % name)
        for entry in entries:
            target = args.data / 'methods' / STAGED_IN.get(name, name) / entry['target']
            label = '%s: %s (%.1f MB)' % (name, entry['id'], entry['bytes'] / 1e6)
            found = state(target, entry)
            if found == 'differs':
                print('%s DIFFERS from the declared sha256 %s at %s; not replaced' % (label, entry['sha256'], target))
                missing += 1
                continue
            if found == 'absent' and not args.check:
                url, twin = entry.get('public_url', ''), staged.get(entry['sha256'])
                # Methods installed in separate invocations may share the same
                # checkpoint. Trust the candidate only after checking its bytes.
                if twin is None:
                    for folder in sorted((args.data / 'methods').glob('*')):
                        other = folder / entry['target']
                        if (other != target and other.is_file() and not other.is_symlink()
                                and other.resolve().is_relative_to((args.data / 'methods').resolve())
                                and state(other, entry) == 'ok'):
                            twin = other
                            break
                if target.is_symlink():
                    raise SystemExit(f'Broken weight link at {target}. Inspect it before reinstalling.')
                if twin is not None:       # the same bytes are staged already for another name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(os.path.relpath(twin, target.parent), target)
                    found = 'ok'
                elif url.startswith(DIRECT):
                    print('%s: downloading %s' % (label, url), flush=True)
                    download(url, target, entry)
                    found = 'ok'
            if found == 'ok':
                staged.setdefault(entry['sha256'], target)
                print('%s ok at %s' % (label, target))
                continue
            required = entry.get('required', True)
            missing += 1 if required else 0
            print('%s %s at %s' % (label, 'is not staged' if required else 'is not staged (optional)', target))
            print('    from:   %s' % entry.get('public_url', 'see docker/methods/%s/README.md' % name))
            if entry.get('public_url_note'):
                print('            %s' % entry['public_url_note'])
            print('    sha256: %s' % entry['sha256'])
            print('    terms:  %s' % entry.get('license', 'see the source'))
    return 1 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
