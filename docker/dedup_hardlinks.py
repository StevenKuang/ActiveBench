#!/usr/bin/env python3
"""Hard-link byte-identical files across environment prefixes inside one image layer.

    python3 docker/dedup_hardlinks.py --receipt OUT.json DIR...

Only regular files of at least --min-bytes with identical content (BLAKE2b), mode, uid and gid
are linked; contents, paths and permissions are unchanged, so every environment sees exactly the
bytes it was built with. Python sources (*.py) are skipped: hard links share one mtime, and a
changed source mtime would invalidate the matching __pycache__ entries. Must run in the same
layer that created the files (a later layer cannot shrink a lower one).
"""
import argparse
import collections
import hashlib
import json
import os
import sys


def digest(path):
    h = hashlib.blake2b(digest_size=32)
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--receipt', required=True)
    ap.add_argument('--min-bytes', type=int, default=64 * 1024)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    candidates = collections.defaultdict(list)
    total = 0
    for top in args.dirs:
        for root, _, files in os.walk(top):
            for name in files:
                path = os.path.join(root, name)
                st = os.lstat(path)
                if not os.path.isfile(path) or os.path.islink(path):
                    continue
                total += st.st_size if st.st_nlink == 1 else 0
                if st.st_size >= args.min_bytes and not name.endswith('.py'):
                    candidates[(st.st_size, st.st_mode, st.st_uid, st.st_gid, st.st_dev)].append((path, st.st_ino))
    linked = saved = groups = 0
    largest = []
    for (size, mode, uid, gid, dev), items in candidates.items():
        if len({ino for _, ino in items}) < 2:
            continue
        by_hash = collections.defaultdict(list)
        for path, ino in items:
            by_hash[digest(path)].append((path, ino))
        for _, same in by_hash.items():
            keep_path, keep_ino = same[0]
            others = [(p, i) for p, i in same[1:] if i != keep_ino]
            seen = set()
            others = [(p, i) for p, i in others if not (i in seen or seen.add(i))]
            if not others:
                continue
            groups += 1
            for path, _ in others:
                if not args.dry_run:
                    tmp = path + '.dedup-tmp'
                    os.link(keep_path, tmp)
                    os.replace(tmp, path)
                linked += 1
            saved += size * len(others)
            largest.append((size * len(others), size, len(others) + 1, keep_path))
    largest.sort(reverse=True)
    receipt = {'schema': 'activebench_image_dedup_v1', 'dirs': args.dirs, 'min_bytes': args.min_bytes,
               'rule': 'identical blake2b-256 content, mode, uid, gid; *.py skipped; hard links',
               'dry_run': args.dry_run, 'scanned_bytes': total, 'groups': groups, 'linked_files': linked,
               'saved_bytes': saved,
               'largest': [{'saved_bytes': s, 'size': z, 'copies': n, 'kept': p} for s, z, n, p in largest[:40]]}
    with open(args.receipt, 'w') as fh:
        json.dump(receipt, fh, indent=1)
    print('dedup: %d groups, %d files linked, %.2f GiB saved of %.2f GiB'
          % (groups, linked, saved / 2**30, total / 2**30))
    return 0


if __name__ == '__main__':
    sys.exit(main())
