"""Packaged files published with cleaned metadata (activebench.file_identity, scenes/cleaned_files.json).

The numeric content digest ignores strings and keeps numbers; a published file stands for the paper's sha256 only
where the checkout's table lists it for that path with that sha256 and that content digest; the collision proxy
loader and the scene binding accept such a proxy and refuse everything else; and the scene files of this checkout
are either the paper's files or their listed published versions.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from activebench import file_identity
from activebench.collision import FrozenVoxelCollider, SCHEMA
from activebench.file_identity import content_digest, matches

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proxy(path, source, recipe=None, states=None):
    states = np.zeros((4, 3, 5), np.uint8) + 1 if states is None else states
    recipe = recipe or {'qualified_for_runtime': True, 'unknown_blocked': True, 'body_radius_m': .15,
                        'contact_margin_m': .005}
    with Path(path).open('xb') as handle:
        np.savez_compressed(handle, schema=np.asarray(SCHEMA), states=states, origin=np.zeros(3),
                            voxel_size=np.asarray(.25), source=np.asarray(json.dumps(source, sort_keys=True)),
                            proxyrecipe=np.asarray(json.dumps(recipe, sort_keys=True)))
    return sha(path)


def checkout(tmp_path, entries):
    (tmp_path / 'scenes').mkdir(exist_ok=True)
    (tmp_path / 'scenes/cleaned_files.json').write_text(json.dumps(dict(
        schema=file_identity.TABLE_SCHEMA, content_digest=file_identity.SCHEME, files=entries)))


def test_the_content_digest_keeps_numbers_and_ignores_strings(tmp_path):
    a, b, c = tmp_path / 'a.npz', tmp_path / 'b.npz', tmp_path / 'c.npz'
    proxy(a, {'scene_path': '/machine/one/scene.glb', 'clean_static_gt': True})
    proxy(b, {'scene_path': '${HABITAT_SIM_ROOT}/scene.glb', 'clean_static_gt': True}, recipe={'note': 'other'})
    states = np.zeros((4, 3, 5), np.uint8) + 1
    states[0, 0, 0] = 2
    proxy(c, {'scene_path': '/machine/one/scene.glb'}, states=states)
    assert sha(a) != sha(b) and content_digest(a) == content_digest(b) != content_digest(c)
    for suffix, write in (('.json', json.dumps), ('.yaml', json.dumps)):
        first, second, third = (tmp_path / ('%s%s' % (name, suffix)) for name in 'xyz')
        first.write_text(write({'path': '/machine/one/b.npz', 'n': 3, 'f': .5, 'ok': True, 'l': [1, 'x']}))
        second.write_text(write({'path': 'b.npz', 'n': 3, 'f': .5, 'ok': True, 'l': [1, 'y']}))
        third.write_text(write({'path': 'b.npz', 'n': 3, 'f': .5, 'ok': 1, 'l': [1, 'y']}))
        assert content_digest(first) == content_digest(second) != content_digest(third)
    with pytest.raises(ValueError, match='no content digest'):
        content_digest(tmp_path / 'a.txt')


def test_a_published_file_stands_for_the_paper_file_only_as_listed(tmp_path):
    paper_dir = tmp_path / 'paper'
    paper_dir.mkdir()
    paper = paper_dir / 'p.npz'
    paper_sha = proxy(paper, {'scene_path': '/machine/one/scene.glb'})
    target = tmp_path / 'scenes/room/collision/p.npz'
    target.parent.mkdir(parents=True)
    published_sha = proxy(target, {'scene_path': '${HABITAT_SIM_ROOT}/scene.glb'})
    entry = dict(path='scenes/room/collision/p.npz', paper_sha256=paper_sha, sha256=published_sha,
                 content_digest=content_digest(paper))
    assert matches(target, paper_sha) is None                                  # no table: refused
    checkout(tmp_path, [entry])
    record = matches(target, paper_sha)
    assert record['sha256'] == published_sha and record['content_digest'] == content_digest(target)
    assert matches(paper, paper_sha) == {'sha256': paper_sha}                 # the paper's bytes, anywhere
    assert matches(target, 'f' * 64) is None                                  # another identity
    checkout(tmp_path, [dict(entry, content_digest='0' * 64)])
    assert matches(target, paper_sha) is None                                 # content digest must agree
    checkout(tmp_path, [dict(entry, path='scenes/other/collision/p.npz')])
    assert matches(target, paper_sha) is None                                 # listed for another path
    checkout(tmp_path, [dict(entry, sha256='e' * 64)])
    assert matches(target, paper_sha) is None                                 # other published bytes


def test_the_proxy_loader_accepts_a_listed_published_proxy_and_records_it(tmp_path):
    paper = tmp_path / 'paper.npz'
    paper_sha = proxy(paper, {'scene_path': '/machine/one/scene.glb'})
    target = tmp_path / 'scenes/room/collision/p.npz'
    target.parent.mkdir(parents=True)
    published_sha = proxy(target, {'scene_path': '${HABITAT_SIM_ROOT}/scene.glb'})
    with pytest.raises(ValueError, match='hash mismatch'):
        FrozenVoxelCollider.load(target, paper_sha)
    checkout(tmp_path, [dict(path='scenes/room/collision/p.npz', paper_sha256=paper_sha, sha256=published_sha,
                             content_digest=content_digest(paper))])
    collider = FrozenVoxelCollider.load(target, paper_sha)
    reference = FrozenVoxelCollider.load(paper, paper_sha)
    np.testing.assert_array_equal(collider.states, reference.states)
    assert collider.sha256 == published_sha and 'cleaned_metadata' not in reference.metadata
    assert collider.metadata['cleaned_metadata']['paper_sha256'] == paper_sha
    assert collider.metadata['source'] == {'scene_path': '${HABITAT_SIM_ROOT}/scene.glb'}
    with pytest.raises(ValueError, match='hash mismatch'):
        FrozenVoxelCollider.load(target, 'a' * 64)


def test_the_scene_binding_expands_path_roots_and_keeps_absolute_paths(tmp_path, monkeypatch):
    from activebench.realtime_runner import proxy_scene_binding
    sim = tmp_path / 'sim'
    scene = sim / 'data/scene.glb'
    scene.parent.mkdir(parents=True)
    scene.write_bytes(b'glb')
    monkeypatch.setenv('HABITAT_SIM_ROOT', str(sim))
    files = {str(scene.resolve()): 'digest'}
    published = {'scene_files': {'${HABITAT_SIM_ROOT}/data/scene.glb': 'digest'},
                 'scene_path': '${HABITAT_SIM_ROOT}/data/scene.glb'}
    assert proxy_scene_binding(published, files, scene) == 'relocated_root_v1'
    exact = {'scene_files': dict(files), 'scene_path': str(scene.resolve())}
    assert proxy_scene_binding(exact, files, scene) == 'exact_path_v1'
    with pytest.raises(ValueError, match='identities differ'):
        proxy_scene_binding(dict(published, scene_files={'${HABITAT_SIM_ROOT}/data/scene.glb': 'other'}),
                            files, scene)
    with pytest.raises(ValueError):
        proxy_scene_binding(dict(published, scene_files={'${NOT_A_ROOT_XYZ}/data/scene.glb': 'digest'}),
                            files, scene)


def test_the_scene_files_of_this_checkout_are_the_paper_files_or_their_listed_published_versions():
    table = json.loads((ROOT / file_identity.TABLE).read_text())
    assert table['schema'] == file_identity.TABLE_SCHEMA and table['content_digest'] == file_identity.SCHEME
    kinds = {}
    for entry in table['files']:
        path = ROOT / entry['path']
        actual = sha(path)
        assert actual in (entry['paper_sha256'], entry['sha256']), entry['path']
        assert content_digest(path) == entry['content_digest'], entry['path']
        assert matches(path, entry['paper_sha256']) is not None, entry['path']
        kinds.setdefault('paper' if actual == entry['paper_sha256'] else 'published', []).append(entry['path'])
    # a checkout holds one or the other: the development repository the paper's files, a release the published ones
    assert len(kinds) == 1 and len(table['files']) == 36
