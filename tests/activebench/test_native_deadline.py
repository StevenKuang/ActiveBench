import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.native_deadline import publish_snapshot, validate_snapshot, select_eligible


class Agent:
    def info(self):
        return SimpleNamespace(native_reconstruction='points')

    def export_reconstruction(self, directory):
        np.savez(directory / 'points.npz', points=np.ones((2, 3)))
        (directory / 'native.json').write_text(json.dumps(dict(
            schema_version=1, kind='points', artifact='points.npz', primitives=2,
            sha256=hashlib.sha256((directory / 'points.npz').read_bytes()).hexdigest(),
            source='method_native', additional_training=False,
            coordinate_frame='benchmark_world_y_up_meters')))


def publication(tmp_path, agent=None):
    request = {'input': {'frame': 7}}
    original = copy.deepcopy(request)
    p = publish_snapshot(agent or Agent(), tmp_path, revision=1, request=request,
                         method_name='method', deadline_monotonic_s=10, clock=iter([1., 2.]).__next__)
    assert request == original
    return p


def validate(p, root, **kwargs):
    options = dict(deadline_monotonic_s=10, expected_request={'input': {'frame': 7}},
                   expected_method='method', previous_revision=None, used_paths=set(),
                   received_monotonic_s=3., clock=lambda: 4.)
    options.update(kwargs)
    return validate_snapshot(p, root, **options)


def test_valid_and_selection(tmp_path):
    p = publication(tmp_path)
    r = validate(p, tmp_path)
    assert r['status'] == 'eligible'
    assert select_eligible([r], 10) == r
    assert select_eligible([r], 4)['status'] == 'unavailable'
    assert publication(tmp_path)['status'] == 'error'


@pytest.mark.parametrize('options', [dict(received_monotonic_s=10, clock=lambda: 11), dict(clock=lambda: 10)])
def test_deadline_boundaries(tmp_path, options):
    assert validate(publication(tmp_path), tmp_path, **options)['status'] == 'ineligible'


@pytest.mark.parametrize('options', [dict(previous_revision=1),
    dict(used_paths={'snapshot-000000000001/snapshot.json'}), dict(expected_method='other'),
    dict(expected_request={'input': {'frame': 8}})])
def test_identity_and_reuse(tmp_path, options):
    assert validate(publication(tmp_path), tmp_path, **options)['status'] == 'error'


def test_hash_mutation_and_escape(tmp_path):
    p = publication(tmp_path)
    (tmp_path / p['envelope']).write_text('{}')
    assert validate(p, tmp_path)['status'] == 'error'
    p['envelope'] = '../escape'
    assert validate(p, tmp_path)['status'] == 'error'


@pytest.mark.parametrize('points', [np.empty((0, 3)), np.array([[np.nan, 0, 1]])])
def test_invalid_geometry(tmp_path, points):
    class Invalid(Agent):
        def export_reconstruction(self, directory):
            super().export_reconstruction(directory)
            np.savez(directory / 'points.npz', points=points)
            path = directory / 'native.json'
            receipt = json.loads(path.read_text())
            receipt.update(primitives=len(points), sha256=hashlib.sha256((directory / 'points.npz').read_bytes()).hexdigest())
            path.write_text(json.dumps(receipt))
    assert validate(publication(tmp_path, Invalid()), tmp_path)['status'] == 'error'


def test_unavailable_and_export_error(tmp_path):
    class Missing:
        def info(self):
            return SimpleNamespace(native_reconstruction=None)
    assert publication(tmp_path, Missing())['status'] == 'unavailable'
    class Broken(Agent):
        def export_reconstruction(self, directory):
            raise RuntimeError('retained error')
    p = publication(tmp_path, Broken())
    assert p['status'] == 'error' and 'retained error' in p['reason']


def test_export_finishes_at_deadline(tmp_path):
    p = publish_snapshot(Agent(), tmp_path, revision=1, request={'input': {'frame': 7}},
                         method_name='method', deadline_monotonic_s=10,
                         clock=iter([1., 10.]).__next__)
    assert validate(p, tmp_path, received_monotonic_s=11, clock=lambda: 12)['status'] == 'ineligible'


def test_no_export_started_after_deadline(tmp_path):
    class Never(Agent):
        def export_reconstruction(self, directory):
            raise AssertionError('must not export')
    p = publish_snapshot(Never(), tmp_path, revision=1, request={}, method_name='method',
                         deadline_monotonic_s=10, clock=lambda: 10)
    assert p['status'] == 'unavailable'


def test_export_failure_status_survives_validation(tmp_path):
    class Broken(Agent):
        def export_reconstruction(self, directory):
            raise RuntimeError('original exporter failure')
    result = validate(publication(tmp_path, Broken()), tmp_path)
    assert result['status'] == 'error'
    assert 'original exporter failure' in result['reason']


@pytest.mark.parametrize('changes', [dict(schema='wrong'), dict(revision=True),
    dict(status='unknown'), dict(method_name='other'), dict(request={}), dict(revision=0)])
def test_unavailable_identity_is_validated(tmp_path, changes):
    p = dict(status='unavailable', schema='native_completed_operation_snapshot_v1',
             revision=1, method_name='method', request={'input': {'frame': 7}})
    p.update(changes)
    assert validate(p, tmp_path, previous_revision=0)['status'] == 'error'


@pytest.mark.parametrize('options', [dict(deadline_monotonic_s=True),
    dict(deadline_monotonic_s=float('nan')), dict(received_monotonic_s=True),
    dict(received_monotonic_s=float('inf')), dict(clock=lambda: True)])
def test_invalid_timestamps(tmp_path, options):
    assert validate(publication(tmp_path), tmp_path, **options)['status'] == 'error'


def test_late_publication_leaves_no_directory(tmp_path):
    root = tmp_path / 'absent'
    p = publish_snapshot(Agent(), root, revision=1, request={}, method_name='method',
                         deadline_monotonic_s=10, clock=lambda: 10)
    assert p['status'] == 'unavailable'
    assert not root.exists()


def test_early_acquisition_stop_excludes_validation_during_cleanup():
    from activebench.native_deadline import select_eligible
    records = [dict(status='eligible', revision=1, validated_monotonic_s=3.),
               dict(status='eligible', revision=2, validated_monotonic_s=6.)]
    assert select_eligible(records, 10.)['revision'] == 2
    assert select_eligible(records, 10., acquisition_stopped_monotonic_s=5.)['revision'] == 1
    assert select_eligible(records[1:], 10., acquisition_stopped_monotonic_s=5.)['status'] == 'unavailable'
    assert select_eligible(records, 10., acquisition_stopped_monotonic_s=3.)['status'] == 'unavailable'


class GaussianAgent:
    def __init__(self, scales, *, method='activegs', model='released_online_gaussian_map'):
        self.scales, self.method, self.model = scales, method, model

    def info(self):
        return SimpleNamespace(native_reconstruction='gaussians')

    def export_reconstruction(self, directory):
        from activebench.native import save_gaussians
        return save_gaussians(directory, centers=np.ones((1, 3)),
            scales=np.asarray([self.scales]), rotations=np.asarray([[1., 0., 0., 0.]]),
            opacities=np.ones(1), colors=np.ones((1, 3)),
            metadata=dict(method=self.method, model=self.model))


def gaussian_publication(root, scales, *, method='activegs', receipt_method='activegs',
                         model='released_online_gaussian_map'):
    return publish_snapshot(GaussianAgent(scales, method=receipt_method, model=model), root,
        revision=1, request={'input': {'frame': 7}}, method_name=method,
        deadline_monotonic_s=10, clock=iter([1., 2.]).__next__)


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
def test_activegs_surfel_preserves_zero_axis(tmp_path):
    p = gaussian_publication(tmp_path, [.01, .02, 0.])
    result = validate(p, tmp_path, expected_method='activegs')
    assert result['status'] == 'eligible'
    assert result['envelope_record']['primitive_model'] == 'activegs_surfel_2d_v1'
    with np.load(tmp_path / result['artifact'], allow_pickle=False) as arrays:
        assert arrays['scales'][0, 2] == 0.


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
@pytest.mark.parametrize('scales', [[0., .01, 0.], [.01, -.01, 0.],
                                   [.01, .01, .00001], [.01, .01, -1.]])
def test_activegs_illegal_axes_rejected(tmp_path, scales):
    p = gaussian_publication(tmp_path, scales)
    assert validate(p, tmp_path, expected_method='activegs')['status'] == 'error'


def test_other_method_zero_axis_rejected(tmp_path):
    p = gaussian_publication(tmp_path, [.01, .02, 0.], method='fisherrf')
    assert validate(p, tmp_path, expected_method='fisherrf')['status'] == 'error'


def test_standard_gaussian_positive_axes_accepted(tmp_path):
    p = gaussian_publication(tmp_path, [.01, .02, .03], method='fisherrf')
    result = validate(p, tmp_path, expected_method='fisherrf')
    assert result['status'] == 'eligible'
    assert result['envelope_record']['primitive_model'] == 'gaussian_3d_v1'


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
@pytest.mark.parametrize('changes', [dict(receipt_method='other'), dict(model='other')])
def test_activegs_receipt_identity_required(tmp_path, changes):
    p = gaussian_publication(tmp_path, [.01, .02, 0.], **changes)
    assert p['status'] == 'error'
    assert 'representation identity mismatch' in p['reason']


def test_tampered_primitive_declaration_rejected(tmp_path):
    p = gaussian_publication(tmp_path, [.01, .02, .03], method='fisherrf')
    path = tmp_path / p['envelope']
    envelope = json.loads(path.read_text())
    envelope['primitive_model'] = 'activegs_surfel_2d_v1'
    path.write_text(json.dumps(envelope))
    p['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert validate(p, tmp_path, expected_method='fisherrf')['status'] == 'error'
