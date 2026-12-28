import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.native_final import export_final_gaussians


class GaussianAgent:
    def __init__(self, *, scales=(1., 1., 1.), method='activegamer'):
        self.scales = scales
        self.method = method
        self.exports = 0

    def info(self):
        return SimpleNamespace(native_reconstruction='gaussians')

    def export_reconstruction(self, directory):
        from activebench.native import save_gaussians
        self.exports += 1
        return save_gaussians(directory, centers=np.array([[0., 0., 1.]]),
            scales=np.array([self.scales]), rotations=np.array([[1., 0., 0., 0.]]),
            opacities=np.array([.8]), colors=np.array([[1.2, -.2, .5]]),
            metadata=dict(method=self.method, model='released_online_gaussian_map'))


def export(tmp_path, agent=None, **options):
    arguments = dict(method_name='activegamer', acquisition_deadline_monotonic_s=10.,
        last_completed_operation=dict(request={'request_id': 7},
            started_monotonic_s=1., completed_monotonic_s=9.),
        clock=iter([11., 12.]).__next__)
    arguments.update(options)
    return export_final_gaussians(agent or GaussianAgent(), tmp_path / 'final', **arguments)


def test_one_final_export_preserves_model_and_timing(tmp_path):
    agent = GaussianAgent()
    operation = dict(request={'request_id': 7}, started_monotonic_s=1., completed_monotonic_s=9.)
    before = copy.deepcopy(operation)
    result = export(tmp_path, agent, last_completed_operation=operation)
    assert result['status'] == 'exported'
    assert agent.exports == 1
    assert operation == before
    assert result['last_completed_operation'] == operation
    assert result['export_begin_monotonic_s'] == 11.
    assert result['export_end_monotonic_s'] == 12.
    assert result['export_wall_time_s'] == 1.
    assert result['operation_completed_after_deadline'] is False
    assert result['model_computation_completed_before_deadline'] is True
    assert result['additional_training'] is False
    assert result['acquisition_credit'] is result['online_credit'] is False
    assert result['primitive_model'] == 'gaussian_3d_v1'
    assert json.loads((tmp_path / 'final/export.json').read_text()) == result
    with np.load(tmp_path / 'final/gaussians.npz') as model:
        np.testing.assert_allclose(model['sh0'][:, 0] * .28209479177387814 + .5,
                                   [[1.2, -.2, .5]], atol=1e-6)


def test_existing_output_never_reexported_or_overwritten(tmp_path):
    agent = GaussianAgent()
    first = export(tmp_path, agent)
    files = {p.name: p.read_bytes() for p in (tmp_path / 'final').iterdir()}
    second = export(tmp_path, agent)
    assert first['status'] == 'exported'
    assert second['status'] == 'error' and second['export_attempted'] is False
    assert agent.exports == 1
    assert files == {p.name: p.read_bytes() for p in (tmp_path / 'final').iterdir()}


@pytest.mark.parametrize('kind', [None, 'points', 'voxels'])
def test_non_gaussian_navigation_maps_are_not_exported(tmp_path, kind):
    class NonGaussian:
        def info(self):
            return dict(native_reconstruction=kind)

        def export_reconstruction(self, directory):
            raise AssertionError('navigation or point maps must not be exported')

    result = export(tmp_path, NonGaussian(), method_name='magician')
    assert result['status'] == 'unavailable'
    assert result['export_attempted'] is False
    assert not (tmp_path / 'final').exists()


def test_missing_gaussian_exporter_is_unavailable_without_directory(tmp_path):
    result = export(tmp_path, SimpleNamespace(info=lambda: dict(native_reconstruction='gaussians')))
    assert result['status'] == 'unavailable' and result['export_attempted'] is False
    assert not (tmp_path / 'final').exists()


def test_exporter_error_and_partial_artifacts_are_preserved(tmp_path):
    class Broken(GaussianAgent):
        def export_reconstruction(self, directory):
            self.exports += 1
            (directory / 'partial').write_text('failure operands')
            raise RuntimeError('original exporter failure')

    agent = Broken()
    result = export(tmp_path, agent)
    assert result['status'] == 'error' and result['export_attempted'] is True
    assert 'original exporter failure' in result['reason']
    assert (tmp_path / 'final/partial').read_text() == 'failure operands'
    assert json.loads((tmp_path / 'final/export.json').read_text()) == result
    assert export(tmp_path, agent)['export_attempted'] is False
    assert agent.exports == 1


@pytest.mark.parametrize('completed', [10., 13.])
def test_late_computation_never_gets_online_credit(tmp_path, completed):
    result = export(tmp_path, last_completed_operation=dict(
        started_monotonic_s=1., completed_monotonic_s=completed),
        clock=iter([14., 15.]).__next__)
    assert result['status'] == 'exported'
    assert result['operation_completed_after_deadline'] is True
    assert result['model_computation_completed_before_deadline'] is False
    assert result['online_credit'] is False


def test_interrupted_operation_is_preserved_and_not_deadline_qualified(tmp_path):
    interrupted = dict(request={'request_id': 8}, started_monotonic_s=9.,
                       interrupted_monotonic_s=11., reason='scene_query_cancelled')
    result = export(tmp_path, interrupted_operation=interrupted)
    assert result['status'] == 'exported'
    assert result['interrupted_operation'] == interrupted
    assert result['state_scope'] == 'state_at_owner_shutdown'
    assert result['model_computation_completed_before_deadline'] is False
    assert result['online_credit'] is False


def test_unknown_deadline_and_operation_remain_unknown(tmp_path):
    result = export(tmp_path, acquisition_deadline_monotonic_s=None,
                    last_completed_operation=None)
    assert result['status'] == 'exported'
    assert result['operation_completed_after_deadline'] is None
    assert result['model_computation_completed_before_deadline'] is None
    assert result['online_credit'] is False


@pytest.mark.parametrize('options', [
    dict(acquisition_deadline_monotonic_s=True),
    dict(acquisition_deadline_monotonic_s=float('nan')),
    dict(clock=lambda: True),
    dict(last_completed_operation={'completed_monotonic_s': float('inf')}),
    dict(last_completed_operation={'started_monotonic_s': 4., 'completed_monotonic_s': 3.}),
    dict(last_completed_operation={'completed_monotonic_s': 12.}),
    dict(interrupted_operation={'started_monotonic_s': 'bad'}),
    dict(last_completed_operation={'request': object()}),
    dict(method_name=object()),
])
def test_invalid_timing_fails_before_export_without_creating_directory(tmp_path, options):
    agent = GaussianAgent()
    result = export(tmp_path, agent, **options)
    assert result['status'] == 'error' and result['export_attempted'] is False
    assert agent.exports == 0
    assert not (tmp_path / 'final').exists()
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('change', ['hash', 'escape', 'nonfinite', 'training', 'kind', 'metadata'])
def test_invalid_native_payload_retained_as_error(tmp_path, change):
    class Tampered(GaussianAgent):
        def export_reconstruction(self, directory):
            super().export_reconstruction(directory)
            path = directory / 'native.json'
            record = json.loads(path.read_text())
            if change == 'hash':
                record['sha256'] = '0' * 64
            elif change == 'escape':
                record['artifact'] = '../gaussians.npz'
            elif change == 'training':
                record['additional_training'] = True
            elif change == 'kind':
                record['kind'] = 'points'
            elif change == 'metadata':
                record['extra'] = float('nan')
            elif change == 'nonfinite':
                with np.load(directory / 'gaussians.npz') as archive:
                    values = dict(archive)
                values['centers'][:] = np.nan
                np.savez(directory / 'gaussians.npz', **values)
                record['sha256'] = hashlib.sha256((directory / 'gaussians.npz').read_bytes()).hexdigest()
            path.write_text(json.dumps(record))

    result = export(tmp_path, Tampered())
    assert result['status'] == 'error' and result['export_attempted'] is True
    assert (tmp_path / 'final/native.json').exists()
    assert json.loads((tmp_path / 'final/export.json').read_text()) == result


@pytest.mark.archived_entry     # rows of the first ActiveGS adapters (activebench.entry_tables_archive)
def test_activegs_surfel_export_keeps_zero_thickness(tmp_path):
    result = export(tmp_path, GaussianAgent(scales=(1., 2., 0.), method='activegs'),
                    method_name='activegs-zero-step-fix1')
    assert result['status'] == 'exported'
    assert result['primitive_model'] == 'activegs_surfel_2d_v1'
    with np.load(tmp_path / 'final/gaussians.npz') as model:
        assert model['scales'][0, 2] == 0


def test_standard_gaussian_cannot_disguise_zero_scale_as_surfel(tmp_path):
    result = export(tmp_path, GaussianAgent(scales=(1., 2., 0.)))
    assert result['status'] == 'error'
    assert 'nonpositive scales' in result['reason']


def test_symlink_output_refused_without_export(tmp_path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (tmp_path / 'final').symlink_to(elsewhere, target_is_directory=True)
    agent = GaussianAgent()
    result = export(tmp_path, agent)
    assert result['status'] == 'error' and result['export_attempted'] is False
    assert not list(elsewhere.iterdir())
    assert agent.exports == 0


def test_invalid_export_end_preserves_failure(tmp_path):
    result = export(tmp_path, clock=iter([12., 11.]).__next__)
    assert result['status'] == 'error' and result['export_attempted'] is True
    assert (tmp_path / 'final/gaussians.npz').exists()
    assert json.loads((tmp_path / 'final/export.json').read_text()) == result
