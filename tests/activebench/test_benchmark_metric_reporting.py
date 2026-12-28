"""Opt-in metric reporting retains every frozen campaign cell."""
import csv
import json
import sys
import types

import pytest

from activebench.campaign_summary import write_results
from activebench.configuration import write_json


def setup_metric_api(monkeypatch):
    calls = []
    module = types.ModuleType('activebench.eval.benchmark_metrics')
    module.METRIC_FIELDS = ('coverage_fraction', 'benchmark_metrics')
    def collect(episode, status, policy, **kwargs):
        calls.append((episode, status, policy, kwargs))
        state = 'completed' if status.get('acquisition') == 'completed' else 'unavailable'
        return {key: {'status': state, 'reason': None if state == 'completed' else 'missing'}
                for key in ('coverage', 'collisions', 'dynamic_view', 'depth', 'trajectory')}
    module.collect_episode_metrics = collect
    module.flatten_metrics = lambda sections: {'coverage_fraction': .5 if sections['coverage']['status'] == 'completed' else None,
                                              'benchmark_metrics': sections}
    module.report_markdown = lambda result: '# Metrics\n\n%d cells\n' % result['denominator']
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def recipe():
    return {'offline_backend': 'gsplat', 'roster': [
        {'key': 'room__d0__s0__random'},
        {'key': 'room__d0__s0__activegs'},
        {'key': 'gs__d0__s0__magician', 'unsupported_reason': 'mesh required'}]}


@pytest.mark.parametrize('direct', [False, True])
def test_metrics_collect_all_cells_and_canonical_csv(tmp_path, monkeypatch, direct):
    calls = setup_metric_api(monkeypatch)
    frozen = recipe()
    frozen.update(benchmark_metrics={'schema': 'test'}, assets_dir=str(tmp_path/'assets'),
                  scene_configs={'room': {'habitat': {'scene_path': 'room.glb'}}})
    campaign = tmp_path if direct else tmp_path/'runs'
    output = tmp_path/'report' if direct else tmp_path
    write_json(campaign/'cells/room__d0__s0__random/status.json', {'acquisition': 'completed'})
    write_json(campaign/'cells/room__d0__s0__activegs/status.json', {'acquisition': 'failed'})
    args = {'campaign_root': campaign, 'output_dir': output} if direct else {}
    summary = write_results(tmp_path, frozen, **args)
    result = json.loads((output/'results.json').read_text())
    assert len(calls) == result['denominator'] == len(result['rows']) == 3
    assert calls[0][3]['surface_path'] == tmp_path/'assets/surface/room.npz'
    assert calls[0][3]['scene_path'] == 'room.glb'
    assert calls[0][3]['coverage_path'] == campaign/'offline/room__d0__s0/random/coverage.json'
    counts = result['benchmark_metrics_group_counts']['coverage']
    assert counts == {'denominator': 3, 'status_counts': {'completed': 1, 'unavailable': 2}}
    with (output/'results.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(rows[0]['benchmark_metrics']) == result['rows'][0]['benchmark_metrics']
    assert rows[0]['benchmark_metrics'].startswith('{"collisions":')
    assert (output/'results.md').read_text() == '# Metrics\n\n3 cells\n'
    assert summary['report_markdown'] == str(output/'results.md')


def test_legacy_recipe_does_not_import_or_report_metrics(tmp_path, monkeypatch):
    # No module import or collector call is allowed when the opt-in is absent.
    monkeypatch.setitem(sys.modules, 'activebench.eval.benchmark_metrics', None)
    result = write_results(tmp_path, recipe())
    payload = json.loads((tmp_path/'results.json').read_text())
    assert 'benchmark_metrics_policy' not in payload
    assert all('benchmark_metrics' not in row for row in payload['rows'])
    assert 'report_markdown' not in result
    assert not (tmp_path/'results.md').exists()


def test_report_conflict_prevalidated_before_result_writes(tmp_path, monkeypatch):
    setup_metric_api(monkeypatch)
    frozen = dict(recipe(), benchmark_metrics={'schema': 'test'})
    (tmp_path/'results.md').write_text('preserve prior report')
    with pytest.raises(ValueError, match='refusing overwrite'):
        write_results(tmp_path, frozen)
    assert not (tmp_path/'results.csv').exists()
    assert not (tmp_path/'results.json').exists()
    assert (tmp_path/'results.md').read_text() == 'preserve prior report'
