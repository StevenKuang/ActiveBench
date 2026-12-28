"""A terminal model stays separate from deadline snapshots and common training."""
import json
from itertools import repeat
from pathlib import Path
from types import SimpleNamespace

import pytest

from activebench.api import AgentAction
from activebench.episode import EpisodeSpec
from activebench.realtime_campaign import (
    _existing_raum_final_model, execute_campaign, plan_campaign,
)
from activebench.realtime_runner import run_realtime_episode
from platform_fixture import Clock, Sim, Transport


def plan(tmp_path):
    return plan_campaign(
        [('room__d0__s0', Path('/config.yaml'),
          dict(episode=dict(clock_mode='realtime_wall_v1', max_sim_time=300)))],
        {name: dict(agent=name, options={}) for name in ('activegs', 'magician')},
        tmp_path, habitat_python='/habitat/python', ros_python='/ros/python',
        sources={}, native_deadline_policy='final_gaussian_v1',
        offline_backend='gsplat', offline_iterations=3000,
        offline_resolution=(640, 480), assets_dir='/frozen/reference', asset_record={})


def test_final_only_policy_keeps_original_common_reconstruction(tmp_path):
    roster = plan(tmp_path)
    assert roster['offline_recipe']['backend'] == 'gsplat'
    assert roster['offline_recipe']['iterations'] == 3000
    assert roster['offline_recipe']['native_fallback'] is False
    for cell in roster['cells']:
        command = cell['command']
        assert command[command.index('--native-deadline-policy')+1] == 'final_gaussian_v1'
        assert cell['config']['episode']['max_sim_time'] == 300
        assert cell['identity_data']['native_deadline_policy'] == 'final_gaussian_v1'


@pytest.mark.parametrize('receipt_status', ['exported', 'error', None])
def test_runtime_records_terminal_model_without_deadline_credit(tmp_path, receipt_status):
    clock = Clock()
    record = dict(schema='native_final_gaussian_export_v1', status=receipt_status,
        online_credit=False, acquisition_credit=False,
        operation_completed_after_deadline=True, state_scope='state_at_owner_shutdown')

    class FinalTransport(Transport):
        _native_deadline_policy = 'final_gaussian_v1'

        def close(self, **kwargs):
            cleanup = super().close(**kwargs)
            if receipt_status is not None:
                cleanup['worker_closed_receipt'] = dict(type='closed', native_final=record)
            return cleanup

    transport = FinalTransport(clock, repeat(AgentAction.hover(.1)), repeat(.05))
    spec = EpisodeSpec.from_dict(dict(habitat=dict(scene_path='/tmp/cpu-fixture.glb'),
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=.5, max_captures=100,
                     capture_cost=0, realtime=dict(rgb_hz=10, capture_persistence_policy='inline_v1'))))  # fake clock
    manifest = run_realtime_episode(spec, transport, tmp_path, Sim(clock),
        clock=clock, sleep=clock.sleep)
    assert manifest['failure'] is None
    final = manifest['native_final_reconstruction']
    assert final['status'] == (receipt_status or 'unavailable')
    if receipt_status is not None:
        assert final == record
    assert final['online_credit'] is final['acquisition_credit'] is False
    assert manifest['native_reconstruction']['status'] == 'unavailable'
    assert manifest['native_snapshot_publications'] == []


def test_campaign_retains_final_receipt_separately(tmp_path):
    roster = plan(tmp_path)
    final = dict(schema='native_final_gaussian_export_v1', status='exported',
                 online_credit=False, acquisition_credit=False)

    def launch(command, check):
        out = Path(command[command.index('--out')+1])
        out.mkdir(parents=True)
        (out/'manifest.json').write_text(json.dumps(dict(
            failure=None, clock=dict(mode='realtime_wall_v1'),
            runtime=dict(cleanup=dict(reaped=True, threads_stopped=True,
                                     remaining_owned_pids=[])),
            native_final_reconstruction=final,
            native_reconstruction=dict(status='unavailable'))))
        return SimpleNamespace(returncode=0)

    statuses = execute_campaign(roster, tmp_path, run=launch,
        source_check=lambda: {}, gpu_check=lambda: [])
    assert len(statuses) == 2
    assert all(s['native_final_reconstruction'] == final for s in statuses)
    assert all(s['native_deadline_map']['status'] == 'unavailable' for s in statuses)
    assert all(s['offline_reconstruction'] == 'not_requested' for s in statuses)


@pytest.mark.parametrize('verified', [True, False])
def test_raum_reuses_its_existing_authenticated_final_model(tmp_path, verified):
    owner = tmp_path / 'episode' / 'method' / 'native_client'
    directory = owner / 'online_gaussians'
    directory.mkdir(parents=True)
    journal = owner / 'postmetric-host-timing.jsonl'
    journal.write_text('existing method-owned journal')
    (directory/'export.json').write_text('existing method-owned export receipt')
    (directory/'gaussians.npz').write_bytes(b'existing method-owned payload')
    before = {p.name: (p.stat().st_ino, p.read_bytes()) for p in directory.iterdir()}
    persistence = dict(complete=True, native_publication_authentication=dict(
        journal_path=str(journal), terminal_export=dict(
            present=True, verified=verified, source_revision=7, gaussian_count=3)))
    final = _existing_raum_final_model(tmp_path, persistence)
    assert final['status'] == ('exported' if verified else 'unavailable')
    if verified:
        assert final['directory'] == str(directory)
        assert final['reused_existing_terminal_export'] is True
    assert {p.name: (p.stat().st_ino, p.read_bytes()) for p in directory.iterdir()} == before


def test_raum_final_model_cannot_escape_its_owned_episode(tmp_path):
    result = _existing_raum_final_model(tmp_path, dict(complete=True,
        native_publication_authentication=dict(journal_path='/outside/journal.jsonl',
            terminal_export=dict(present=True, verified=True, source_revision=7,
                                 gaussian_count=3))))
    assert result['status'] == 'error'
