"""CPU config/recipe/campaign contracts; no simulator or native method launches."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from activebench import overnight_campaign as overnight, realtime_campaign as campaign
from activebench.configuration import digest, write_json
from activebench.realtime_protocol import RealtimeConfig


V1 = 'inherited_tag_v1'
V2 = 'inherited_no_new_privs_v2'


def original():
    return dict(habitat=dict(width=320, height=240, scene_path='/CPU/fixture.glb'), seed=0,
                start_pose=[1, 2, 3, .4, 0], episode={}, motion={}, campaign={'scene': 'apartment_1'}, distractors=[])


@pytest.mark.parametrize('policy', [V1, V2])
def test_validated_policy_round_trip_and_default(policy):
    assert RealtimeConfig().terminal_owner_policy == V1
    value = RealtimeConfig(terminal_owner_policy=policy)
    assert RealtimeConfig.from_dict(value.to_dict()) == value
    assert RealtimeConfig.from_dict({'terminal_owner_policy': policy}).terminal_owner_policy == policy


@pytest.mark.parametrize('policy', ['unknown', '', None, True, 1, 1., [], {}])
def test_invalid_policy_rejected_before_recipe_writes(tmp_path, policy):
    with pytest.raises(ValueError, match='terminal_owner_policy'):
        RealtimeConfig.from_dict({'terminal_owner_policy': policy})
    with pytest.raises(ValueError, match='terminal_owner_policy'):
        overnight.converted_config(original(), 'apartment_1', terminal_owner_policy=policy)
    with pytest.raises(ValueError, match='terminal_owner_policy'):
        overnight.freeze_inputs(tmp_path/'never', terminal_owner_policy=policy)
    assert not (tmp_path/'never').exists()


def test_default_converted_recipe_stays_exact_and_optin_is_one_field():
    source = original(); saved = copy.deepcopy(source)
    default, conversion = overnight.converted_config(source, 'apartment_1')
    explicit, explicit_conversion = overnight.converted_config(source, 'apartment_1', terminal_owner_policy=V1)
    opted, opted_conversion = overnight.converted_config(source, 'apartment_1', terminal_owner_policy=V2)
    assert source == saved and default == explicit and conversion == explicit_conversion == opted_conversion
    assert 'terminal_owner_policy' not in default['episode']['realtime']
    expected = copy.deepcopy(default); expected['episode']['realtime']['terminal_owner_policy'] = V2
    assert opted == expected


@pytest.mark.parametrize('policy', [V1, V2])
def test_freeze_recipe_and_each_generated_config_bind_selected_policy(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(campaign, 'source_identity', lambda: {'CPU': 'fixture'})
    archive = tmp_path/'archive'
    for scene, version in overnight.SCENES.items():
        folder = archive/'configs/bench'/('campaign_'+version); folder.mkdir(parents=True, exist_ok=True)
        for condition in ('d0', 'dyn'):
            value = original(); value['campaign']['scene'] = scene
            (folder/f'{scene}__{condition}__s0.yaml').write_text(yaml.safe_dump(value))
    recipe = overnight.freeze_inputs(tmp_path/'frozen', archive=archive, offline_backend='raum-native', terminal_owner_policy=policy)
    assert ('terminal_owner_policy' in recipe) == (policy == V2)
    if policy == V2:
        assert recipe['terminal_owner_policy'] == V2
    expected_identity = dict(recipe); expected_identity.pop('identity')
    assert recipe['identity'] == digest(expected_identity)
    for row in recipe['configs']:
        value = yaml.safe_load(Path(row['config']).read_text())
        assert value['episode']['realtime'].get('terminal_owner_policy', V1) == policy
        assert ('terminal_owner_policy' in value['episode']['realtime']) == (policy == V2)


@pytest.mark.parametrize('arguments,policy', [([], V1), (['--terminal-owner-policy', V2], V2)])
def test_overnight_cli_forwards_policy(tmp_path, monkeypatch, arguments, policy):
    calls = []
    monkeypatch.setattr(overnight, 'freeze_inputs', lambda *a, **kw: calls.append(kw) or {})
    monkeypatch.setattr(overnight, 'prepare_commands', lambda *a: [])
    assert overnight.main(['prepare', '--root', str(tmp_path/'new'), *arguments]) == 0
    assert calls[0]['terminal_owner_policy'] == policy


def plan(tmp_path, *, required=True, policy=None, config_policy=None):
    config, _ = overnight.converted_config(original(), 'apartment_1')
    if config_policy is not None:
        config['episode']['realtime']['terminal_owner_policy'] = config_policy
    method = dict(agent='raum' if required else 'random', environment='inline',
                  options={'persistence_policy': 'end_of_run'} if required else {})
    options = {} if policy is None else {'terminal_owner_policy': policy}
    return campaign.plan_campaign([('apartment_1__dyn__s0', Path('/CPU/source.yaml'), config)],
        {method['agent']: method}, tmp_path, habitat_python=sys.executable, ros_python=sys.executable,
        sources={'CPU': 'fixture'}, **options)


def test_campaign_policy_changes_only_config_identity_and_not_native_arguments(tmp_path):
    default = plan(tmp_path)
    explicit = plan(tmp_path, policy=V1)
    opted = plan(tmp_path, policy=V2)
    assert default == explicit
    before, after = default['cells'][0], opted['cells'][0]
    assert before['command'] == after['command']
    assert after['config']['episode']['realtime']['terminal_owner_policy'] == V2
    assert after['identity_data']['config'] == after['config']
    assert after['identity'] == digest(after['identity_data']) != before['identity']
    expected = copy.deepcopy(default)
    cell = expected['cells'][0]
    cell['config']['episode']['realtime']['terminal_owner_policy'] = V2
    cell['identity'] = digest(cell['identity_data']); expected['identity'] = digest(expected['cells'])
    assert opted == expected
    assert plan(tmp_path, config_policy=V2) == opted
    # An explicit downgrade is recorded; absence of an override preserves v2.
    downgraded = plan(tmp_path, config_policy=V2, policy=V1)
    assert downgraded['cells'][0]['config']['episode']['realtime']['terminal_owner_policy'] == V1


@pytest.mark.parametrize('policy', ['unknown', True, {}, None])
def test_campaign_rejects_invalid_policy_in_supplied_config(tmp_path, policy):
    config, _ = overnight.converted_config(original(), 'apartment_1')
    config['episode']['realtime']['terminal_owner_policy'] = policy
    with pytest.raises(ValueError, match='terminal_owner_policy'):
        campaign.plan_campaign([('room__dyn__s0', Path('/CPU/config.yaml'), config)],
            {'raum': dict(agent='raum', options={})}, tmp_path,
            habitat_python=sys.executable, ros_python=sys.executable, sources={'CPU': 'fixture'})
    assert not tmp_path.joinpath('campaign.json').exists()


@pytest.mark.parametrize('arguments,policy', [([], V1), (['--terminal-owner-policy', V2], V2)])
def test_campaign_public_cli_freezes_policy(tmp_path, monkeypatch, arguments, policy):
    import activebench.campaign as inputs
    config, _ = overnight.converted_config(original(), 'apartment_1')
    monkeypatch.setattr(campaign, 'source_identity', lambda: {'CPU': 'fixture'})
    monkeypatch.setattr(inputs, 'select_configs', lambda *a: [('room__dyn__s0', Path('/CPU/config.yaml'), config)])
    monkeypatch.setattr(inputs, 'resolve_methods', lambda *a: {'raum': dict(agent='raum', options={})})
    out = tmp_path/'prepared'
    assert campaign.main(['--configs-dir', str(tmp_path/'configs'), '--out-dir', str(out),
                          '--methods', 'raum', *arguments]) == 0
    frozen = json.loads((out/'campaign.json').read_text())
    runtime = frozen['cells'][0]['config']['episode']['realtime']
    assert runtime.get('terminal_owner_policy', V1) == policy
    assert ('terminal_owner_policy' in runtime) == (policy == V2)


@pytest.mark.parametrize('required,policy', [(True, V1), (True, V2), (False, V2)])
def test_only_required_campaign_wrapper_receives_explicit_v2(tmp_path, monkeypatch, required, policy):
    from activebench import terminal_persistence, processes
    roster = plan(tmp_path, required=required, policy=policy)
    calls, launched = [], []
    def wrapper(command, folder, **options):
        calls.append((command, folder, options))
        return ['CPU-wrapper', '--', *command]
    def stage(command, *, stdout, timeout, receipt):
        launched.append(command)
        original_command = command[command.index('--')+1:] if required else command
        episode = Path(original_command[original_command.index('--out')+1]); episode.mkdir()
        write_json(episode/'manifest.json', dict(failure=None, clock={'mode': 'realtime_wall_v1'},
            runtime={'cleanup': dict(returncode=0, reaped=True, threads_stopped=True,
                                    remaining_owned_pids=[], signalled=[])}))
        write_json(receipt, dict(pid=123, pgid=123, command=command, returncode=0,
                                remaining_owned_pids=[], terminated_owned_pids=[],
                                gpu_used_mib_before=None, gpu_used_mib_after=None))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(terminal_persistence, 'stage_command', wrapper)
    monkeypatch.setattr(terminal_persistence, 'persist', lambda *a: {'complete': True})
    monkeypatch.setattr(processes, 'run_stage', stage)
    rows = campaign.execute_campaign(roster, tmp_path, source_check=lambda: {'CPU': 'fixture'},
                                     gpu_check=lambda: [], machine_check=lambda: {'busy_reason': None})
    assert rows[0]['acquisition'] == 'completed' and rows[0]['qualification'] == 'qualified'
    command = roster['cells'][0]['command']
    if required:
        assert calls == [(command, tmp_path/'cells'/roster['cells'][0]['key'],
                          {'ownership_policy': V2} if policy == V2 else {})]
        assert launched == [['CPU-wrapper', '--', *command]]
    else:
        assert calls == [] and launched == [command] and 'effective_command' not in rows[0]
