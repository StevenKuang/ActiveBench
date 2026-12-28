"""Explicit Linux NNP ownership; CPU processes only, never native/GPU work."""
import ctypes
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from activebench import terminal_persistence as persistence
from test_terminal_persistence import (
    CLEANUP, add_process, cell_fixture, proof_fixture, protected_reread,
    success_run, write,
)

POLICY = 'inherited_no_new_privs_v2'


def v2_fixture(tmp_path):
    command, proof, process, proc = proof_fixture(tmp_path)
    record = json.loads(proof.read_text())
    record.update(schema='activebench_persistence_owner_v2', ownership_policy=POLICY,
                  no_new_privs=1, observed_monotonic_s=2.,
                  no_new_privs_evidence=dict(path='/proc/self/status', value=1,
                      tid=record['pid'], observed_monotonic_s=1.))
    write(proof, record)
    receipt = json.loads(process.read_text())
    index = receipt['command'].index('--')
    receipt['command'][index:index] = ['--ownership-policy', POLICY]
    write(process, receipt)
    return command, proof, process, proc


def protected_process(tmp_path, monkeypatch, *, pid=444, group=789, start='60', status='NoNewPrivs:\t0\n'):
    command, proof, process, proc = v2_fixture(tmp_path)
    add_process(proc, pid, group, start, b'')
    directory = proc / str(pid)
    if status is not None:
        (directory / 'status').write_text(status)
    original = Path.read_bytes
    def denied(path):
        if path == directory / 'environ':
            raise PermissionError('protected environment')
        return original(path)
    monkeypatch.setattr(Path, 'read_bytes', denied)
    return command, proof, process, proc, directory


def test_default_stage_command_retains_exact_v1_argv(tmp_path, monkeypatch):
    monkeypatch.setattr(persistence.uuid, 'uuid4', lambda: SimpleNamespace(hex='fixed'))
    command = ['entry', '--original', 'value']
    old = [sys.executable, '-m', 'activebench.terminal_persistence', 'launch',
           '--proof', str(tmp_path / 'persistence-owner.json'), '--tag',
           'campaign-checkpoint-fixed', '--', *command]
    assert persistence.stage_command(command, tmp_path) == old
    assert persistence.stage_command(command, tmp_path, ownership_policy='inherited_tag_v1') == old
    explicit = persistence.stage_command(command, tmp_path, ownership_policy=POLICY)
    assert explicit == old[:-len(command)-1] + ['--ownership-policy', POLICY, '--', *command]


@pytest.mark.parametrize('policy', [True, 1, None, '', 'nnp', 'inherited_no_new_privs_v3'])
def test_unknown_policy_fails_before_launch(tmp_path, policy):
    with pytest.raises(ValueError, match='ownership policy'):
        persistence.stage_command(['entry'], tmp_path, ownership_policy=policy)
    with pytest.raises(ValueError, match='ownership policy'):
        persistence.launch(['entry'], tmp_path / 'proof', 'tag', ownership_policy=policy)


@pytest.mark.parametrize('start', ['49', '50', '60'])
def test_v2_excludes_only_stable_unrelated_explicit_nnp0(tmp_path, monkeypatch, start):
    command, proof, process, proc, directory = protected_process(tmp_path, monkeypatch, start=start)
    result = persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    row, = result['excluded_unmarked_unreadable']
    assert row['no_new_privs'] == 0 and row['process_uid'] == os.getuid()
    assert row['initial_identity'] == row['reread_identity'] == row['bracket_identity']
    assert row['status_path'] == str(directory / 'status')
    assert result['excluded_preexisting_unreadable'] == []
    assert result['ownership_policy'] == POLICY and result['remaining_owners'] == {}


@pytest.mark.parametrize('status', [None, '', 'NoNewPrivs:\t1\n', 'NoNewPrivs: true\n',
    'NoNewPrivs: 2\n', 'NoNewPrivs: 0\nNoNewPrivs: 0\n', 'Other: 0\n'])
@pytest.mark.parametrize('start', ['49', '60'])
def test_v2_protected_unknown_or_nnp1_stays_closed_even_when_preexisting(tmp_path, monkeypatch, status, start):
    command, proof, process, proc, _ = protected_process(tmp_path, monkeypatch, status=status, start=start)
    with pytest.raises(RuntimeError, match='cannot inspect same-user'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


def test_v2_protected_status_denial_is_retained(tmp_path, monkeypatch):
    command, proof, process, proc, directory = protected_process(tmp_path, monkeypatch)
    original = Path.read_text
    def denied(path, *args, **kwargs):
        if path == directory / 'status':
            raise PermissionError('protected status')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', denied)
    with pytest.raises(RuntimeError) as caught:
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    assert caught.value.ownership_scan_failure['status_error']['type'] == 'PermissionError'


@pytest.mark.parametrize('state,start,group,allowed', [
    ('Z', '60', 789, True), ('Z', '61', 789, False),
    ('Z', '60', 790, False), ('S', '60', 789, False)])
def test_v2_retains_same_identity_terminal_leader_rule(tmp_path, monkeypatch, state, start, group, allowed):
    command, proof, process, proc, _ = protected_process(tmp_path, monkeypatch, status='NoNewPrivs: 1\n')
    protected_reread(monkeypatch, proc, 444, state=state, start=start, group=group)
    if allowed:
        result = persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
        row, = result['excluded_terminal_reread']
        assert row['initial_identity']['start_time_ticks'] == row['reread_identity']['start_time_ticks'] == '60'
        assert row['reread_identity']['state'] == 'Z'
        assert 'no_new_privs' not in row and result['excluded_unmarked_unreadable'] == []
    else:
        with pytest.raises(RuntimeError, match='cannot inspect same-user'):
            persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('phase', [1, 2, 3])
@pytest.mark.parametrize('change', ['birth', 'group'])
def test_v2_rejects_unknown_initial_or_changed_bracket_identity(tmp_path, monkeypatch, phase, change):
    command, proof, process, proc, directory = protected_process(tmp_path, monkeypatch)
    original = Path.read_text
    count = 0
    def changed(path, *args, **kwargs):
        nonlocal count
        if path == directory / 'stat':
            count += 1
            if count == phase:
                if phase == 1:
                    raise PermissionError('unknown initial identity')
                fields = ['S', '1', '790' if change == 'group' else '789'] + ['0'] * 16 + ['61' if change == 'birth' else '60']
                return '444 (fixture) ' + ' '.join(fields)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', changed)
    with pytest.raises(RuntimeError, match='cannot inspect same-user'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


def test_v2_rejects_uid_change_across_status_bracket(tmp_path, monkeypatch):
    command, proof, process, proc, directory = protected_process(tmp_path, monkeypatch)
    original = Path.stat
    count = 0
    def changed(path, *args, **kwargs):
        nonlocal count
        if path == directory:
            count += 1
            if count == 2:
                return SimpleNamespace(st_uid=os.getuid() + 1)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'stat', changed)
    with pytest.raises(RuntimeError, match='cannot inspect same-user'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('pid,group', [(123, 789), (444, 123)])
def test_v2_nnp0_cannot_exclude_protected_owner_pid_or_group(tmp_path, monkeypatch, pid, group):
    command, proof, process, proc, _ = protected_process(tmp_path, monkeypatch, pid=pid, group=group)
    with pytest.raises(RuntimeError, match='cannot inspect same-user'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('kind', ['pid', 'group', 'tag'])
def test_v2_readable_owner_evidence_always_wins(tmp_path, kind):
    command, proof, process, proc = v2_fixture(tmp_path)
    pid = 123 if kind == 'pid' else 444
    add_process(proc, pid, 123 if kind == 'group' else 789, '50',
                (persistence.TAG + '=unique\0').encode() if kind == 'tag' else b'')
    (proc / str(pid) / 'status').write_text('NoNewPrivs: 0\n')
    with pytest.raises(RuntimeError, match='live acquisition owners'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('field,value', [('no_new_privs', True), ('no_new_privs', 0),
    ('ownership_policy', 'inherited_tag_v1'), ('no_new_privs_evidence', None)])
def test_v2_requires_strict_kernel_proof(tmp_path, field, value):
    command, proof, process, proc = v2_fixture(tmp_path)
    record = json.loads(proof.read_text()); record[field] = value; write(proof, record)
    with pytest.raises(ValueError, match='kernel NNP ownership proof'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('field,value', [('path', '/proc/fake/status'), ('value', True),
    ('tid', 124), ('tid', True), ('observed_monotonic_s', float('nan')),
    ('observed_monotonic_s', 3.), ('observed_monotonic_s', -1.)])
def test_v2_requires_actual_exec_thread_and_ordered_marker(tmp_path, field, value):
    command, proof, process, proc = v2_fixture(tmp_path)
    record = json.loads(proof.read_text()); record['no_new_privs_evidence'][field] = value; write(proof, record)
    with pytest.raises(ValueError, match='kernel NNP ownership proof'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('kind', ['v2_without_flag', 'v1_with_flag', 'wrong_policy'])
def test_schema_and_full_wrapper_argv_must_match(tmp_path, kind):
    command, proof, process, proc = v2_fixture(tmp_path)
    record = json.loads(process.read_text())
    index = record['command'].index('--ownership-policy')
    if kind == 'v2_without_flag':
        del record['command'][index:index + 2]
    elif kind == 'v1_with_flag':
        owner = json.loads(proof.read_text()); owner['schema'] = 'activebench_persistence_owner_v1'; write(proof, owner)
    else:
        record['command'][index + 1] = 'inherited_tag_v1'
    write(process, record)
    with pytest.raises(ValueError, match='stage receipt'):
        persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)


@pytest.mark.parametrize('stage', ['before', 'after'])
def test_v2_persistence_checks_protected_nnp1_at_both_scans(tmp_path, monkeypatch, stage):
    cell = cell_fixture(tmp_path)
    cell['config'] = {'episode': {'realtime': {'terminal_owner_policy': POLICY}}}
    command, proof, process, proc, directory = protected_process(tmp_path, monkeypatch)
    calls = []
    def verify(*args):
        calls.append(args)
        if stage == 'before' or len(calls) == 2:
            (directory / 'status').write_text('NoNewPrivs: 1\n')
        return persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    result = persistence.persist(cell, tmp_path, {'cleanup': CLEANUP}, verify=verify, run=success_run)
    assert result['complete'] is False
    assert result['ownership_scan_failure']['scan_stage'] == stage
    assert result['ownership_scan_failure']['no_new_privs'] == 1
    assert len(calls) == (1 if stage == 'before' else 2)


@pytest.mark.parametrize('selected', ['inherited_tag_v1', POLICY])
def test_persist_binds_selected_config_to_proof_schema(tmp_path, selected):
    cell = cell_fixture(tmp_path)
    cell['config'] = {'episode': {'realtime': {'terminal_owner_policy': selected}}}
    if selected == POLICY:
        proof_fixture(tmp_path)
    else:
        v2_fixture(tmp_path)
    result = persistence.persist(cell, tmp_path, {'cleanup': CLEANUP},
        verify=lambda *args: pytest.fail('mismatched policy reached verification'),
        run=lambda *args, **kwargs: pytest.fail('mismatched policy reached checkpoint'))
    assert result['complete'] is False and 'selected terminal ownership policy' in result['error']


@pytest.mark.parametrize('mutation', ['downgrade', 'proof', 'process', 'none'])
def test_v2_persistence_retains_policy_and_immutable_inputs_across_checkpoint(tmp_path, monkeypatch, mutation):
    cell = cell_fixture(tmp_path)
    cell['config'] = {'episode': {'realtime': {'terminal_owner_policy': POLICY}}}
    # An older protected task is also valid under v1, so the downgrade must be
    # rejected by the selected-policy binding, not another ownership failure.
    command, proof, process, proc, _ = protected_process(tmp_path, monkeypatch, start='49')
    calls = []
    def verify(*args):
        calls.append(args)
        return persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    def checkpoint(*args, **kwargs):
        completed = success_run(*args, **kwargs)
        owner = json.loads(proof.read_text())
        receipt = json.loads(process.read_text())
        if mutation == 'downgrade':
            owner['schema'] = 'activebench_persistence_owner_v1'
            for key in ('ownership_policy', 'no_new_privs', 'no_new_privs_evidence'):
                owner.pop(key)
            index = receipt['command'].index('--ownership-policy')
            del receipt['command'][index:index + 2]
        elif mutation == 'proof':
            owner['tag'] = 'changed'
            receipt['command'][receipt['command'].index('--tag') + 1] = 'changed'
        elif mutation == 'process':
            receipt['gpu_used_mib_after'] = 0
        write(proof, owner); write(process, receipt)
        return completed
    result = persistence.persist(cell, tmp_path, {'cleanup': CLEANUP}, verify=verify, run=checkpoint)
    assert len(calls) == 2
    if mutation == 'none':
        assert result['complete'] is True
    else:
        assert result['complete'] is False
        assert ('selected terminal ownership policy' in result['error'] if mutation == 'downgrade'
                else 'changed across checkpoint' in result['error'])


def test_v2_persistence_checks_the_actual_first_scan_proof(tmp_path, monkeypatch):
    cell = cell_fixture(tmp_path)
    cell['config'] = {'episode': {'realtime': {'terminal_owner_policy': POLICY}}}
    command, proof, process, proc, _ = protected_process(tmp_path, monkeypatch)
    def verify(*args):
        owner = json.loads(proof.read_text()); owner['tag'] = 'changed'; write(proof, owner)
        receipt = json.loads(process.read_text())
        receipt['command'][receipt['command'].index('--tag') + 1] = 'changed'; write(process, receipt)
        return persistence.verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    result = persistence.persist(cell, tmp_path, {'cleanup': CLEANUP}, verify=verify,
        run=lambda *args, **kwargs: pytest.fail('changed initial proof reached checkpoint'))
    assert result['complete'] is False and 'verified ownership proof differs' in result['error']


def fake_prctl(monkeypatch, result, *, marker=1):
    class Call:
        def __call__(self, *args):
            assert args == (38, 1, 0, 0, 0)
            ctypes.set_errno(errno.EPERM)
            return result
    monkeypatch.setattr(ctypes, 'CDLL', lambda *args, **kwargs: SimpleNamespace(prctl=Call()))
    monkeypatch.setattr(persistence, '_no_new_privs', lambda path: marker)


@pytest.mark.parametrize('kind', ['prctl', 'status', 'thread'])
def test_failed_kernel_marker_never_creates_proof_or_execs(tmp_path, monkeypatch, kind):
    fake_prctl(monkeypatch, -1 if kind == 'prctl' else 0, marker=0 if kind == 'status' else 1)
    if kind == 'thread':
        monkeypatch.setattr(threading, 'get_native_id', lambda: os.getpid() + 1)
    monkeypatch.setattr(persistence, '_identity', lambda path: dict(state='R', pgid=os.getpid(), start_time_ticks='1'))
    monkeypatch.setattr(os, 'execvpe', lambda *args: pytest.fail('failed marker reached exec'))
    with pytest.raises((OSError, RuntimeError)):
        persistence.launch(['entry'], tmp_path / 'proof', 'tag', ownership_policy=POLICY)
    assert not (tmp_path / 'proof').exists()


def test_proof_creation_remains_exclusive_before_exec(tmp_path, monkeypatch):
    proof = tmp_path / 'proof'; proof.write_text('original failure')
    monkeypatch.setattr(persistence, '_identity', lambda path: dict(state='R', pgid=os.getpid(), start_time_ticks='1'))
    monkeypatch.setattr(persistence, '_set_no_new_privs', lambda: dict(
        path='/proc/self/status', value=1, tid=os.getpid(), observed_monotonic_s=time.monotonic()))
    monkeypatch.setattr(os, 'execvpe', lambda *args: pytest.fail('existing proof reached exec'))
    with pytest.raises(FileExistsError):
        persistence.launch(['entry'], proof, 'tag', ownership_policy=POLICY)
    assert proof.read_text() == 'original failure'


def process_environment():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=str(Path(__file__).resolve().parents[2] / 'src'))


def test_real_exec_fork_setsid_inherit_nnp_and_cannot_clear(tmp_path):
    output = tmp_path / 'observed.json'
    code = '''import ctypes,errno,json,os,sys
from pathlib import Path
from activebench.terminal_persistence import _no_new_privs,TAG
out=Path(sys.argv[1]);child=out.with_name('child.json')
pid=os.fork()
if pid==0:
    os.setsid()
    libc=ctypes.CDLL(None,use_errno=True)
    result=libc.prctl(38,0,0,0,0);error=ctypes.get_errno()
    child.write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),nnp=_no_new_privs('/proc/self/status'),clear_result=result,clear_errno=error,tag=os.environ[TAG])))
    os._exit(0)
_,status=os.waitpid(pid,0)
out.write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),nnp=_no_new_privs('/proc/self/status'),tag=os.environ[TAG],child_status=status,child=json.loads(child.read_text()))))
'''
    command = [sys.executable, '-c', code, str(output)]
    wrapped = persistence.stage_command(command, tmp_path, ownership_policy=POLICY)
    child = subprocess.Popen(wrapped, env=process_environment(), start_new_session=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout, stderr = child.communicate(timeout=15)
    assert child.returncode == 0, (stdout, stderr)
    proof = json.loads((tmp_path / 'persistence-owner.json').read_text())
    observed = json.loads(output.read_text())
    assert observed['pid'] == observed['pgid'] == child.pid == proof['pid']
    assert proof['no_new_privs_evidence']['tid'] == child.pid
    assert observed['nnp'] == observed['child']['nnp'] == 1
    assert observed['child']['pgid'] == observed['child']['pid'] != child.pid
    assert observed['child']['clear_result'] == -1 and observed['child']['clear_errno'] == errno.EINVAL
    assert observed['tag'] == observed['child']['tag'] == proof['tag']
    assert observed['child_status'] == 0


def test_real_escaped_descendant_with_denied_environment_remains_rejected(tmp_path, monkeypatch):
    output = tmp_path / 'escaped.json'
    read_fd, write_fd = os.pipe()
    escaped = '''import json,os,sys
from pathlib import Path
from activebench.terminal_persistence import _no_new_privs,_identity
Path(sys.argv[1]).write_text(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),nnp=_no_new_privs('/proc/self/status'),start_time_ticks=_identity('/proc/self/stat')['start_time_ticks'])))
os.read(int(sys.argv[2]),1)
'''
    code = '''import os,subprocess,sys
from activebench.terminal_persistence import TAG
subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2],sys.argv[3]],pass_fds=(int(sys.argv[3]),),start_new_session=True,env={k:v for k,v in os.environ.items() if k!=TAG},stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
'''
    command = [sys.executable, '-c', code, escaped, str(output), str(read_fd)]
    wrapped = persistence.stage_command(command, tmp_path, ownership_policy=POLICY)
    launcher = observed = None
    try:
        launcher = subprocess.Popen(wrapped, env=process_environment(), pass_fds=(read_fd,),
            start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = launcher.communicate(timeout=15)
        assert launcher.returncode == 0, (stdout, stderr)
        deadline = time.monotonic() + 5
        while not output.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        observed = json.loads(output.read_text())
        assert observed['nnp'] == 1 and observed['pid'] == observed['pgid'] != launcher.pid
        proc = tmp_path / 'proc'; proc.mkdir()
        directory = proc / str(observed['pid']); directory.symlink_to('/proc/' + str(observed['pid']), target_is_directory=True)
        original = Path.read_bytes
        def protected(path):
            if path == directory / 'environ':
                raise PermissionError('fixture denial on real descendant')
            return original(path)
        monkeypatch.setattr(Path, 'read_bytes', protected)
        write(tmp_path / 'acquisition-process.json', dict(pid=launcher.pid, pgid=launcher.pid,
            command=wrapped, returncode=0, remaining_owned_pids=[]))
        with pytest.raises(RuntimeError, match='cannot inspect same-user') as caught:
            persistence.verify_reaped(tmp_path / 'persistence-owner.json', tmp_path / 'acquisition-process.json',
                CLEANUP, command, proc_root=proc)
        assert caught.value.ownership_scan_failure['no_new_privs'] == 1
    finally:
        os.close(read_fd)
        try:
            os.write(write_fd, b'x')
        except BrokenPipeError:
            pass
        finally:
            os.close(write_fd)
        if launcher is not None and launcher.poll() is None:
            launcher.kill(); launcher.wait(timeout=5)
        if observed is not None:
            deadline = time.monotonic() + 5
            exited = False
            while time.monotonic() < deadline:
                try:
                    identity = persistence._identity(Path('/proc') / str(observed['pid']) / 'stat')
                except FileNotFoundError:
                    exited = True
                    break
                if identity['start_time_ticks'] != observed['start_time_ticks'] or identity['state'] == 'Z':
                    exited = True
                    break
                time.sleep(.01)
            assert exited, 'owned escaped CPU fixture remained live after pipe release'
