"""Post-reap ownership proof and optional method-owned durable checkpoint stage."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

TAG = 'ACTIVEBENCH_EXPERIMENT_OWNER'
OWNERSHIP_POLICIES = ('inherited_tag_v1', 'inherited_no_new_privs_v2')


def _checkpoint(method):
    """The terminal checkpoint that the method package of this cell's agent declared, or None
    (activebench.method_packages, capability ``terminal_checkpoint``: when it is required, and its program)."""
    from activebench.method_packages import capability
    agent = method.get('agent')
    return capability(agent, 'terminal_checkpoint') if isinstance(agent, str) else None


def required(cell):
    method = cell.get('identity_data', {}).get('method', {})
    checkpoint = _checkpoint(method)
    return checkpoint is not None and checkpoint['required'](method.get('options', {}))


def _json(path):
    return json.loads(Path(path).read_bytes())


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _identity(path):
    fields = Path(path).read_text().rsplit(')', 1)[1].split()
    return dict(state=fields[0], pgid=int(fields[2]), start_time_ticks=fields[19])


def _inspection_failure(details):
    error = RuntimeError('cannot inspect same-user process ownership: ' + str(details['pid']))
    error.ownership_scan_failure = details
    return error


def _ownership_policy(value):
    if not isinstance(value, str) or value not in OWNERSHIP_POLICIES:
        raise ValueError('unsupported terminal ownership policy')
    return value


def _no_new_privs(path):
    values = [line.split(':', 1)[1].strip() for line in Path(path).read_text().splitlines()
              if line.split(':', 1)[0] == 'NoNewPrivs']
    if len(values) != 1 or values[0] not in ('0', '1'):
        raise ValueError('missing, duplicate or invalid kernel NoNewPrivs field')
    return int(values[0])


def _set_no_new_privs():
    # /proc/self/status describes the thread-group leader. Set the bit in the
    # actual exec thread and require that it is this same leader.
    import ctypes
    import threading
    if sys.platform != 'linux' or threading.get_native_id() != os.getpid():
        raise RuntimeError('NNP ownership requires the Linux exec leader thread')
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    prctl.restype = ctypes.c_int
    if prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))
    value = _no_new_privs('/proc/self/status')
    if value != 1:
        raise RuntimeError('kernel did not confirm NoNewPrivs1 before exec')
    return dict(path='/proc/self/status', value=value, tid=threading.get_native_id(),
                observed_monotonic_s=time.monotonic())


def stage_command(command, folder, *, ownership_policy='inherited_tag_v1'):
    """An exec wrapper records identity before the existing acquisition starts."""
    _ownership_policy(ownership_policy)
    tag = 'campaign-checkpoint-' + uuid.uuid4().hex
    prefix = [sys.executable, '-m', 'activebench.terminal_persistence', 'launch',
              '--proof', str(Path(folder) / 'persistence-owner.json'), '--tag', tag]
    if ownership_policy != 'inherited_tag_v1':
        prefix += ['--ownership-policy', ownership_policy]
    return [*prefix, '--', *command]


def launch(command, proof, tag, *, ownership_policy='inherited_tag_v1'):
    _ownership_policy(ownership_policy)
    if not command or not tag or '\0' in tag:
        raise ValueError('nonempty command and safe ownership tag required')
    pid = os.getpid()
    identity = _identity('/proc/self/stat')
    if identity['pgid'] != pid:
        raise RuntimeError('acquisition identity wrapper requires the run_stage owned process group')
    marker = _set_no_new_privs() if ownership_policy == 'inherited_no_new_privs_v2' else None
    if marker is not None and _identity('/proc/self/stat') != identity:
        raise RuntimeError('acquisition identity changed while setting NNP ownership')
    record = dict(schema='activebench_persistence_owner_v1', pid=pid, **identity,
                  tag_key=TAG, tag=tag, command=command, observed_monotonic_s=time.monotonic())
    if marker is not None:
        record.update(schema='activebench_persistence_owner_v2', ownership_policy=ownership_policy,
                      no_new_privs=1, no_new_privs_evidence=marker)
    _write(proof, record)
    environment = dict(os.environ, **{TAG: tag})
    os.execvpe(command[0], command, environment)


def verify_reaped(proof_path, process_path, cleanup, command, *, proc_root=Path('/proc')):
    """Read real process identity/group/tag evidence; never signal another process."""
    proof, process = _json(proof_path), _json(process_path)
    v2 = proof.get('schema') == 'activebench_persistence_owner_v2'
    if (proof.get('schema') not in ('activebench_persistence_owner_v1', 'activebench_persistence_owner_v2') or proof.get('command') != command
            or proof.get('tag_key') != TAG or not isinstance(proof.get('tag'), str) or not proof['tag']
            or type(proof.get('pid')) is not int or proof['pid'] <= 0
            or proof.get('pgid') != proof['pid'] or not str(proof.get('start_time_ticks', '')).isdigit()):
        raise ValueError('missing or invalid acquisition PID/start-time/tag proof')
    if v2:
        marker = proof.get('no_new_privs_evidence')
        if (proof.get('ownership_policy') != 'inherited_no_new_privs_v2'
                or type(proof.get('no_new_privs')) is not int or proof['no_new_privs'] != 1
                or not isinstance(marker, dict)
                or set(marker) != {'path', 'value', 'tid', 'observed_monotonic_s'}
                or marker.get('path') != '/proc/self/status'
                or type(marker.get('value')) is not int or marker['value'] != 1
                or type(marker.get('tid')) is not int or marker['tid'] != proof['pid']
                or type(marker.get('observed_monotonic_s')) not in (int, float)
                or not math.isfinite(marker['observed_monotonic_s'])
                or type(proof.get('observed_monotonic_s')) not in (int, float)
                or not math.isfinite(proof['observed_monotonic_s'])
                or not 0 <= marker['observed_monotonic_s'] <= proof['observed_monotonic_s']):
            raise ValueError('missing or invalid actual kernel NNP ownership proof')
    expected_prefix = [sys.executable, '-m', 'activebench.terminal_persistence', 'launch',
                       '--proof', str(Path(proof_path)), '--tag', proof['tag']]
    if v2:
        expected_prefix += ['--ownership-policy', 'inherited_no_new_privs_v2']
    expected_prefix += ['--']
    if (process.get('pid') != proof['pid'] or process.get('pgid') != proof['pgid']
            or type(process.get('returncode')) is not int or process.get('remaining_owned_pids') != []
            or process.get('command') != expected_prefix + command):
        raise ValueError('acquisition stage receipt does not bind the finalized ownership proof')
    if (not isinstance(cleanup, dict) or cleanup.get('reaped') is not True
            or cleanup.get('threads_stopped') is not True or cleanup.get('remaining_owned_pids') != []):
        raise ValueError('method/runtime cleanup is not positively verified')
    owners, reused, observed, excluded, terminal = {}, [], 0, [], []
    unmarked = []
    root = Path(proc_root)
    if not root.is_dir():
        raise ValueError('process namespace unavailable')
    for directory in root.iterdir():
        if not directory.name.isdigit():
            continue
        pid = int(directory.name)
        initial_identity = None
        inspection_stage = 'initial_stat'
        try:
            identity = _identity(directory / 'stat')
            initial_identity = dict(identity)
            observed += 1
            if identity['state'] == 'Z':
                continue
            same_original = pid == proof['pid'] and identity['start_time_ticks'] == proof['start_time_ticks']
            if pid == proof['pid'] and not same_original:
                reused.append(pid)
            inspection_stage = 'environment'
            tagged = (TAG + '=' + proof['tag']).encode() in (directory / 'environ').read_bytes().split(b'\0')
            if same_original or identity['pgid'] == proof['pgid'] or tagged:
                owners[pid] = identity['start_time_ticks']
        except FileNotFoundError:
            continue  # The observed process exited during the scan.
        except PermissionError as error:
            # Unreadable processes belonging to this user could hide a tagged
            # escaped child; other users are outside this inherited ownership.
            details = dict(pid=pid, scan_uid=os.getuid(), process_uid=None,
                           inspection_stage=inspection_stage,
                           initial_identity=initial_identity, reread_identity=None,
                           initial_error=dict(type=type(error).__name__, message=str(error)))
            try:
                details['process_uid'] = directory.stat().st_uid
                same_user = details['process_uid'] == details['scan_uid']
                identity = _identity(directory / 'stat') if same_user else None
                details['reread_identity'] = identity
            except FileNotFoundError:
                continue  # The process exited while checking protected identity.
            except (PermissionError, ValueError, IndexError) as reread_error:
                details['reread_error'] = dict(type=type(reread_error).__name__, message=str(reread_error))
                raise _inspection_failure(details) from reread_error
            if same_user:
                unchanged = (initial_identity is not None
                             and identity['start_time_ticks'] == initial_identity['start_time_ticks']
                             and identity['pgid'] == initial_identity['pgid'])
                if (inspection_stage == 'environment' and unchanged and identity['state'] == 'Z'):
                    # Preserve the existing terminal-leader observation. This
                    # does not replace the separate group/thread cleanup proof.
                    terminal.append(dict(**details, reason='same_identity_observed_zombie_after_environment_denial'))
                    continue
                if v2:
                    # Only a stable, unrelated NNP0 task can be proven outside
                    # the wrapper's irreversible inherited NNP1 ancestry.
                    if (inspection_stage == 'environment' and unchanged
                            and pid != proof['pid'] and identity['pgid'] != proof['pgid']):
                        details['status_path'] = str(directory / 'status')
                        try:
                            details['no_new_privs'] = _no_new_privs(directory / 'status')
                            details['status_observed_monotonic_s'] = time.monotonic()
                            final_identity = _identity(directory / 'stat')
                            details['bracket_identity'] = final_identity
                            details['bracket_uid'] = directory.stat().st_uid
                        except (OSError, ValueError, IndexError) as status_error:
                            details['status_error'] = dict(type=type(status_error).__name__, message=str(status_error))
                            raise _inspection_failure(details) from status_error
                        if (details['no_new_privs'] == 0
                                and final_identity['start_time_ticks'] == initial_identity['start_time_ticks']
                                and final_identity['pgid'] == initial_identity['pgid']
                                and details['bracket_uid'] == details['scan_uid']):
                            unmarked.append(dict(**details,
                                reason='stable_unrelated_NoNewPrivs0_outside_inherited_NNP1_ancestry'))
                            continue
                    raise _inspection_failure(details) from error
                # A protected process born before this uniquely tagged owner
                # cannot have inherited its subsequently minted environment.
                # Kernel identity/group must remain readable and unrelated.
                if ((initial_identity is None or unchanged)
                        and pid != proof['pid'] and identity['pgid'] != proof['pgid']
                        and int(identity['start_time_ticks']) < int(proof['start_time_ticks'])):
                    excluded.append(dict(pid=pid, start_time_ticks=identity['start_time_ticks'],
                        reason='unreadable_environment_preexisting_unrelated_kernel_identity'))
                    continue
                raise _inspection_failure(details) from error
    if observed == 0:
        raise ValueError('empty/unobserved process namespace is not ownership proof')
    if owners:
        raise RuntimeError('live acquisition owners remain: ' + json.dumps(owners, sort_keys=True))
    result = dict(schema='activebench_post_reap_scan_v1', proof=proof,
                process_receipt_sha256=hashlib.sha256(Path(process_path).read_bytes()).hexdigest(),
                observed_processes=observed, remaining_owners=owners, reused_original_pids=reused,
                excluded_preexisting_unreadable=excluded,
                excluded_terminal_reread=terminal,
                normal_reap=process['returncode'] >= 0 and not bool(process.get('terminated_owned_pids', [])),
                terminated_owned_pids=process.get('terminated_owned_pids', []),
                observed_monotonic_s=time.monotonic())
    if v2:
        result.update(ownership_policy='inherited_no_new_privs_v2',
                      excluded_unmarked_unreadable=unmarked)
    return result


def persist(cell, folder, status, *, timeout_s=600., run=None, verify=verify_reaped):
    """Invoke only the selected method's CPU checkpoint after authenticated reap."""
    folder = Path(folder)
    receipt_path = folder / 'terminal-persistence.json'
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    result = dict(schema='activebench_terminal_persistence_v1', required=True, complete=False,
                  started_monotonic_s=time.monotonic(), acquisition_failure=status.get('failure'))
    ownership_stage = 'before'
    try:
        if not required(cell):
            raise ValueError('terminal persistence was not requested for this cell')
        if not isinstance(timeout_s, (float, int)) or isinstance(timeout_s, bool) or not 0 < timeout_s <= 3600:
            raise ValueError('checkpoint timeout must be positive and at most 3600 seconds')
        proof_path, process_path = folder / 'persistence-owner.json', folder / 'acquisition-process.json'
        policy = _ownership_policy(cell.get('config', {}).get('episode', {}).get('realtime', {}).get(
            'terminal_owner_policy', 'inherited_tag_v1'))
        expected_schema = ('activebench_persistence_owner_v2' if policy == 'inherited_no_new_privs_v2'
                           else 'activebench_persistence_owner_v1')
        selected_proof = _json(proof_path) if policy != 'inherited_tag_v1' or proof_path.exists() else None
        if selected_proof is not None and selected_proof.get('schema') != expected_schema:
            raise ValueError('selected terminal ownership policy differs from acquisition proof')
        before = verify(proof_path, process_path, status.get('cleanup'), cell['command'])
        if policy == 'inherited_no_new_privs_v2' and before.get('proof') != selected_proof:
            raise ValueError('verified ownership proof differs from selected NNP acquisition proof')
        result['ownership_before'] = before
        method = cell['identity_data']['method']
        native_python = Path(method['options']['native_python_exe'])
        args = cell['command']
        if args.count('--agent-python') != 1:
            raise ValueError('checkpoint requires the actual explicit acquisition --agent-python entry')
        python = Path(args[args.index('--agent-python') + 1])
        if method.get('python') != str(python):
            raise ValueError('catalog interpreter differs from the actual acquisition interpreter entry')
        if (not python.is_absolute() or not python.is_file() or
                not native_python.is_absolute() or not native_python.is_file()):
            raise ValueError('qualified absolute method interpreter required')
        episode = folder / 'episode'
        launcher = Path(args[1])
        if not launcher.is_absolute() or launcher.parts[-2:] != ('scripts', 'run_benchmark.py') or not launcher.is_file():
            raise ValueError('checkpoint requires the recorded immutable acquisition launcher source')
        source_root = launcher.parent.parent
        native_receipt = folder / 'episode-checkpoint.json'
        if not episode.is_dir() or native_receipt.exists():
            raise ValueError('missing owned episode or existing checkpoint evidence')
        # The program is the method's own (its package declares it); it runs in the method's interpreter with
        # argv = episode directory, qualified native interpreter, frozen source root.
        command = [str(python), '-B', '-c', _checkpoint(method)['program'], str(episode), str(native_python),
                   str(source_root)]
        result['command'] = command
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                           **{TAG: 'checkpoint-' + uuid.uuid4().hex})
        environment['PYTHONPATH'] = str(source_root / 'src')
        result['checkpoint_owner_tag'] = environment[TAG]
        # The platform does not import method code. The selected interpreter
        # inherits the frozen source environment, without loading a GPU backend.
        with (folder / 'terminal-persistence.log').open('x') as log:
            if run is None:
                from activebench.processes import run_stage
                run = run_stage
            completed = run(command, stdout=log, timeout=timeout_s,
                            receipt=folder / 'checkpoint-process.json', env=environment)
        result['returncode'] = completed.returncode
        ownership_stage = 'after'
        after = verify(proof_path, process_path, status.get('cleanup'), cell['command'])
        result['ownership_after'] = after
        current_proof = _json(proof_path) if policy != 'inherited_tag_v1' or proof_path.exists() else None
        if current_proof is not None and current_proof.get('schema') != expected_schema:
            raise ValueError('selected terminal ownership policy differs from acquisition proof after checkpoint')
        if policy == 'inherited_no_new_privs_v2' and (
                current_proof != selected_proof or after.get('proof') != selected_proof
                or after.get('process_receipt_sha256') != before.get('process_receipt_sha256')):
            raise ValueError('NNP ownership proof or acquisition process receipt changed across checkpoint')
        native = _json(native_receipt)
        checkpoint_process = _json(folder / 'checkpoint-process.json')
        if (checkpoint_process.get('returncode') != completed.returncode or
                checkpoint_process.get('remaining_owned_pids') != []):
            raise RuntimeError('checkpoint CPU process was not positively reaped')
        if (completed.returncode != 0 or native.get('schema') != 'raum_publication_checkpoint_v1'
                or native.get('complete') is not True or native.get('receipt_durable') is not True
                or native.get('remaining_owners') != {} or native.get('output') != str(episode.absolute())):
            raise RuntimeError('method checkpoint did not positively establish durable completion')
        result.update(complete=True, checkpoint_receipt=str(native_receipt),
                      checkpoint_receipt_sha256=hashlib.sha256(native_receipt.read_bytes()).hexdigest(),
                      native_publication_authentication=native.get('native_publication_authentication'))
        result['normal_reap'] = (before.get('normal_reap', True) is True
                                 and after.get('normal_reap', True) is True
                                 and not bool(checkpoint_process.get('terminated_owned_pids', [])))
        result['checkpoint_terminated_owned_pids'] = checkpoint_process.get('terminated_owned_pids', [])
        if not result['normal_reap']:
            # Durable diagnostic evidence is useful after forced cleanup, but
            # must never qualify the acquisition as a clean native run.
            result['complete'] = False
            raise RuntimeError('forced owned-process cleanup prevents normal-reap qualification')
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error))
        if hasattr(error, 'ownership_scan_failure'):
            result['ownership_scan_failure'] = dict(error.ownership_scan_failure, scan_stage=ownership_stage)
    finally:
        result['finished_monotonic_s'] = time.monotonic()
        _write(receipt_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proof', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--ownership-policy', choices=OWNERSHIP_POLICIES, default='inherited_tag_v1')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    if sys.argv[1:2] != ['launch']:
        parser.error('expected launch operation')
    args = parser.parse_args(sys.argv[2:])
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    launch(command, args.proof, args.tag, ownership_policy=args.ownership_policy)


if __name__ == '__main__':
    main()
