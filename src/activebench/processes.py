"""Owned stage process groups and a measured GPU-release boundary."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from activebench.configuration import write_json


def group_members(pgid):
    members = []
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().split(') ', 1)[1].split()
            if int(fields[2]) == pgid and fields[0] != 'Z':
                members.append(int(path.parent.name))
        except (OSError, ValueError, IndexError):
            pass
    return members


def gpu_usage():
    try:
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used',
            '--format=csv,noheader,nounits'], text=True, timeout=5)
        return {row.split(',')[0].strip(): int(row.split(',')[1])
                for row in raw.strip().splitlines()}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run_stage(command, *, stdout, timeout, receipt, env=None):
    """Wait for the stage; terminate only its own leftover children on exit."""
    baseline = gpu_usage()
    proc = subprocess.Popen(command, stdout=stdout, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
    record = {'pid': proc.pid, 'pgid': proc.pid, 'command': command,
              'gpu_used_mib_before': baseline}
    write_json(receipt, record)
    try:
        code = proc.wait(timeout=timeout)
        return subprocess.CompletedProcess(command, code)
    finally:
        leftovers = group_members(proc.pid)
        record['terminated_owned_pids'] = leftovers
        if leftovers:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5
            while group_members(proc.pid) and time.monotonic() < deadline:
                time.sleep(.1)
            if group_members(proc.pid):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        proc.wait(timeout=10)
        record.update(returncode=proc.returncode, remaining_owned_pids=group_members(proc.pid),
                      gpu_used_mib_after=gpu_usage())
        write_json(receipt, record)
        if record['remaining_owned_pids']:
            raise RuntimeError('owned stage processes did not exit; refusing next stage')


RELEASE_CHECKS = ('gpu_memory_baseline_v1', 'acquisition_group_exited_v1')


def wait_for_release(episode_dir, timeout=60., tolerance_mib=1024, check='gpu_memory_baseline_v1'):
    """Require memory to return near the pre-acquisition baseline; never kill outsiders.

    ``acquisition_group_exited_v1`` is for concurrent offline cells, whose GPU memory is shared by
    design: the caller verified foreign GPU compute before its first launch, and each cell then
    requires only that its acquisition process group has exited (recorded in the handoff file)."""
    if check not in RELEASE_CHECKS:
        raise ValueError('unknown release check %r' % (check,))
    episode_dir = Path(episode_dir)
    receipt = episode_dir / 'acquisition-process.json'
    if not receipt.exists():
        # Archived acquisition already exited, but lacks a measured baseline.
        raise RuntimeError('missing acquisition process receipt; cannot verify GPU handoff')
    previous = json.loads(receipt.read_text())
    if group_members(previous['pgid']):
        raise RuntimeError('acquisition process group is still alive')
    if check == 'acquisition_group_exited_v1':
        write_json(episode_dir / 'reconstruction-handoff.json',
                   {'check': check, 'remaining_owned_pids': [], 'current_used_mib': gpu_usage(),
                    'baseline_used_mib': previous.get('gpu_used_mib_before'), 'released': True})
        return
    baseline = previous['gpu_used_mib_before']
    deadline = time.monotonic() + timeout
    while True:
        current = gpu_usage()
        released = (baseline is not None and current is not None and baseline.keys() == current.keys()
                    and all(current[key] <= baseline[key] + tolerance_mib for key in baseline))
        record = {'baseline_used_mib': baseline, 'current_used_mib': current,
                  'tolerance_mib': tolerance_mib, 'released': released,
                  'remaining_owned_pids': group_members(previous['pgid'])}
        write_json(episode_dir / 'reconstruction-handoff.json', record)
        if released and not record['remaining_owned_pids']:
            return
        if time.monotonic() >= deadline or baseline is None or current is None:
            raise RuntimeError('GPU release could not be verified; inspect reconstruction-handoff.json (unrelated processes were not killed)')
        time.sleep(1)
