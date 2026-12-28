"""Workspace box a method receives as the factory option ``scene_bbox``.

A method that declares the prior ``workspace_bounds`` receives one axis-aligned box,
(2, 3) [[min x, y, z], [max x, y, z]] in metres, Habitat world, Y up. Before this setting it was
always the scene's own box (``DynamicSceneSim.workspace_aabb()``), which carries scene
information: its extent, its floor and its ceiling. ACTIVEBENCH_WORKSPACE_BOX_POLICY selects the
box of a run; the realtime manifest's ``runtime.workspace_box`` receipt records the policy, where
it came from, the box under the policy and the scene's box.

Policies (``scene_v1`` is the default):

- ``scene_v1``: the scene's own box, delivered unchanged under the scene's own source label
  (``scene_declared_workspace_v1``, ``simulator_scene_aabb_gt`` or
  ``gs_stage_workspace_aabb_gt_v1``), as every run before the setting existed.
- ``start_box_40x40x10_v1``: a box that carries no scene information: the episode start position
  minus 20.1 m / plus 19.9 m in x and in z, minus 2.1 m / plus 7.9 m in y (40 x 40 x 10 m). Its
  source label is the policy name, never a scene label.

Declared exception: ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS is a comma-separated list of method
names (the ``--agent`` name, compared exactly; surrounding whitespace is stripped and empty
entries are ignored) that keep ``scene_v1`` while the policy variable names another policy.
Their receipt says so (``scene_box_exception``, ``policy_source`` ``environment_exception``).
Under ``scene_v1`` the list has no effect.

Only the box handed to a method factory is selected here. ``workspace_aabb()`` is unchanged, so
offline preparation (collision proxies, coverage references, the editor) keeps the scene's box.
An explicit ``scene_bbox`` in ``--agent-options`` keeps its precedence and its own label, and a
method that does not declare ``workspace_bounds`` receives no box under any policy.
"""
import os

import numpy as np

ENV = 'ACTIVEBENCH_WORKSPACE_BOX_POLICY'
SCENE_METHODS_ENV = 'ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS'
SCHEMA = 'activebench_workspace_box_v1'
SCENE_POLICY = 'scene_v1'
# Start-centred policies: (min, max) offset of the box faces from the episode start position per
# world axis, in metres (Habitat world, Y up). A further start-centred policy is one more entry.
START_BOX_OFFSETS_M = {
    'start_box_40x40x10_v1': {'x': (-20.1, 19.9), 'y': (-2.1, 7.9), 'z': (-20.1, 19.9)},
}
POLICIES = (SCENE_POLICY,) + tuple(START_BOX_OFFSETS_M)
DEFAULT_POLICY = SCENE_POLICY
# Campaign cell identity entry under a campaign policy other than scene_v1 (activebench.realtime_campaign).
IDENTITY_KEY = 'workspace_box_policy'


def resolve_policy(policy=None):
    """(policy, policy_source) of the run: the argument, else the environment variable, else the default."""
    source = 'argument'
    if policy is None:
        policy, source = os.environ.get(ENV), 'environment'
    if policy is None:
        policy, source = DEFAULT_POLICY, 'default'
    if policy not in POLICIES:
        raise ValueError('unsupported %s %r (expected one of %s)' % (ENV, policy, ', '.join(POLICIES)))
    return policy, source


def scene_methods():
    """Method names of ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS, in the declared order."""
    return [name.strip() for name in os.environ.get(SCENE_METHODS_ENV, '').split(',') if name.strip()]


def method_policy(agent, policy=None):
    """Policy that applies to one method, named as its cell's ``--agent``.

    Returns ``policy`` and ``policy_source`` of that method, the run's ``campaign_policy``, the
    parsed ``scene_methods`` and ``scene_box_exception``: true only when the campaign policy is
    not ``scene_v1`` and the list names the method, which then keeps ``scene_v1``.
    """
    campaign, source = resolve_policy(policy)
    methods = scene_methods()
    exception = campaign != SCENE_POLICY and agent in methods
    return {'policy': SCENE_POLICY if exception else campaign,
            'policy_source': 'environment_exception' if exception else source,
            'campaign_policy': campaign, 'scene_box_exception': exception, 'scene_methods': methods}


def _rows(box):
    """JSON rows of a box; a non-finite value (possible only in a scene's own box) is recorded as null."""
    return [[float(value) if np.isfinite(value) else None for value in row] for row in box]


def resolve(scene_box, scene_receipt, start_position, agent, policy=None):
    """Box and source label of ``scene_bbox`` for one method, with the manifest receipt.

    ``scene_box`` and ``scene_receipt`` are the result of ``DynamicSceneSim.workspace_aabb()``.
    ``start_position`` is the episode start position (x, y, z) in the same world frame, or a
    zero-argument callable returning it: only a start-centred policy evaluates it, so ``scene_v1``
    adds no simulator call and passes the scene's box through as it is (unvalidated, as before).
    ``agent`` is the method's ``--agent`` name (see ``method_policy``).
    Returns ``(box, receipt)``; ``receipt['source']`` is the label to record for ``scene_bbox``.
    """
    applied = method_policy(agent, policy)
    policy = applied['policy']
    scene_box = np.array(scene_box, dtype=np.float64)
    if scene_box.shape != (2, 3):
        raise ValueError('scene workspace box must have shape (2, 3)')
    scene_source = scene_receipt['source']
    receipt = {'schema': SCHEMA, 'policy': policy, 'policy_source': applied['policy_source'], 'env': ENV,
               'campaign_policy': applied['campaign_policy'], 'scene_box_exception': applied['scene_box_exception'],
               'scene_methods': applied['scene_methods']}
    if policy == SCENE_POLICY:
        box = scene_box.copy()
        receipt.update(source=scene_source, box=_rows(box))
    else:
        offsets = START_BOX_OFFSETS_M[policy]
        start = np.asarray(start_position() if callable(start_position) else start_position, dtype=np.float64)
        if start.shape != (3,) or not np.isfinite(start).all():
            raise ValueError('%s requires a finite episode start position (x, y, z)' % policy)
        box = start + np.array([[offsets[axis][side] for axis in 'xyz'] for side in (0, 1)], dtype=np.float64)
        if not np.isfinite(box).all() or not np.all(box[1] > box[0]):
            raise ValueError('%s does not give a finite box with min < max' % policy)
        receipt.update(source=policy, box=_rows(box), start_position=start.tolist())
    receipt.update(scene_source=scene_source, scene_box=_rows(scene_box))
    return box, receipt


def identity_entry(agent, policy=None):
    """Campaign cell identity entry of one method's cell.

    Nothing while the campaign policy is ``scene_v1``, whatever the exception list says: cells
    frozen before the setting existed flew the scene's box and keep their identity. Under another
    campaign policy every cell freezes the policy that applies to its own method,
    ``{'workspace_box_policy': policy}`` (``scene_v1`` for a method of the exception list).
    """
    applied = method_policy(agent, policy)
    return {} if applied['campaign_policy'] == SCENE_POLICY else {IDENTITY_KEY: applied['policy']}


def require_frozen_policy(identity_data, agent, policy=None):
    """Refuse to launch a frozen campaign cell when its process would resolve another entry.

    A cell process inherits the campaign owner's environment and resolves both variables from it,
    so the owner compares the same resolution with the frozen identity before each launch.
    """
    frozen = {IDENTITY_KEY: identity_data[IDENTITY_KEY]} if IDENTITY_KEY in identity_data else {}
    current = identity_entry(agent, policy)
    if current != frozen:
        def described(entry):
            return entry.get(IDENTITY_KEY, 'no entry (campaign policy %s)' % SCENE_POLICY)
        raise ValueError('workspace box policy changed since freeze: the cell of %s is frozen with %s, this environment '
                         'gives %s; restore %s and %s or choose a new --out-dir'
                         % (agent, described(frozen), described(current), ENV, SCENE_METHODS_ENV))
