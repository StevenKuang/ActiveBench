"""Garbage-collection policy of the realtime owner (simulator) process.

The owner loop renders, controls and checks collisions on one thread. CPython's automatic
generation-2 collections scan every tracked object and grew to 24-64 ms on the reference
workstation (about twice that on another GPU node) as the owner retained objects during the
episode; they landed at nearly the same scene times for every method and cost a 10 Hz RGB
tick there. With a streaming
method the owner retains about 1.9 M objects and each collection takes hundreds of ms: 28 of
3000 RGB ticks missed, none with ``freeze_no_full_v1``.

Policies (``freeze_no_full_v1`` is the default since 2026-11-10; ACTIVEBENCH_OWNER_GC_POLICY
selects another one; the manifest's ``runtime.owner_gc`` receipt records the policy and where
it came from):

- ``freeze_no_full_v1``: before the epoch, one full collection and ``gc.freeze()`` (setup
  objects leave the scanned generations); during acquisition no automatic generation-2
  collection (young generations still run); after acquisition the previous thresholds are
  restored, the freeze is undone and one full collection runs outside the budget.
- ``default_v1``: CPython's collector, as every run before 2026-11-10 that did not set the
  variable; only the receipt is recorded.

Only the owner process is affected. Method processes keep their own collector: their
compute is part of what the benchmark measures.
"""
import gc
import os
import time

ENV = 'ACTIVEBENCH_OWNER_GC_POLICY'
POLICIES = ('default_v1', 'freeze_no_full_v1')
DEFAULT_POLICY = 'freeze_no_full_v1'
_NO_FULL_THRESHOLD = 1 << 30


def _collections():
    return [entry['collections'] for entry in gc.get_stats()]


class OwnerGc:
    def __init__(self, policy=None):
        source = 'argument'
        if policy is None:
            policy, source = os.environ.get(ENV), 'environment'
        if policy is None:
            policy, source = DEFAULT_POLICY, 'default'
        if policy not in POLICIES:
            raise ValueError('unsupported %s %r (expected one of %s)' % (ENV, policy, ', '.join(POLICIES)))
        self.policy = policy
        self.policy_source = source
        self._saved = None
        self._receipt = None

    @property
    def declared(self):
        """Always true since the policy has a default; kept for the callers that test it."""
        return self.policy is not None

    def begin(self):
        if not self.declared:
            return
        receipt = {'schema': 'activebench_owner_gc_v1', 'policy': self.policy, 'policy_source': self.policy_source,
                   'env': ENV, 'thresholds_before': list(gc.get_threshold()),
                   'frozen_before': gc.get_freeze_count()}
        if self.policy == 'freeze_no_full_v1':
            t0 = time.perf_counter()
            receipt['setup_collected'] = gc.collect()
            gc.freeze()
            receipt['setup_collect_and_freeze_s'] = time.perf_counter() - t0
            receipt['frozen_objects'] = gc.get_freeze_count()
            self._saved = gc.get_threshold()
            gc.set_threshold(self._saved[0], self._saved[1], _NO_FULL_THRESHOLD)
        receipt['thresholds_acquisition'] = list(gc.get_threshold())
        receipt['collections_at_epoch'] = _collections()
        self._receipt = receipt

    def end(self):
        if not self.declared or self._receipt is None or 'collections_after_acquisition' in self._receipt:
            return
        receipt = self._receipt
        after = _collections()
        receipt['collections_after_acquisition'] = after
        receipt['collections_during_acquisition'] = [b - a for a, b in zip(receipt['collections_at_epoch'], after)]
        receipt['tracked_objects_at_end'] = len(gc.get_objects())
        if self._saved is not None:
            gc.set_threshold(*self._saved)
            gc.unfreeze()
            t0 = time.perf_counter()
            receipt['post_acquisition_collected'] = gc.collect()
            receipt['post_acquisition_collect_s'] = time.perf_counter() - t0
            self._saved = None
        receipt['thresholds_after'] = list(gc.get_threshold())
        receipt['frozen_after'] = gc.get_freeze_count()

    def receipt(self):
        return None if self._receipt is None else dict(self._receipt)
