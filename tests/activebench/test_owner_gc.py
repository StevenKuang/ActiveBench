import gc

import pytest

from activebench.owner_gc import DEFAULT_POLICY, ENV, OwnerGc


def test_unset_environment_takes_the_default_policy_and_records_where_it_came_from(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    before = gc.get_threshold()
    owner = OwnerGc()
    assert DEFAULT_POLICY == 'freeze_no_full_v1' and owner.policy == DEFAULT_POLICY and owner.declared
    try:
        owner.begin()
        assert gc.get_threshold()[2] > 10**8          # no automatic full collection during the acquisition
    finally:
        owner.end()
    receipt = owner.receipt()
    assert gc.get_threshold() == before
    assert receipt['policy'] == 'freeze_no_full_v1' and receipt['policy_source'] == 'default'
    assert receipt['collections_during_acquisition'][2] == 0


def test_cpython_collector_stays_selectable_and_changes_nothing(monkeypatch):
    monkeypatch.setenv(ENV, 'default_v1')
    before, frozen = gc.get_threshold(), gc.get_freeze_count()
    owner = OwnerGc()
    owner.begin()
    assert gc.get_threshold() == before and gc.get_freeze_count() == frozen
    owner.end()
    receipt = owner.receipt()
    assert receipt['policy'] == 'default_v1' and receipt['policy_source'] == 'environment'
    assert receipt['thresholds_acquisition'] == list(before) and 'frozen_objects' not in receipt
    assert OwnerGc('freeze_no_full_v1').policy_source == 'argument'


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError):
        OwnerGc('aggressive')


def test_freeze_policy_suppresses_full_collections_and_restores():
    before = gc.get_threshold()
    frozen_before = gc.get_freeze_count()   # the interpreter may start with a frozen set
    owner = OwnerGc('freeze_no_full_v1')
    try:
        owner.begin()
        assert gc.get_freeze_count() > frozen_before
        assert gc.get_threshold()[:2] == before[:2] and gc.get_threshold()[2] > 10**8
        start_full = gc.get_stats()[2]['collections']
        garbage = []
        for i in range(200000):          # enough young collections to normally trigger a full one
            node = {'i': i}
            node['self'] = node          # reference cycles stay collectable by young generations
            if i % 1000 == 0:
                garbage.append(node)
        assert gc.get_stats()[2]['collections'] == start_full
    finally:
        owner.end()
    receipt = owner.receipt()
    assert gc.get_threshold() == before and gc.get_freeze_count() == frozen_before
    assert receipt['policy'] == 'freeze_no_full_v1'
    assert receipt['collections_during_acquisition'][2] == 0
    assert receipt['thresholds_after'] == list(before)
    owner.end()                          # idempotent
    assert owner.receipt() == receipt
