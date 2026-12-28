"""Bounded selection of whole, host-authenticated publication metadata only.

The runner owns authentication and episode lifetime. This class neither opens
payloads nor owns native pins, geometry, observations, or an event history.
"""
import hashlib
import json

from activebench.realtime_protocol import StatePublication, POSE_SOURCE_AGE_POLICIES


POLICY = "freshest_valid_anchor_v1"
MAX_RECORDS = 64
MAX_BYTES = 65536


def canonical_bytes(publication):
    return json.dumps(publication.to_dict(), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _order(publication):
    return (publication.planning_anchor.measurement_time_s, publication.state_ref.revision)


def identity(publication):
    """Bound event size even for rejected oversized references; hash exact bytes."""
    state = publication.state_ref.to_dict()
    anchor = publication.planning_anchor.to_dict()
    for obj, key in ((state, "payload_ref"), (anchor, "controller_anchor_id")):
        value = obj[key]
        if len(value) > 512:
            obj[key] = value[:512]
            obj[key + "_sha256"] = hashlib.sha256(value.encode()).hexdigest()
            obj[key + "_truncated"] = True
    return dict(state_ref=state, planning_anchor=anchor,
                publication_sha256=hashlib.sha256(canonical_bytes(publication)).hexdigest())


class FreshAnchorSelector:
    def __init__(self):
        self._records = {}
        self.retained_bytes = 0
        self.ready_seen = False

    def __len__(self):
        return len(self._records)

    def _event(self, action, publication=None, **fields):
        return dict(policy=POLICY, action=action, candidate_count=len(self),
                    retained_bytes=self.retained_bytes,
                    **(identity(publication) if publication is not None else {}), **fields)

    def admit(self, publication):
        """Caller passes only online, validated READY states from this runner."""
        if not isinstance(publication, StatePublication) or not publication.ready_for_planning:
            raise ValueError("selector requires authenticated READY publication")
        self.ready_seen = True
        size = len(canonical_bytes(publication))
        if size > MAX_BYTES:
            return [self._event("evicted", publication, reason="oversized_record", record_bytes=size)]
        revision = publication.state_ref.revision
        if revision in self._records:
            raise ValueError("selector revision already retained")
        self._records[revision] = (publication, size)
        self.retained_bytes += size
        events = []
        while len(self) > MAX_RECORDS or self.retained_bytes > MAX_BYTES:
            victim = min(self._records.values(), key=lambda item: _order(item[0]))[0]
            reason = "count_bound" if len(self) > MAX_RECORDS else "byte_bound"
            self._remove(victim)
            events.append(self._event("evicted", victim, reason=reason))
        return events

    def _remove(self, publication):
        _, size = self._records.pop(publication.state_ref.revision)
        self.retained_bytes -= size

    @staticmethod
    def rejection(publication, *, now, epoch, deadline, motion_generation,
                  last_planned_revision, max_source_age_s, delivered_anchors,
                  pose_source_age_policy='bounded_v1', anchor_motion_policy='stationary'):
        if pose_source_age_policy not in POSE_SOURCE_AGE_POLICIES:
            raise ValueError('unsupported pose_source_age_policy')
        state, anchor = publication.state_ref, publication.planning_anchor
        if state.revision <= last_planned_revision:
            return "submitted_floor"
        if now >= deadline:
            return "episode_deadline"
        if anchor_motion_policy == 'stationary' and anchor.motion_generation != motion_generation:
            return "motion_generation"
        delivered = delivered_anchors.get(anchor.controller_anchor_id)
        if delivered is None or delivered["anchor"] != anchor:
            return "anchor_not_delivered"
        age = now - epoch - anchor.measurement_time_s
        if age < 0:
            return "source_future"
        if pose_source_age_policy != 'no_upper_bound_v1' and age > max_source_age_s:
            return "source_expired"
        return None

    def prune(self, **context):
        events = []
        for publication, _ in sorted(tuple(self._records.values()), key=lambda item: _order(item[0])):
            reason = self.rejection(publication, **context)
            if reason is not None:
                self._remove(publication)
                events.append(self._event("expired" if reason == "source_expired" else "rejected",
                                          publication, reason=reason))
        return events

    def select(self, **context):
        events = self.prune(**context)
        selected = max((p for p, _ in self._records.values()), key=_order, default=None)
        events.append(self._event("selected" if selected is not None else "abstained", selected))
        return selected, events
