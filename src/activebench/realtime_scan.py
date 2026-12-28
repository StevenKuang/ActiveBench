"""Opt-in continuous yaw authority, separate from ordinary pose actions."""
from dataclasses import dataclass
import math

CAPABILITY = 'continuous_scan_control_v1'
YAW_CONVENTION = 'camera_pose_world_yaw_pitch_v1'

@dataclass(frozen=True)
class ScanControlReply:
    kind: str
    scan_id: str = None
    yaw_rad: float = None
    yaw_rate_rad_s: float = None
    sequence: int = None

    def __post_init__(self):
        expected = {'scan_start': {'scan_id','yaw_rad','yaw_rate_rad_s'},
                    'scan_renew': {'scan_id','sequence'}, 'scan_cancel': {'scan_id'}, 'no_command': set()}
        if not isinstance(self.kind,str) or self.kind not in expected:
            raise ValueError('unsupported scan control kind')
        present = {k for k in ('scan_id','yaw_rad','yaw_rate_rad_s','sequence') if getattr(self,k) is not None}
        if present != expected[self.kind]:
            raise ValueError('scan control fields do not match kind')
        if self.scan_id is not None and (not isinstance(self.scan_id,str) or not self.scan_id):
            raise ValueError('scan_id must be nonempty string')
        if self.kind == 'scan_start':
            for name, value in (('yaw_rad',2*math.pi),('yaw_rate_rad_s',math.pi/3)):
                actual = getattr(self,name)
                if isinstance(actual,bool) or not isinstance(actual,(float,int)) or not math.isfinite(actual) or actual != value:
                    raise ValueError('continuous scan requires fixed ' + name)
        if self.sequence is not None and (isinstance(self.sequence,bool) or not isinstance(self.sequence,int) or self.sequence < 1):
            raise ValueError('scan renewal sequence must be positive integer')

    @classmethod
    def start(cls, scan_id, yaw_rad=2*math.pi, yaw_rate_rad_s=math.pi/3):
        return cls('scan_start',scan_id,yaw_rad,yaw_rate_rad_s)
    @classmethod
    def renew(cls, scan_id, sequence): return cls('scan_renew',scan_id,sequence=sequence)
    @classmethod
    def cancel(cls, scan_id): return cls('scan_cancel',scan_id)
    @classmethod
    def no_command(cls): return cls('no_command')
    def to_dict(self):
        return {k:v for k,v in vars(self).items() if v is not None}
    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload,dict) or 'kind' not in payload:
            raise ValueError('scan control must be an object with kind')
        known={'kind','scan_id','yaw_rad','yaw_rate_rad_s','sequence'}
        if set(payload)-known or any(v is None for v in payload.values()):
            raise ValueError('unknown or null scan control fields')
        return cls(**payload)

class ScanPath:
    """Signed unwrapped yaw path; CameraPose controls XYZ/yaw/pitch, not roll."""
    is_scan = True
    length = 0.
    def __init__(self, pose, yaw_rad=2*math.pi):
        self.start = pose.copy()
        self.yaw_rad = yaw_rad
        self.target = self.pose_at(1.)
    def pose_at(self, fraction):
        fraction = min(1.,max(0.,float(fraction)))
        result=self.start.copy()
        result.yaw=self.start.yaw+self.yaw_rad*fraction
        return result

@dataclass
class ScanAuthority:
    scan_id: str
    command_id: str
    start_monotonic_s: float
    goal_monotonic_s: float
    lease_end_monotonic_s: float
    source_sequence: int
    renewal_sequence: int = 0
    status: str = 'active'

    def renewal_rejection(self, reply, request, record, *, now, created, epoch, deadline, ttl_s=2., max_source_age_s=2.):
        if self.status != 'active' or now >= min(self.lease_end_monotonic_s,self.goal_monotonic_s):
            return 'scan_not_active'
        if reply.scan_id != self.scan_id: return 'scan_identity_mismatch'
        if request['state_ref'] is not None: return 'scan_requires_state_free_anchor'
        if now >= deadline or created >= deadline: return 'deadline_before_submission'
        if created < request['submitted_monotonic_s'] or created > now: return 'invalid_completion_time'
        if now >= min(created+min(ttl_s,2.),deadline): return 'scan_lease_expired'
        source=epoch+request['reference_time_s']
        if source > min(request['submitted_monotonic_s'],now): return 'source_reference_future'
        if now-source > min(max_source_age_s,2.): return 'source_age_exceeded'
        if record is None: return 'scan_anchor_not_delivered'
        packet=record['packet']
        if packet.availability_monotonic_s > request['submitted_monotonic_s']: return 'scan_anchor_not_available_at_request'
        if (packet.controller_anchor_id != request['anchor_id'] or packet.measurement_time_s != request['reference_time_s']
                or packet.motion_generation != request['motion_generation']): return 'scan_anchor_mismatch'
        lineage=record.get('scan_lineage')
        if lineage != {'scan_id':self.scan_id,'command_id':self.command_id,'start_monotonic_s':self.start_monotonic_s}:
            return 'scan_anchor_lineage_mismatch'
        if source < self.start_monotonic_s: return 'scan_anchor_before_start'
        if reply.sequence <= self.renewal_sequence: return 'scan_renewal_sequence_not_increasing'
        if packet.sequence <= self.source_sequence: return 'scan_source_sequence_not_increasing'
        return None

    def renew(self, reply, record, *, created, deadline, ttl_s=2.):
        self.renewal_sequence=reply.sequence
        self.source_sequence=record['packet'].sequence
        self.lease_end_monotonic_s=max(self.lease_end_monotonic_s,min(created+min(ttl_s,2.),deadline))
