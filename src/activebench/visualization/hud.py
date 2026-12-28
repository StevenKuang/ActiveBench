"""CPU-only shared clock/action HUD; no runtime or ROS dependencies."""
import math
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _text(value, limit=110):
    return 'unknown' if value is None else str(value).replace('\n', ' ')[:limit]


def _seconds(value):
    return 'unknown' if type(value) not in (int, float) or not math.isfinite(value) else f'{value:.1f}s'


@lru_cache(maxsize=1)
def _fonts():
    try:
        return ImageFont.truetype('DejaVuSans.ttf', 27), ImageFont.truetype('DejaVuSans.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
        return font, font


def render_hud(status, planning=None):
    """Return one owned RGB uint8[180,900,3] image for both RViz layouts.

    The caller computes status once; this function does not sample another clock.
    Planning and execution remain independent, including during overlap.
    """
    image = Image.new('RGB', (900, 180), (16, 21, 29)); draw = ImageDraw.Draw(image)
    large, small = _fonts()
    elapsed = _seconds(status.get('episode_elapsed_s')); duration = _seconds(status.get('episode_duration_s'))
    draw.text((14, 7), f'{elapsed} / {duration}   {_text(status.get("clock_state"))}', font=large, fill=(120, 220, 255))
    kf = status.get('display_kf')
    if kf is not None:
        metric = status.get('kf_renderability') or {}
        ready = metric.get('available', False)
        metric_state = ('off' if metric.get('disabled') else
            'ready (older map)' if ready and metric.get('historical') else 'ready' if ready else 'pending')
        draw.text((530, 7), 'KF %s | native r%s' % (_text(kf.get('source_id'), 27), _text(kf.get('native_revision'), 8)),
            font=small, fill=(150, 225, 255))
        draw.text((530, 27), 't=%s | renderability %s' % (_seconds(kf.get('time_s')), metric_state),
            font=small, fill=(150, 225, 255))
    execution = status.get('execution_state') or {}
    planning = planning if planning is not None else status.get('planning_state') or {}
    terminal = status.get('last_runtime_terminal') or {}
    lines = [
        'Execution: %s | action %s | command %s' % (_text(execution.get('state')), _text(execution.get('action'), 24), _text(execution.get('command_id'), 64)),
        'Planning: %s | request %s | age %s' % (_text(planning.get('state')), _text(planning.get('request_id'), 60), _seconds(planning.get('age_s'))),
        'Last terminal: %s | reason %s' % (_text(terminal.get('type'), 30), _text(terminal.get('reason'), 85)),
        'Data age: RGB %s | executed pose %s | estimate %s' % tuple(_seconds(status.get(k)) for k in ('rgb_source_age_s', 'pose_source_age_s', 'estimated_source_age_s')),
        'Planning reason: %s' % _text(planning.get('reason'), 115),
    ]
    candidates = status.get('candidates')
    if candidates is not None:
        lines[-1] = 'Candidates: %s | n=%s selected=%s | %s | %s' % (
            _text(candidates.get('request_id'), 20), _text(candidates.get('count'), 3),
            _text(candidates.get('selected_row'), 3), _text(candidates.get('state'), 24),
            _text(candidates.get('reason'), 60))
    for i, line in enumerate(lines): draw.text((14, 49 + i*24), line, font=small, fill=(225, 230, 237))
    return np.array(image, dtype=np.uint8, copy=True)
