"""Bounded CPU direction-map preview of a completed native query score."""
from functools import lru_cache
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from activebench.visualization.diagnostics import scalar_colors


def direction_bins(query, width=96, height=48):
    """Return raw mean score and sample count; empty/unknown cells stay NaN.

    Outward world-gravity rays use azimuth atan2(y,x), elevation atan2(z,xy).
    This is an angular sample aggregation, not a camera image or probability.
    """
    if type(width) is not int or type(height) is not int or not 1 <= width <= 360 or not 1 <= height <= 180:
        raise ValueError('bounded direction grid required')
    arrays = query.get('arrays', query)
    points = np.asarray(arrays['map_points'])
    values = np.asarray(arrays['query'])
    known = np.asarray(arrays['query_known'])
    position = np.asarray(query['query_position'], dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) > 50000 or
            values.shape != (len(points),) or known.shape != values.shape or known.dtype != np.bool_ or
            position.shape != (3,) or not np.isfinite(position).all()):
        raise ValueError('invalid bounded query arrays/position')
    rays = points.astype(np.float64) - position
    valid = known & np.isfinite(values) & np.isfinite(rays).all(axis=1)
    lengths = np.linalg.norm(rays, axis=1)
    valid &= lengths > 0
    rays = rays[valid]; scores = values[valid].astype(np.float64)
    azimuth = np.arctan2(rays[:, 1], rays[:, 0])
    elevation = np.arctan2(rays[:, 2], np.hypot(rays[:, 0], rays[:, 1]))
    x = np.clip(np.floor((azimuth + math.pi) / (2*math.pi) * width).astype(np.int64), 0, width-1)
    y = np.clip(np.floor((math.pi/2 - elevation) / math.pi * height).astype(np.int64), 0, height-1)
    index = y*width+x
    counts = np.bincount(index, minlength=width*height).reshape(height, width)
    sums = np.bincount(index, weights=scores, minlength=width*height).reshape(height, width)
    means = np.full((height, width), np.nan, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts>0)
    return means, counts


@lru_cache(maxsize=1)
def _fonts():
    try: return ImageFont.truetype('DejaVuSans.ttf', 20), ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        font = ImageFont.load_default(); return font, font


def _text(value, limit=105):
    return 'unknown' if value is None else str(value).replace('\n', ' ')[:limit]


def render_renderability(query_or_none, statusdict):
    """Return RGB[360,720]; caller caches by actual query/basis/status identity."""
    image = Image.new('RGB', (720,360), (28,31,36)); draw = ImageDraw.Draw(image)
    title, font = _fonts()
    draw.text((10,5), 'Native view-dependent renderability score', font=title, fill='white')
    draw.text((10,31), 'Query direction map (world gravity basis)', font=font, fill=(190,210,225))
    if query_or_none is None:
        draw.rectangle((10,105,709,313), fill=(115,115,115))
        draw.text((20,130), 'No completed query: '+_text(statusdict.get('reason')), font=font, fill='white')
        draw.text((20,155), 'Unknown measurement; no heatmap or zero score substituted.', font=font, fill='white')
    else:
        query = query_or_none; means, counts = direction_bins(query)
        revision = query.get('native_revision', query.get('source_revision', query.get('revision')))
        source_time = query.get('source_time_s'); position = query.get('query_position')
        kind = query.get('query_view_kind', 'unknown')
        historical = statusdict.get('historical', query.get('historical', False))
        draw.text((10,50), 'Native revision %s | time %s | view %s (%s)' % (_text(revision,20), _text(source_time,20), _text(kind,30), _text(query.get('query_position_id'),20)), font=font, fill='white')
        draw.text((10,68), 'Query position %s | historical %s | age %s' % (_text(position,65), _text(historical,8), _text(statusdict.get('age_s'),20)), font=font, fill='white')
        colors = np.rint(scalar_colors(1-means, counts>0)*255).astype(np.uint8)
        heatmap = Image.fromarray(colors).resize((700,208), resample=Image.Resampling.NEAREST)
        image.paste(heatmap,(10,105))
        draw.text((10,87), 'Azimuth -180 to +180 deg; elevation +90 (top) to -90 (bottom)',font=font,fill=(190,210,225))
        draw.text((10,316), 'Samples %d | cells %d | gray unknown | %s' % (counts.sum(),np.count_nonzero(counts),_text(statusdict.get('reason'),65)),font=font,fill='white')
    legend = np.linspace(0,1,180)[None,:]
    strip = np.rint(scalar_colors(1-legend,np.ones_like(legend,dtype=bool))*255).astype(np.uint8)
    image.paste(Image.fromarray(strip).resize((180,12),resample=Image.Resampling.NEAREST),(10,342))
    draw.text((198,338), '0 low / 1 high native score; not calibrated probability',font=font,fill='white')
    return np.array(image,dtype=np.uint8,copy=True)


def render_kf_view(bundle, reason='KF renderability has not been computed'):
    """Exact KF camera grid; fixed HUD carries identity and status text."""
    if bundle is None:
        image = Image.new('RGB', (640, 360), (65, 68, 73))
        draw = ImageDraw.Draw(image)
        title, font = _fonts()
        draw.text((20, 115), 'KF perspective renderability unavailable', font=title, fill='white')
        draw.text((20, 155), _text(reason, 85), font=font, fill='white')
        draw.text((20, 180), 'No other viewpoint score is substituted.', font=font, fill='white')
        return np.array(image, dtype=np.uint8)
    rgb = np.array(bundle['metric_rgb'], dtype=np.uint8, copy=True)
    mask = np.asarray(bundle['valid_mask'], dtype=bool)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or mask.shape != rgb.shape[:2]:
        raise ValueError('KF renderability must match its camera image grid')
    rgb[~mask] = 115
    return rgb
