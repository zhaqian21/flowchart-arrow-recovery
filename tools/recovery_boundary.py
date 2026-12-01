"""Read-only, local boundary evidence in the original raster resolution."""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from recovery_native import fit_transform


def _outline_samples(contour, count=64):
    points = np.asarray(contour, dtype=float).reshape(-1, 2)
    starts, delta = points, np.roll(points, -1, axis=0) - points
    length = np.linalg.norm(delta, axis=1)
    keep = length > 1e-8
    starts, delta, length = starts[keep], delta[keep], length[keep]
    if not len(length):
        return None
    cumulative = np.r_[0., length.cumsum()]
    stops = (np.arange(count) + .5) / count * cumulative[-1]
    segment = np.minimum(np.searchsorted(cumulative, stops, side='right') - 1, len(length)-1)
    tangent = delta[segment] / length[segment, None]
    location = starts[segment] + tangent * (stops - cumulative[segment])[:, None]
    return location, tangent


class BoundaryEvidence:
    """Partial edge support is positive; missing closure is never a veto.

    A contradiction needs dispersed, unmasked, almost-white flat source
    regions where the proposed border would be. Other missing evidence is
    unknown, including low contrast, text occlusion and image boundaries.
    """
    def __init__(self, png, inputs):
        with Image.open(png) as image:
            rgba = ImageOps.exif_transpose(image).convert('RGBA')
        self.white = Image.new('RGB', rgba.size, 'white')
        self.white.paste(rgba, mask=rgba.getchannel('A'))
        self.inputs = inputs
        self.factor, self.offset = fit_transform(self.white.size, inputs.ink.shape[::-1],
                                                 inputs.registration_shift_px)
        self.native_scale = inputs.scale / math.sqrt(float(np.prod(self.factor)))
        text = inputs.text_mask
        if text is None:
            text = np.zeros(inputs.ink.shape, bool)
        radius = max(1, round(.5 * inputs.scale))
        self.text = cv2.dilate(text.astype('uint8'), np.ones((2*radius+1, 2*radius+1), 'uint8'))
        self.cache = {}

    def check(self, node):
        key = np.asarray(node.contour, dtype='float32').tobytes()
        if key in self.cache:
            return self.cache[key]
        contour = (np.asarray(node.contour) - self.offset) / self.factor
        sampled = _outline_samples(contour)
        result = dict(status='unknown', supported_fraction=0., clear_fraction=0.,
                      observable_fraction=0., arcs=[])
        if sampled is None:
            return result
        points, tangent = sampled
        normal = tangent[:, ::-1] * [-1., 1.]
        extent = np.ptp(contour, axis=0)
        radius = max(2, round(min(2 * self.native_scale, .2 * max(1, extent.min()))))
        side = max(1., min(self.native_scale, .1 * max(1, extent.min())))
        normal_offsets = np.arange(-radius-1, radius+2, dtype=float)
        tangent_offsets = np.array([-side, 0., side])
        grid = (points[:, None, None] + normal[:, None, None] * normal_offsets[None, :, None, None]
                + tangent[:, None, None] * tangent_offsets[None, None, :, None])
        lo = np.maximum(0, np.floor(grid.min(axis=(0, 1, 2))) - 2).astype(int)
        hi = np.minimum(self.white.size, np.ceil(grid.max(axis=(0, 1, 2))) + 3).astype(int)
        if np.any(hi <= lo):
            return result
        rgb = np.asarray(self.white.crop(tuple(np.r_[lo, hi]))).astype('float32')
        local = grid - lo
        shape = grid.shape[:-1]
        values = cv2.remap(rgb, local[..., 0].reshape(-1, 3).astype('float32'),
                           local[..., 1].reshape(-1, 3).astype('float32'), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).reshape(*shape, 3)
        analysis = grid * self.factor + self.offset
        masked = cv2.remap(self.text, analysis[..., 0].reshape(-1, 3).astype('float32'),
                           analysis[..., 1].reshape(-1, 3).astype('float32'), cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=1).reshape(shape).any(axis=(1, 2))
        outside = ((grid[..., 0] < 1) | (grid[..., 1] < 1) |
                   (grid[..., 0] >= self.white.width-1) | (grid[..., 1] >= self.white.height-1)).any(axis=(1, 2))
        observable = ~masked & ~outside
        # A border edge changes across the normal while retaining its position
        # over a small tangential neighbourhood. Single dark pixels do not
        # establish an extended boundary segment.
        across = np.abs(values[:, 2:] - values[:, :-2]).max(axis=3) / 2
        along = np.abs(values[:, 1:-1, 2] - values[:, 1:-1, 0]).max(axis=2) / (2 * side)
        aligned = (across >= 8) & (across >= along[:, :, None])
        support = observable & (aligned.sum(axis=2) >= 2).any(axis=1)
        flat = np.ptp(values.reshape(len(points), -1), axis=1) <= 2
        near_white = values.reshape(len(points), -1).min(axis=1) >= 253
        clear = observable & flat & near_white
        arcs = []
        for index in range(8):
            window = slice(index*8, (index+1)*8)
            arcs.append(dict(index=index, supported=int(support[window].sum()),
                             clear=int(clear[window].sum()), observable=int(observable[window].sum())))
        support_arcs = sum(a['supported'] >= 3 for a in arcs)
        clear_arcs = sum(a['clear'] >= 4 for a in arcs)
        normals = normal[support]
        opposed = len(normals) > 1 and float((normals @ normals.T).min()) < -.3
        status = 'unknown'
        if support.mean() >= .3 and support_arcs >= 3 and opposed:
            status = 'supported'
        elif support.mean() <= .05 and clear.mean() >= .65 and clear_arcs >= 6:
            status = 'contradicted'
        result.update(status=status, supported_fraction=round(float(support.mean()), 4),
                      clear_fraction=round(float(clear.mean()), 4),
                      observable_fraction=round(float(observable.mean()), 4),
                      search_radius_native=radius, arcs=arcs)
        self.cache[key] = result
        return result
