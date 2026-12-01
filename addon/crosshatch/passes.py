"""Getting render passes in and hatched images out, through the OpenImageIO bundled with Blender."""

import math
import os
import tempfile

import numpy as np
import OpenImageIO as oiio

from .hatch import Frame, luminance

class PassError(Exception):
    pass


class MissingPasses(PassError):
    """The render lacks what hatching reads; rendering again with the passes on fixes it."""


def read_layers(path):
    """Every channel in an EXR, keyed by its full name ("ViewLayer.Normal.X"). Blender 5 writes each pass
    as its own part of the file, so every part is read."""
    inp = oiio.ImageInput.open(path)
    if not inp:
        raise PassError(f"Cannot open {path}: {oiio.geterror()}")
    out, part = {}, 0
    try:
        while inp.seek_subimage(part, 0):
            spec = inp.spec()
            pixels = inp.read_image(part, 0, 0, spec.nchannels, oiio.FLOAT)
            for i, name in enumerate(spec.channelnames):
                out[name] = pixels[..., i]
            part += 1
    finally:
        inp.close()
    return out


def read_display(path):
    """An 8-bit image as (H, W, 3) values 0..1."""
    buf = oiio.ImageBuf(path)
    px = buf.get_pixels(oiio.FLOAT)
    if px is None or px.size == 0:
        raise PassError(f"Cannot read {path}")
    return px[..., :3] if px.shape[-1] >= 3 else np.repeat(px[..., :1], 3, -1)


def to_display(linear):
    """sRGB encoding, for renders read back only as linear EXR (the scene's view transform is not applied)."""
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def frame_from_layers(layers, view_layer=None, display=None, span=0.001, ortho=False, far=1e9, need_ids=False):
    """need_ids: treat a missing Cryptomatte Object pass as missing, so the caller renders again with it."""
    prefixes = sorted({k.split('.', 1)[0] for k in layers if k.count('.') >= 2})
    if not prefixes:
        raise MissingPasses("The file has no view layer passes; save it as OpenEXR MultiLayer")
    prefix = view_layer if view_layer in prefixes else prefixes[0]

    def get(pass_name, channels):
        for chans in (channels, channels.lower()):  # Cryptomatte channels are lower case
            keys = [f"{prefix}.{pass_name}.{c}" for c in chans]
            if all(k in layers for k in keys):
                return np.stack([layers[k] for k in keys], -1)
        return None

    depth, normal = get('Depth', 'Z'), get('Normal', 'XYZ')
    missing = [name for name, v in (('Z', depth), ('Normal', normal)) if v is None]
    if missing:
        raise MissingPasses(f"Missing passes: {', '.join(missing)}. Turn them on in View Layer properties "
                        "(the Enable Passes button does it)")
    # Cryptomatte's first rank: each pixel's main object, as a hashed ID, and the share of the pixel it covers.
    crypto = get('CryptoObject00', 'RG')
    if crypto is None and need_ids:
        raise MissingPasses("Missing the Cryptomatte Object pass")
    light = None
    for name in ('Diffuse Direct', 'Diffuse Indirect'):
        p = get(name, 'RGB')
        if p is not None:
            light = p if light is None else light + p
    if display is None:
        combined = get('Combined', 'RGB')
        display = to_display(combined) if combined is not None else None
    return Frame(depth=depth[..., 0], normal=normal, light=None if light is None else luminance(light),
                 display=display, span=span, ortho=ortho, far=far,
                 ids=None if crypto is None else crypto[..., 0], id_coverage=None if crypto is None else crypto[..., 1])


def camera_info(scene, width, height):
    """Frame keywords from the scene camera: the size of one pixel at depth 1 (perspective) or anywhere
    (orthographic), and the clip end, where the depth pass puts the background."""
    cam = scene.camera.data if scene.camera and scene.camera.type == 'CAMERA' else None
    if cam is None:
        return {'span': 2 * math.tan(math.radians(20)) / height}
    fit = cam.sensor_fit
    across = width if fit == 'HORIZONTAL' or (fit == 'AUTO' and width >= height) else height
    if cam.type == 'ORTHO':
        return {'span': cam.ortho_scale / across, 'ortho': True, 'far': cam.clip_end}
    return {'span': 2 * math.tan(cam.angle / 2) / across, 'ortho': False, 'far': cam.clip_end}


def save_render_result(scene, image):
    """Writes the render result twice, as multilayer EXR with every pass and as a PNG through the scene's
    view transform. Returns the two paths."""
    ims = scene.render.image_settings
    saved = {k: getattr(ims, k) for k in ('media_type', 'file_format', 'color_mode', 'color_depth', 'exr_codec')}
    folder = tempfile.mkdtemp(prefix='crosshatch-')
    exr, png = os.path.join(folder, 'passes.exr'), os.path.join(folder, 'display.png')
    try:
        ims.media_type = 'MULTI_LAYER_IMAGE'
        ims.color_depth = '32'
        ims.exr_codec = 'ZIP'
        image.save_render(exr, scene=scene)
        ims.media_type = 'IMAGE'
        ims.file_format = 'PNG'
        ims.color_mode = 'RGB'
        ims.color_depth = '8'
        image.save_render(png, scene=scene)
    finally:
        for key, value in saved.items():
            try:
                setattr(ims, key, value)
            except (TypeError, ValueError):
                pass  # not valid for the restored format, so Blender keeps its own value
    return exr, png


def write_png(path, rgb):
    """Writes (H, W, 3) display values, top row first."""
    h, w = rgb.shape[:2]
    out = oiio.ImageOutput.create(path)
    if not out:
        raise PassError(f"Cannot write {path}: {oiio.geterror()}")
    try:
        out.open(path, oiio.ImageSpec(w, h, 3, oiio.UINT8))
        out.write_image(np.ascontiguousarray(np.round(rgb * 255).astype(np.uint8)))
    finally:
        out.close()
