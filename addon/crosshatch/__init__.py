"""Crosshatch: engraving-style hatching, stipples and outlines drawn from a render's passes."""

import contextlib
import json
import os
import time

import bpy
import bpy.utils.previews
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty, CollectionProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import hatch, passes

IMAGE_NAME = "Crosshatch"
GRID_KEYS = ('grid_a', 'grid_b', 'grid_c')
GRID_NAMES = ('Grid A', 'Grid B', 'Grid C')

# The last render's passes, kept so slider changes redraw without reading the files again. renderer holds
# them on the GPU; prep holds the CPU renderer's inputs when there is no GPU.
_cache = {'frame': None, 'scene': None, 'renderer': None, 'prep': None}
_batch = [False]  # set while an operator changes many settings, so they redraw once
_rendered = {'scene': None}  # the scene the Render Result belongs to; Blender shares one among all scenes
PASS_KEYS = ('use_pass_z', 'use_pass_normal', 'use_pass_diffuse_direct', 'use_pass_diffuse_indirect',
             'use_pass_cryptomatte_object')


# ---- Settings ----

def _changed(self, context):
    if not _batch[0]:
        live_update(context.scene)


def live_update(scene):
    """Redraws the hatching with the scene's current settings, when Live Update is on and the GPU can draw."""
    if not (scene.crosshatch.live and _cache['frame'] is not None and _cache['scene'] == scene.name):
        return
    # The CPU fallback takes seconds, too slow to run on every step of a slider drag.
    if _cache['renderer'] is None:
        _cache['renderer'] = _gpu_renderer(_cache['frame'], quiet=True)
        if _cache['renderer'] is None:
            return
    try:
        show(draw(scene))
    except Exception as e:
        print(f"Crosshatch: {e}")


@contextlib.contextmanager
def batch(scene):
    _batch[0] = True
    try:
        yield
    finally:
        _batch[0] = False
    live_update(scene)


def _grid_class(index, d):
    return type(f"CROSSHATCH_PG_grid_{'abc'[index]}", (PropertyGroup,), {'__annotations__': {
        'on': BoolProperty(name="On", default=d.on, update=_changed),
        'direction': FloatProperty(name="Direction", description="Degrees; the lines run across this direction",
                                   default=d.direction, min=0, max=360, step=100, precision=0, update=_changed),
        'density': FloatProperty(name="Density", description="Lines per unit, in the web page's units",
                                 default=d.density, min=1, soft_max=100, max=400, step=50, precision=1, update=_changed),
        'fade': FloatProperty(name="Taper Out Below", description="Lines thinner than this many pixels vanish, "
                              "and reach full width at twice this. 0 turns tapering off",
                              default=d.fade, min=0, max=5, step=5, precision=2, update=_changed),
    }})


GRID_CLASSES = [_grid_class(i, g) for i, g in enumerate(hatch.default_grids())]
D = hatch.Settings()


def _px(name, default, lo, hi, desc):
    return FloatProperty(name=name, description=desc + " (pixels in a 1080-pixel-tall image)", default=default,
                         min=0, soft_min=lo, soft_max=hi, step=10, precision=1, update=_changed)


def _factor(name, default, desc, lo=0.0, hi=1.0):
    return FloatProperty(name=name, description=desc, default=default, min=lo, max=hi, subtype='FACTOR',
                         update=_changed)


class CROSSHATCH_PG_settings(PropertyGroup):
    __annotations__ = {
        **{key: PointerProperty(type=cls) for key, cls in zip(GRID_KEYS, GRID_CLASSES)},
        'line_width': _px("Line Width", D.line_width, 0.5, 24, "Line width in the darkest areas"),
        'width_by_light': BoolProperty(name="Width Follows Light", description="Darker areas get thicker lines",
                                       default=D.width_by_light, update=_changed),
        'color_code': BoolProperty(name="Color-Code Grids", description="Draw each grid's lines in its own colour",
                                   default=D.color_code, update=_changed),
        'black': _factor("Threshold to Black", D.black, "Share of the darkest tone above which the surface fills "
                         "solid black; 1 turns it off", 0.05),
        'feather': _factor("Stipple Feather", D.feather, "How far into the lighter tones the halo of stipples "
                           "around black areas reaches"),
        'dot': _px("Stipple Size", D.dot, 0.5, 8, "Stipple diameter"),
        'noise': _factor("Noise", D.noise, "Hand-drawn irregularity; also breaks tapering lines into dashes and dots"),
        'outer': _px("Outer Outline", D.outer, 0, 32, "Outline where the scene meets the background"),
        'inner': _px("Inner Lines (Near)", D.inner, 0, 20, "Lines at creases and depth jumps, nearest the camera"),
        'inner_far': _px("Inner Lines (Far)", D.inner_far, 0, 20, "Lines at creases and depth jumps, farthest away"),
        'tone_source': EnumProperty(name="Tone From", default=D.tone_source, update=_changed, items=[
            ('LIGHT', "Lighting", "Diffuse light passes: shading and shadows, ignoring surface colours"),
            ('IMAGE', "Image", "Brightness of the rendered image, including colours and textures"),
        ]),
        'exposure': FloatProperty(name="Exposure", description="Stops of brightness added to the light passes",
                                  default=D.exposure, soft_min=-4, soft_max=4, step=10, update=_changed),
        'smooth': _px("Smoothing", D.smooth, 0, 8, "Blur on the tone, which hides render noise"),
        'fill': _factor("Fill Light", D.fill, "Tone even the darkest areas keep, so they are not solid black", 0, 0.9),
        'underlay': _factor("Render Underneath", D.underlay, "How much of the rendered image shows under the ink"),
        'scale': FloatProperty(name="Scale", description="Multiplies every size: line spacing, widths, stipples",
                               default=D.scale, min=0.1, soft_max=4, step=5, update=_changed),
        'live': BoolProperty(name="Live Update", description="Redraw the hatching as settings change. Needs "
                             "a GPU", default=True, update=_changed),
        'auto_frames': BoolProperty(name="Hatch Animation Frames", description="As each frame is saved, write a "
                                    "hatched PNG beside it. Needs the output format set to OpenEXR MultiLayer",
                                    default=False),
    }


def grids_of(s):
    return [getattr(s, key) for key in GRID_KEYS]


def to_settings(s):
    out = hatch.Settings(grids=[hatch.Grid(g.on, g.direction, g.density, g.fade) for g in grids_of(s)])
    for key in hatch.Settings.__dataclass_fields__:
        if key != 'grids':
            setattr(out, key, getattr(s, key))
    return out


# Names the web pages use in their Copy as JSON output. The web pages ignore the ones they lack.
WEB_KEYS = {'lineWidth': 'line_width', 'widthByLight': 'width_by_light', 'colorCode': 'color_code',
            'black': 'black', 'feather': 'feather', 'dot': 'dot', 'noise': 'noise', 'outer': 'outer',
            'inner': 'inner', 'innerFar': 'inner_far', 'fill': 'fill', 'toneSource': 'tone_source',
            'exposure': 'exposure', 'smooth': 'smooth', 'underlay': 'underlay', 'scale': 'scale'}
SWITCH_KEYS = {'liveUpdate': 'live', 'hatchFrames': 'auto_frames'}


def settings_dict(s, switches=False):
    data = {'grids': [{'on': g.on, 'direction': round(g.direction, 2), 'density': round(g.density, 2),
                       'fade': round(g.fade, 3)} for g in grids_of(s)]}
    for web, key in {**WEB_KEYS, **(SWITCH_KEYS if switches else {})}.items():
        v = getattr(s, key)
        data[web] = round(v, 3) if isinstance(v, float) else v
    return data


def load_dict(s, data, switches=False):
    """Copies settings from a settings_dict or a web page's JSON. Returns the keys it could not use."""
    for g, d in zip(grids_of(s), data.get('grids', [])):
        for key in ('on', 'direction', 'density', 'fade'):
            if key in d:
                setattr(g, key, d[key])
    skipped = []
    for web, key in {**WEB_KEYS, **(SWITCH_KEYS if switches else {})}.items():
        if web in data:
            try:
                setattr(s, key, data[web])
            except (TypeError, ValueError):
                skipped.append(web)
    return skipped


def settings_path():
    """The saved defaults, in the extension's own folder of the Blender user configuration."""
    try:
        folder = bpy.utils.extension_path_user(__package__, create=True)
    except ValueError:  # loaded as a plain add-on, not an installed extension
        folder = bpy.utils.user_resource('CONFIG', path="crosshatch", create=True)
    return os.path.join(folder, "settings.json")


def apply_settings(s, src):
    """Copies a hatch.Settings into the scene's settings."""
    for g, d in zip(grids_of(s), src.grids):
        g.on, g.direction, g.density, g.fade = d.on, d.direction, d.density, d.fade
    for key in WEB_KEYS.values():
        setattr(s, key, getattr(src, key))


# ---- Running the hatching ----

def draw(scene):
    """Hatches the cached render: on the GPU when there is one, else with numpy. Returns (H, W, 4) floats,
    bottom row first, as Blender stores pixels."""
    settings = to_settings(scene.crosshatch)
    renderer = _cache['renderer']
    if renderer is None and not bpy.app.background:
        # The GPU can be briefly unavailable, for instance straight after a render, so try again each time.
        renderer = _cache['renderer'] = _gpu_renderer(_cache['frame'], quiet=True)
    if renderer is not None:
        try:
            return renderer.render(settings)
        except Exception as e:
            print(f"Crosshatch: GPU drawing failed, using the CPU: {e}")
            _cache['renderer'] = None
    frame, prep = _cache['frame'], _cache['prep']
    if prep is None or prep.key != hatch.prepare_key(settings):
        prep = _cache['prep'] = hatch.prepare(frame, settings)
    rgb = hatch.hatch(frame, settings, prep)
    rgba = np.ones(rgb.shape[:2] + (4,), np.float32)
    rgba[..., :3] = rgb[::-1]
    return rgba


def _gpu_renderer(frame, quiet=False):
    if bpy.app.background:
        return None
    try:
        from . import gpu_hatch
        return gpu_hatch.Renderer(frame)
    except Exception as e:
        if not quiet:
            print(f"Crosshatch: GPU drawing unavailable, using the CPU: {e}")
        return None


def _image_editors():
    return [a.spaces.active for win in bpy.context.window_manager.windows for a in win.screen.areas
            if a.type == 'IMAGE_EDITOR']


def show(rgba, focus=False):
    """Puts the hatched pixels (bottom row first) into the Crosshatch image and shows it in an Image Editor.
    With focus, switches an editor to it even when another already shows it, opening the render view if no
    Image Editor is open."""
    h, w = rgba.shape[:2]
    editors = _image_editors()
    if focus and not editors and not bpy.app.background:
        try:
            bpy.ops.render.view_show('INVOKE_DEFAULT')
        except RuntimeError as e:
            print(f"Crosshatch: could not open the render view: {e}")
        editors = _image_editors()
    img = bpy.data.images.get(IMAGE_NAME)
    showing = [e for e in editors if img is not None and e.image == img]
    # Start afresh rather than resize: once saved, an image is tied to its file, and resizing reloads it
    # from disk, which fails when the file has moved or never held this size.
    if img is None or img.is_float or img.source != 'GENERATED' or tuple(img.size) != (w, h):
        if img:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(IMAGE_NAME, w, h, alpha=False)
        for e in showing:
            e.image = img
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    if editors and (focus or not any(e.image == img for e in editors)):
        area = bpy.context.area
        here = area.spaces.active if area and area.type == 'IMAGE_EDITOR' else None
        target = here or next((e for e in editors if e.image and e.image.type == 'RENDER_RESULT'), editors[0])
        target.image = img
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type == 'IMAGE_EDITOR':
                a.tag_redraw()
    return img


def ensure_passes(scene):
    """Turns on the passes hatching reads, on every view layer that renders. Returns whether any were off."""
    changed = False
    for vl in scene.view_layers:
        if vl.use:
            for key in PASS_KEYS:
                if not getattr(vl, key):
                    setattr(vl, key, True)
                    changed = True
    return changed


def hatch_render_result(scene):
    result = bpy.data.images.get('Render Result')
    if result is None:
        raise passes.MissingPasses("Nothing rendered yet")
    if _rendered['scene'] not in (None, scene.name):
        raise passes.MissingPasses(f"The last render is of {_rendered['scene']}")
    try:
        exr, png = passes.save_render_result(scene, result)
    except RuntimeError as e:
        raise passes.MissingPasses(f"Could not read the render: {e}") from e
    try:
        layers = passes.read_layers(exr)
        display = passes.read_display(png)
    finally:
        for path in (exr, png):
            if os.path.exists(path):
                os.remove(path)
        os.rmdir(os.path.dirname(exr))
    h, w = display.shape[:2]
    view_layer = getattr(bpy.context, 'view_layer', None)
    frame = passes.frame_from_layers(layers, view_layer=view_layer.name if view_layer else None, display=display,
                                     need_ids=True, **passes.camera_info(scene, w, h))
    _cache.update(frame=frame, scene=scene.name, renderer=_gpu_renderer(frame), prep=None)
    return show(draw(scene), focus=True)


def hatch_file(scene, path, out_path, settings=None):
    """Hatches one multilayer EXR and writes a PNG. Uses no Blender data, so it is safe off the main thread."""
    layers = passes.read_layers(path)
    any_channel = next(iter(layers.values()))
    h, w = any_channel.shape
    frame = passes.frame_from_layers(layers, **passes.camera_info(scene, w, h))
    passes.write_png(out_path, hatch.hatch(frame, settings or to_settings(scene.crosshatch)))


def hatched_path(path):
    return os.path.splitext(path)[0] + "_hatched.png"


_status = {'text': None, 'tick': 0}  # what a running Hatch Render shows in the panel in place of its button


def _redraw_panels():
    for win in bpy.context.window_manager.windows:
        for a in win.screen.areas:
            if a.type in {'IMAGE_EDITOR', 'PROPERTIES'}:
                a.tag_redraw()


class CROSSHATCH_OT_hatch_render(Operator):
    bl_idname = "crosshatch.hatch_render"
    bl_label = "Hatch Render"
    bl_description = "Hatch the last render. Renders first if it lacks the passes hatching needs"

    @classmethod
    def poll(cls, context):
        return _status['text'] is None

    def execute(self, context):
        """From scripts: renders in the foreground if needed, then hatches, all before returning."""
        scene = context.scene
        t = time.monotonic()
        ensure_passes(scene)
        try:
            try:
                hatch_render_result(scene)
            except passes.MissingPasses:
                bpy.ops.render.render(scene=scene.name)
                hatch_render_result(scene)
        except Exception as e:
            return self._failed(e)
        return self._done(t)

    def invoke(self, context, event):
        """From the button: shows progress in the panel and renders in the background when needed, keeping
        Blender responsive."""
        if bpy.app.is_job_running('RENDER'):
            self.report({'WARNING'}, "A render is running; press Hatch Render when it finishes")
            return {'CANCELLED'}
        ensure_passes(context.scene)
        self.scene, self.rendered, self.t = context.scene.name, False, time.monotonic()
        _status.update(text="Hatching", tick=0)
        _redraw_panels()
        wm = context.window_manager
        self.timer = wm.event_timer_add(0.3, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        _status['tick'] += 1
        _redraw_panels()
        if bpy.app.is_job_running('RENDER'):  # Blender's render window shows the render's own progress
            return {'RUNNING_MODAL'}
        scene = bpy.data.scenes.get(self.scene)
        try:
            if scene is None:
                raise passes.MissingPasses("The scene is gone")
            hatch_render_result(scene)
        except passes.MissingPasses as e:
            if self.rendered:
                return self._finish(context, self._failed(f"{e}. Was the render cancelled?"))
            self.rendered = True
            _status['text'] = "Rendering"
            bpy.ops.render.render('INVOKE_DEFAULT', scene=self.scene)
            return {'RUNNING_MODAL'}
        except Exception as e:
            return self._finish(context, self._failed(e))
        return self._finish(context, self._done(self.t))

    def _finish(self, context, result):
        context.window_manager.event_timer_remove(self.timer)
        _status['text'] = None
        _redraw_panels()
        return result

    def _done(self, t):
        self.report({'INFO'}, f"Hatched in {time.monotonic() - t:.1f} s")
        return {'FINISHED'}

    def _failed(self, e):
        if isinstance(e, Exception):
            import traceback
            traceback.print_exception(e)
        self.report({'WARNING'}, f"Could not hatch: {e}")
        return {'CANCELLED'}


class CROSSHATCH_OT_enable_passes(Operator):
    bl_idname = "crosshatch.enable_passes"
    bl_label = "Enable Passes"
    bl_description = "Turn on the Z, Normal, Diffuse Light and Cryptomatte Object passes the hatching reads"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ensure_passes(context.scene)
        self.report({'INFO'}, "Passes on; render again to use them")
        return {'FINISHED'}


class CROSSHATCH_OT_set_exr_output(Operator):
    bl_idname = "crosshatch.set_exr_output"
    bl_label = "Output OpenEXR MultiLayer"
    bl_description = "Save rendered frames as 32-bit OpenEXR MultiLayer, which keeps the passes hatching needs"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ims = context.scene.render.image_settings
        ims.media_type = 'MULTI_LAYER_IMAGE'
        ims.color_depth = '32'
        return {'FINISHED'}


class CROSSHATCH_OT_hatch_files(Operator):
    bl_idname = "crosshatch.hatch_files"
    bl_label = "Hatch EXR Files"
    bl_description = "Hatch rendered OpenEXR MultiLayer files, writing a _hatched.png beside each"

    directory: StringProperty(subtype='DIR_PATH')
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    filter_glob: StringProperty(default="*.exr", options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
        settings = to_settings(context.scene.crosshatch)
        wm = context.window_manager
        wm.progress_begin(0, len(paths))
        done = 0
        try:
            for i, path in enumerate(sorted(paths)):
                try:
                    hatch_file(context.scene, path, hatched_path(path), settings)
                    done += 1
                except (passes.PassError, ValueError) as e:
                    self.report({'WARNING'}, f"{os.path.basename(path)}: {e}")
                wm.progress_update(i + 1)
        finally:
            wm.progress_end()
        self.report({'INFO'}, f"Hatched {done} of {len(paths)} files")
        return {'FINISHED'} if done else {'CANCELLED'}


class CROSSHATCH_OT_spread(Operator):
    bl_idname = "crosshatch.spread"
    bl_label = "Spread Evenly"
    bl_description = "Set the grids 60° apart, keeping Grid A's direction"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        grids = grids_of(context.scene.crosshatch)
        with batch(context.scene):
            for i, g in enumerate(grids):
                g.direction = (grids[0].direction + i * 60) % 360
        return {'FINISHED'}


class CROSSHATCH_OT_minimize_moire(Operator):
    bl_idname = "crosshatch.minimize_moire"
    bl_label = "Minimize Moiré"
    bl_description = "Turn the grids so their lines beat against each other least, keeping Grid A's direction"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        grids = grids_of(context.scene.crosshatch)
        result = hatch.minimize_moire([hatch.Grid(g.on, g.direction, g.density, g.fade) for g in grids])
        if result is None:
            self.report({'WARNING'}, "Needs at least two grids turned on")
            return {'CANCELLED'}
        dirs, before, after = result
        with batch(context.scene):
            for g, d in zip([g for g in grids if g.on], dirs):
                g.direction = d
        self.report({'INFO'}, f"Moiré score {before:.2f} → {after:.2f} (lower is better)")
        return {'FINISHED'}


class CROSSHATCH_OT_reset(Operator):
    bl_idname = "crosshatch.reset"
    bl_label = "Reset"
    bl_description = "Back to the built-in settings, the same as the web page's"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        with batch(context.scene):
            apply_settings(context.scene.crosshatch, hatch.Settings())
        return {'FINISHED'}


class CROSSHATCH_OT_save_default(Operator):
    bl_idname = "crosshatch.save_default"
    bl_label = "Save as Default"
    bl_description = "Save these settings to the extension's user folder, for Load Default in any scene or file"

    def execute(self, context):
        try:
            with open(settings_path(), 'w') as f:
                json.dump(settings_dict(context.scene.crosshatch, switches=True), f, indent=2)
        except OSError as e:
            self.report({'ERROR'}, f"Could not save: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, "Settings saved as default")
        return {'FINISHED'}


class CROSSHATCH_OT_load_default(Operator):
    bl_idname = "crosshatch.load_default"
    bl_label = "Load Default"
    bl_description = "Load the settings saved with Save as Default"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            with open(settings_path()) as f:
                data = json.load(f)
        except FileNotFoundError:
            self.report({'WARNING'}, "No default saved yet")
            return {'CANCELLED'}
        except (OSError, ValueError) as e:
            self.report({'ERROR'}, f"Could not load: {e}")
            return {'CANCELLED'}
        with batch(context.scene):
            load_dict(context.scene.crosshatch, data, switches=True)
        return {'FINISHED'}


class CROSSHATCH_OT_copy_json(Operator):
    bl_idname = "crosshatch.copy_json"
    bl_label = "Copy as JSON"
    bl_description = "Copy the settings in the web pages' format, which their settings panels can paste"

    def execute(self, context):
        context.window_manager.clipboard = json.dumps(settings_dict(context.scene.crosshatch), indent=2)
        self.report({'INFO'}, "Settings copied")
        return {'FINISHED'}


class CROSSHATCH_OT_paste_json(Operator):
    bl_idname = "crosshatch.paste_json"
    bl_label = "Paste JSON"
    bl_description = "Paste settings copied from a web page's settings panel (?admin=true) or Copy as JSON"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        try:
            data = json.loads(context.window_manager.clipboard)
        except ValueError:
            self.report({'ERROR'}, "The clipboard does not hold JSON")
            return {'CANCELLED'}
        if not isinstance(data, dict):
            self.report({'ERROR'}, "The clipboard does not hold settings")
            return {'CANCELLED'}
        with batch(context.scene):
            skipped = load_dict(context.scene.crosshatch, data)
        for web in skipped:
            self.report({'WARNING'}, f"Skipped {web}: {data[web]!r}")
        return {'FINISHED'}


# ---- Interface ----

_swatches = {'previews': None, 'icons': ()}  # each grid's Color-Code colour, as a square icon


def _make_swatches():
    previews = bpy.utils.previews.new()
    icons = []
    size, side = 16, 10
    lo = (size - side) // 2
    for i, color in enumerate(hatch.GRID_COLORS):
        p = previews.new(f"grid_{i}")
        p.icon_size = (size, size)
        # Against the icon's left edge, so the square sits close to the grid's name.
        px = np.zeros((size, size, 4), np.float32)
        px[lo:lo + side, :side] = (*color, 1.0)
        p.icon_pixels_float = px.ravel().tolist()
        icons.append(p.icon_id)
    _swatches.update(previews=previews, icons=tuple(icons))


def draw_settings(layout, context):
    s = context.scene.crosshatch
    col = layout.column()
    if _status['text']:
        box = col.box()
        box.scale_y = 0.9
        dots = "." * (_status['tick'] % 3 + 1)
        box.label(text=f"{_status['text']}{dots:<3}", icon='TIME')
    else:
        col.operator("crosshatch.hatch_render", icon='RENDER_RESULT')
    col.prop(s, "live")

    header, body = layout.panel("crosshatch_grids")
    header.label(text="Grids")
    if body:
        for g, name, swatch in zip(grids_of(s), GRID_NAMES, _swatches['icons']):
            box = body.box()
            row = box.row(align=True)
            row.alignment = 'LEFT'
            row.prop(g, "on", text=name)
            if s.color_code:
                row.label(icon_value=swatch)
            sub = box.column(align=True)
            sub.active = g.on
            sub.prop(g, "direction")
            sub.prop(g, "density")
            sub.prop(g, "fade")
        row = body.row(align=True)
        row.operator("crosshatch.spread")
        row.operator("crosshatch.minimize_moire")

    header, body = layout.panel("crosshatch_lines")
    header.label(text="Lines and Stipples")
    if body:
        c = body.column()
        c.use_property_split = True
        for key in ('line_width', 'width_by_light', 'color_code', 'black', 'feather', 'dot', 'noise', 'scale'):
            c.prop(s, key)

    header, body = layout.panel("crosshatch_tone")
    header.label(text="Tone")
    if body:
        c = body.column()
        c.use_property_split = True
        c.prop(s, "tone_source")
        sub = c.column()
        sub.active = s.tone_source == 'LIGHT'
        sub.prop(s, "exposure")
        for key in ('smooth', 'fill', 'underlay'):
            c.prop(s, key)

    header, body = layout.panel("crosshatch_outlines")
    header.label(text="Outlines")
    if body:
        c = body.column()
        c.use_property_split = True
        for key in ('outer', 'inner', 'inner_far'):
            c.prop(s, key)

    header, body = layout.panel("crosshatch_setup", default_closed=True)
    header.label(text="Passes and Animation")
    if body:
        vl = context.view_layer
        missing = [n for n, k in (("Z", 'use_pass_z'), ("Normal", 'use_pass_normal'),
                                  ("Diffuse Direct", 'use_pass_diffuse_direct'),
                                  ("Cryptomatte Object", 'use_pass_cryptomatte_object')) if not getattr(vl, k)]
        if missing:
            body.label(text="Off: " + ", ".join(missing) + " (Hatch Render turns them on)", icon='INFO')
        body.operator("crosshatch.enable_passes", icon='RENDERLAYERS')
        body.prop(s, "auto_frames")
        if s.auto_frames and context.scene.render.image_settings.file_format != 'OPEN_EXR_MULTILAYER':
            body.label(text="Output is not OpenEXR MultiLayer", icon='ERROR')
        body.operator("crosshatch.set_exr_output", icon='FILE_IMAGE')
        body.operator("crosshatch.hatch_files", icon='FILE_FOLDER')

    header, body = layout.panel("crosshatch_presets", default_closed=True)
    header.label(text="Settings")
    if body:
        row = body.row(align=True)
        row.operator("crosshatch.copy_json", icon='COPYDOWN')
        row.operator("crosshatch.paste_json", icon='PASTEDOWN')
        row = body.row(align=True)
        row.operator("crosshatch.save_default", icon='FILE_TICK')
        row.operator("crosshatch.load_default", icon='IMPORT')
        body.operator("crosshatch.reset", icon='LOOP_BACK')


class CROSSHATCH_PT_image(Panel):
    bl_label = "Crosshatch"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Crosshatch"

    def draw(self, context):
        draw_settings(self.layout, context)


class CROSSHATCH_PT_render(Panel):
    bl_label = "Crosshatch"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'render'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_settings(self.layout, context)


# ---- Render hooks ----

@bpy.app.handlers.persistent
def _on_render_init(scene, *_):
    _rendered['scene'] = scene.name
    # Passes turned on here still reach this render, so frames meant for hatching always have them.
    if scene.crosshatch.auto_frames:
        ensure_passes(scene)


@bpy.app.handlers.persistent
def _on_render_write(scene, *_):
    """Hatches each saved frame. This can run on the render thread, so it reads the file Blender just wrote
    and touches no Blender data beyond reading settings."""
    s = scene.crosshatch
    if not s.auto_frames or scene.render.image_settings.file_format != 'OPEN_EXR_MULTILAYER':
        return
    path = scene.render.frame_path(frame=scene.frame_current)
    try:
        hatch_file(scene, path, hatched_path(path))
    except Exception as e:
        print(f"Crosshatch: frame {scene.frame_current}: {e}")


HANDLERS = ((bpy.app.handlers.render_init, _on_render_init), (bpy.app.handlers.render_write, _on_render_write))
CLASSES = (*GRID_CLASSES, CROSSHATCH_PG_settings, CROSSHATCH_OT_hatch_render, CROSSHATCH_OT_enable_passes,
           CROSSHATCH_OT_set_exr_output, CROSSHATCH_OT_hatch_files, CROSSHATCH_OT_spread,
           CROSSHATCH_OT_minimize_moire, CROSSHATCH_OT_reset, CROSSHATCH_OT_save_default,
           CROSSHATCH_OT_load_default, CROSSHATCH_OT_copy_json, CROSSHATCH_OT_paste_json,
           CROSSHATCH_PT_image, CROSSHATCH_PT_render)


def register():
    _make_swatches()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.crosshatch = PointerProperty(type=CROSSHATCH_PG_settings)
    for handlers, fn in HANDLERS:
        handlers.append(fn)


def unregister():
    for handlers, fn in HANDLERS:
        if fn in handlers:
            handlers.remove(fn)
    del bpy.types.Scene.crosshatch
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _cache.update(frame=None, scene=None, renderer=None, prep=None)
    _status.update(text=None, tick=0)
    if _swatches['previews']:
        bpy.utils.previews.remove(_swatches['previews'])
    _swatches.update(previews=None, icons=())
