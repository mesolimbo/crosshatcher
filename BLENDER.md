# Crosshatch for Blender

Crosshatch turns a Blender render into an engraving: the same projected hatching, stipples and outlines as the web demos, drawn from the render's own passes. Lamps, cast shadows and bounce light set the tone; depth and surface direction place the outlines.

| Render | Hatched |
| --- | --- |
| ![The demo scene rendered in Cycles](docs/img/blender-render.jpg) | ![The same render hatched by Crosshatch](docs/img/blender-hatched.png) |

It needs Blender 5.1 or later and works with Cycles and EEVEE. In Blender's interface it draws on the GPU, so the image updates as you drag a slider. Background renders (`blender -b`) have no GPU access, so there it draws the same image on the CPU.

## Install

In Blender, open Edit > Preferences > Get Extensions, search for Crosshatch and press Install. The add-on's page is [extensions.blender.org/add-ons/crosshatch](https://extensions.blender.org/add-ons/crosshatch/).

To install from this repository instead:

1. Build the package with `make addon`. It writes `dist/crosshatch-0.1.1.zip`. If Blender is not at `/Applications/Blender.app`, add `BLENDER=path/to/blender`.
2. In Get Extensions, open the menu at the top right and choose Install from Disk, then pick the zip. Dragging the zip onto a Blender window also works.

## Hatch a render

![The Crosshatch tab in the Image Editor sidebar](docs/img/blender-panel.png)

1. Open the Crosshatch tab in the Image Editor sidebar (press N if the sidebar is hidden). The same panel is under Render properties.
2. Press Hatch Render. It hatches the last render into an image named Crosshatch, shown in the Image Editor. If the scene has not been rendered yet, or its render lacks the passes hatching reads (Z, Normal, Diffuse Light and Cryptomatte Object), it turns those passes on, renders, then hatches. While it works, the panel shows its progress in place of the button.
3. Adjust the settings. With Live Update on, the image redraws as you change them. Live Update needs a GPU; without one, press Hatch Render again to redraw. After a new render, press Hatch Render to hatch it.
4. Save the result with Image > Save As.

## Settings

- **Grids**: three families of parallel lines. Direction turns a grid, Density sets how close its lines are, and Taper Out Below makes lines in lit areas thin out and break into dashes and dots. Spread Evenly sets the grids 60° apart; Minimize Moiré turns them to avoid visible beat patterns. With Color-Code Grids on, a square after each grid's name shows the colour its lines are drawn in.
- **Lines and Stipples**: Line Width is the width in the darkest areas, and Width Follows Light thins lines as the light rises. Threshold to Black fills the darkest tones solid, Stipple Feather surrounds those areas with dots, and Noise adds hand-drawn irregularity. Scale multiplies every size at once.
- **Tone**: Tone From picks the light passes (shading and shadows, ignoring surface colours) or the rendered image (including colours and textures). Exposure brightens or darkens the light passes, Smoothing hides render noise, Fill Light keeps the darkest areas from going solid, and Render Underneath shows the render beneath the ink.
- **Outlines**: Outer Outline traces each object's silhouette, just outside it, against whatever lies behind: another object, the floor or the background. It tells objects apart with the Cryptomatte Object pass; without that pass it traces only where the scene meets the background. Inner Lines mark creases and depth jumps within an object, with separate widths for its nearest and farthest parts; at a depth jump the line falls on the farther surface. Line widths round to whole pixels, so lines are solid ink, grey only where anti-aliasing smooths an edge.

Render Underneath at 75% lets the scene's colours show through the ink:

![The demo hatched with the coloured render underneath](docs/img/blender-color.png)

Sizes are in pixels for a render 1080 pixels tall and scale with the resolution, so a 50% preview render looks like the final one, smaller.

Settings belong to the scene and are saved with the .blend file. Save as Default stores them in the extension's user folder, and Load Default brings them into any scene or file. Reset returns to the built-in settings. Copy as JSON and Paste JSON move settings between Blender and the web demos' settings panels (open a demo with `?admin=true` to show its panel).

## Animations

1. Under Passes and Animation, press Output OpenEXR MultiLayer, so each frame is saved with its passes.
2. Turn on Hatch Animation Frames and render the animation. Each saved frame gets a hatched PNG beside it, named like `0001_hatched.png`. This also works for background renders.

For frames rendered earlier as OpenEXR MultiLayer, press Hatch EXR Files and select them.

## Tips

- **Speckled tone in Cycles**: Cycles denoises only the final image, not the light passes. Raise Smoothing or the sample count.
- **Black shadows in EEVEE**: EEVEE has no Diffuse Indirect pass, so shadowed areas get no bounce light. Raise Fill Light.
