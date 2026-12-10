# Crosshatcher

A real-time WebGL shader that renders 3D models as pen-and-ink engravings: crosshatched shading, stippled transitions, and hand-drawn outlines. Each page is a single self-contained HTML file built with [three.js](https://threejs.org).

![Claude avatar rendered with crosshatching](docs/img/hatching-default.png)

## How it works

- **Projected hatching.** Three families of parallel lines are projected from the viewer onto the surface, so the hatching stays fixed on screen as the model rotates and scales with zoom, like a drawing made from one viewpoint.
- **Tone from line width.** Lines are thick in shadow and taper toward the light. Thin lines break into dashes, then dots, before they vanish.
- **Moiré control.** Line coverage blends to its average as spacing nears one pixel. "Spread directions evenly" and "Minimize moiré" pick angles that avoid beat patterns.
- **Stippling.** Dots on a jittered grid feather the edge of solid black areas into the hatched tones.
- **Hand-drawn noise.** Lines wobble and vary in weight, using noise that depends only on position along the line.
- **Outlines.** A second pass scans surface direction and depth around each pixel. It draws a thick line at the silhouette and thinner lines at creases and depth jumps. The "Smooth outline edges" option (on by default) computes them at twice the screen resolution to soften stair-steps.
- **SVG export.** "Save SVG" traces the ink (hatching, stipples, outlines) into vector paths with marching squares and places the shaded color underneath as an embedded image. The paths scale to any size, and the color layer is omitted when shading is off.
- **Boolean shapes.** Cube and sphere unions, intersections and differences are resolved per fragment, with no mesh operations.

## Demos

Live on GitHub Pages, or open the pages in `docs/` locally. On `index.html` and `photo.html`, add `?admin=true` to the address to show the settings panel.

| Page | Shows |
| --- | --- |
| [index.html](https://mesolimbo.github.io/crosshatcher/) | Robot factory scene (default page) |
| [index2.html](https://mesolimbo.github.io/crosshatcher/index2.html) | Projected hatching on a cube, sphere, boolean combinations, the Stanford bunny and an animated Claude avatar |
| [index3.html](https://mesolimbo.github.io/crosshatcher/index3.html) | Sliced cube |
| [photo.html](https://mesolimbo.github.io/crosshatcher/photo.html) | The same hatching on a photo you upload or drop on the page: tone from its brightness, lines from its edges |

Every control (direction, density, taper, line width, black threshold, stipple feather and size, noise, outline weights) updates live.

| Stanford bunny | Cube ∪ sphere | Cube − sphere, color-coded |
| --- | --- | --- |
| ![Bunny](docs/img/bunny.png) | ![Union](docs/img/union.png) | ![Cube minus sphere with color-coded grids](docs/img/color-coded.png) |

Color-coding shows which of the three line families draws each part of the image.

## Run it

Requires Python 3 and a browser with WebGL. three.js loads from a CDN, so you need a network connection.

```sh
make serve    # http://localhost:8765, override with PORT=9000
make status
make stop
```

Then open `http://localhost:8765/docs/` pages, for example `http://localhost:8765/docs/index2.html`.

## Blender add-on

`addon/crosshatch` applies the same hatching, stipples and outlines to Blender renders, using the render's light, depth and normal passes. It works with Cycles and EEVEE in Blender 5.1 or later, updates live as you change settings, and can hatch animations. Get it from [Blender Extensions](https://extensions.blender.org/add-ons/crosshatch/), or search for Crosshatch under Edit > Preferences > Get Extensions in Blender. See [BLENDER.md](BLENDER.md) to use it.

![A Blender render hatched by the add-on](docs/img/blender-hatched.png)

## Repository

- `docs/`: the demo pages, with models embedded as gzipped base64.
- `addon/crosshatch`: the Blender add-on.
- `Makefile`: local server and add-on build helpers.

## License

The web demos are under the Apache License 2.0. See [LICENSE](LICENSE). The Blender add-on in `addon/crosshatch` is under the GNU General Public License v3.0 or later, which the Blender Extensions platform requires. See [addon/crosshatch/LICENSE](addon/crosshatch/LICENSE). The embedded models keep their own terms (see Credits).

## Credits

Stanford bunny from the Stanford 3D Scanning Repository. The Claude avatar mesh was generated with Tripo, then rigged and animated in Blender.
