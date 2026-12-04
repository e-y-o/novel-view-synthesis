# Novel View Synthesis

Fast single-image novel view synthesis with a local web app and a command line tool.

Pipeline: depth estimation (EXIF-aware) → analytic reprojection → depth-weighted splatting → hole
classification. Later milestones add a classical background fill (interactive preview) and generative infill.

**Status: milestone 2 (local web app).** Drop a photo in the browser, wait a few seconds for depth, then drag to
orbit a live 3D preview; a coverage meter shows how much of the new view will be invented, and "Render full
resolution" produces the authoritative result (the same as `nvs render`) as a PNG that keeps the photo's EXIF. Holes
are **marked, not filled**: the background layer and generative infill come in later milestones.

## Requirements

- Windows or Linux, an NVIDIA GPU with 16 GB of VRAM (developed on an RTX 5070 Ti, Blackwell `sm_120`) and a
  recent driver (`nvidia-smi` works). The depth model needs about 10.5 GiB at 4 MP.
- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and every dependency).

## Setup

```powershell
winget install --id astral-sh.uv   # if uv is missing
uv sync                            # creates .venv with PyTorch cu130, Depth Pro 2, Pillow, ...
```

PyTorch comes from the CUDA 13.0 wheel index (configured in `pyproject.toml`); the stable cu130 build includes
Blackwell kernels.

### Model weights and licence

Depth Pro 2 weights are **not** part of this repository. They are downloaded to your machine the first time the
depth model runs. Apple releases them under a **research-only licence** (`LICENSE_MODEL` in
<https://github.com/apple-aiml-research/ml-depth-pro-2>); by using them you agree to that licence. `nvs render`
shows this notice and asks you to accept it once (`--accept-license`, or `NVS_ACCEPT_DEPTHPRO2_LICENSE=1` for
scripts). The choice is remembered in `data/` (not tracked). This project is not endorsed by Apple.

**Infill model (optional, for the Generate feature).** `uv sync --group infill` installs the packages,
`uv run nvs fetch-model infill` downloads the fp16 SDXL inpainting files (about 6.5 GB, pinned revision `115134f`)
into the Hugging Face cache (or `NVS_MODEL_DIR`), and `uv run nvs infill-status` shows whether everything is ready.
The model is released under the CreativeML Open RAIL++-M licence with use restrictions; a notice is shown once
(`--accept-license` or `NVS_ACCEPT_INFILL_LICENSE=1`). `nvs serve --infill-model <id-or-folder>` (or
`NVS_INFILL_MODEL`) selects another copy. Without the group, `nvs serve` and everything else still work.

## Usage

```powershell
uv run nvs render photo.jpg --yaw 5 --out out.png
uv run nvs render photo.heic --yaw -8 --pitch 3 --dolly 0.3 --hole magenta --out out.png
uv run nvs render photo.jpg --yaw 5 --out out.png --save-mask mask.png --save-depth-vis depth.png --timings
```

- `--yaw` / `--pitch` (degrees) orbit the camera around a pivot at the nearest part of the scene: positive yaw
  moves the camera to the right (the scene appears to shift left), positive pitch moves it up. `--dolly` moves
  toward the pivot (metres), `--pan-x` / `--pan-y` shift sideways, `--pivot` sets the pivot depth.
- Holes are written as transparent pixels in a PNG (`--hole alpha`, the default), or painted `black` /
  `magenta`. JPEG output cannot be transparent, so it falls back to magenta with a warning.
- `--clamp` shrinks the move so that at most `--max-hole-fraction` (default 12 %) of the view is holes.
  Without it a warning appears when more than 25 % is expected.
- `--f-px` / `--focal-35mm` override the focal length. By default it comes from EXIF (35 mm-equivalent, then the
  focal-plane tags), then from the depth model's estimate, then a 26 mm default; the summary says which one was
  used.
- `--save-mask`, `--save-classes`, `--save-depth-vis` write the feathered hole mask, a colour-coded hole class map
  (red disocclusion, green stretch, blue out of frame) and a depth visualisation. `--timings` prints a per-stage
  table. `uv run nvs render --help` lists everything.

Depth is cached in `data/cache` (up to 5 GiB, `NVS_CACHE_DIR` moves it, `--no-cache` skips it), so changing only
the view is fast: about 1 s for a 12 MP photo, against about 7 s the first time (model load + inference).

Supported inputs: JPEG, PNG, HEIC/HEIF, WebP (EXIF orientation and embedded colour profiles such as Display P3
are handled; output is sRGB, keeps the source EXIF without GPS). Outputs: PNG or JPEG.

### Command line: fill the holes (`nvs generate`)

```powershell
uv run nvs generate photo.jpg --yaw 6 --out out.png
uv run nvs generate photo.jpg --yaw 6 --dry-run            # plan and time estimate only
uv run nvs render photo.jpg --yaw 6 --hole background      # the soft stand-in only, no model
```

Needs `uv sync --group infill` and `uv run nvs fetch-model infill` (see "Model weights and licence"); `--stub`
runs the whole flow without GPU or weights. It runs in one process and frees the depth model before the infill model
loads. The result keeps the source resolution; pixels outside the filled area are the stand-in's, unchanged.

| Flag | Meaning |
|---|---|
| `--yaw --pitch --dolly --pan-x --pan-y --pivot` | pose, as for `nvs render` |
| `--f-px --focal-35mm --depth-model --depth-file --no-cache` | intrinsics and depth, as for `nvs render` |
| `--zoom` (0.5 to 2), `--relief` (0.25 to 2) | virtual zoom and depth strength |
| `--prompt` (at most 200 characters), `--seed`, `--steps` (10 to 50), `--strength` (0.5 to 1), `--guidance` (1 to 12), `--crop-max` (1024, 1280, 1536) | generation settings; the seed is printed |
| `--no-infill`, `--dry-run` | stand-in only; print the plan and estimate |
| `--save-fill`, `--save-mask`, `--save-plan` | the stand-in, the blend mask, the crop plan (JSON) |
| `--quality`, `--strip-location`, `--no-xmp` | JPEG quality; drop GPS from the EXIF (kept by default, as in the source); omit the XMP record |
| `--timings`, `--stub`, `--device` | stage table; fake depth and infill; device |

The output carries the source EXIF (orientation 1, new pixel size, no thumbnail, focal length divided by `--zoom`)
and an XMP record in the `nvs:` namespace with the model, revision, seed, steps, strength, guidance, prompt, pose,
crop plan and layer version. No local paths are written.

### Generation limits

Measured on an RTX 5070 Ti (16 GiB), SDXL inpaint fp16 with CPU offload and VAE tiling, with the depth model
resident (`scripts/bench_infill_memory.py`); 20 steps:

| Crop | Time | Device memory peak | Headroom to 15.25 GiB |
|---|---|---|---|
| 1024 | 7.2 s | 11.1 GiB | 4.1 GiB |
| 1280 | 10.4 s | 11.5 GiB | 3.8 GiB |
| 1536 | 14.4 s | 11.8 GiB | 3.4 GiB |

The missing areas are covered by up to six square tiles, at the photo's full resolution when six are enough and
downscaled otherwise (about 7 s per tile at 1024, so up to about 45 s; the estimate shows it before you start).
Without VAE tiling 1536 reaches 15.0 GiB, so tiling is always on. When the GPU runs out of memory (other programs use
it too), each crop walks a ladder: clean up and retry, switch to attention slicing, run a smaller crop size, then the
server unloads the depth model and tries the job once more, and only then reports `gpu_oom`. Before starting, the free
device memory is checked.

**When to expect bad results** (from the evaluation on real photos, `scripts/infill_eval.py`): thin areas hidden
behind objects are usually filled convincingly. Large areas outside the photo, such as plain sky after a wide move,
often get objects that were never there (poles, plants), and it depends on the seed: try again or move less. Chain-link
fences and other fine repeated structures come out smeared. The 92 % cap is never raised; workers set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Web app

```powershell
uv run nvs serve            # http://127.0.0.1:8765, the real depth model
uv run nvs serve --open     # also opens your browser
uv run nvs serve --stub     # no GPU, fake depth: for trying the UI and for tests
```

The server listens on loopback only and rejects requests that do not come from its own page, so no firewall prompt
appears and other websites cannot drive it. On the first start with the real model the weights are downloaded
(about 3.6 GB) and the Depth Pro 2 research-only licence notice appears (accept it once with `--accept-license`,
as for `nvs render`). The model then loads in the background (about 7 s): the page says "Loading the depth model"
and you can already add a photo.

**Using it.** Drop or choose a photo (JPEG, PNG, WebP, HEIC) or paste one. Progress shows the phases; the 3D preview
opens when depth is ready (about 2.5 s for a 12 MP photo, under 1 s if it was analysed before). Your photo never
leaves the computer. The address (`#/s/...`) identifies the photo, so a reload keeps it; "Recent" reopens or deletes
past photos.

| Action | Mouse / touch | Keyboard (preview focused) |
|---|---|---|
| Orbit | drag | arrow keys (shift: 5 degrees) |
| Pan | right-drag, middle-drag or shift-drag; two fingers | |
| Dolly | wheel; pinch | `+` / `-` |
| Reset view | double-click, "Reset view" | `0` or Home |
| Pick the orbit pivot | alt + double-click, "Pick pivot" | `p`, then click |
| Render full resolution | "Render full resolution" | Enter |
| Generate (fill the missing areas) | "Generate" | `G` |
| Cancel a running generation | "Cancel" | Esc |
| Compare with the result | Preview / Result buttons | hold Space |
| Show the holes overlay | "Show holes" | `H` |
| Zoom (field of view) and depth strength | sliders; double-click resets | Home resets the focused slider |
| List of controls | | `?` |

The coverage meter shows how much of the view is hidden behind objects, stretched, or outside the photo. Above 12 %
the quality may drop; above 25 % large areas would be invented. "Limit moves" makes the view resist moves that would
leave more than the chosen share of holes and ease back when you let go (the area outside the photo is not counted
unless you ask).

**Background layer and holes.** Behind every depth edge the app builds a soft, blurred "stand-in" for what lies
behind (a classical layer, no generative model): the preview shows it instead of an empty backdrop when you orbit, and
the full-resolution render fills holes with it by default ("Background (classical fill)"; "Transparent", "Magenta"
and "Black" still mark them). "Show holes" (`H`) hatches what a generator would have to invent (red) and what lies
outside the photo (blue); the border around the photo (15 to 35 %, from the focal length) is filled with a soft continuation. Photos analysed by
an older version build the layer on first open. The fill is smooth by design: fences, foliage and reflections look
blurry behind the move, not sharp.

**View sliders.** "Zoom" (0.5x to 2x, a virtual field of view; below 1 shows area outside the photo, above 1 loses
resolution) and "Depth strength" (0 flat, 1 as measured, 2 exaggerated). Both are part of the preview, the coverage
meter, the limit and the render, and are added to the download name (`-z1.25`, `-d0.5`) when not at their defaults.

**Focal length.** The chip in the top bar ("Focal length") lets you set the 35 mm equivalent when the photo has none
or it is wrong; the photo is analysed again (about 2 s, instant if that value was used before) and the view restarts.

**Storage.** Depth is cached on disk. `uv run nvs serve --cache-max-gb 2` caps the cache (default 5 GB; oldest
entries go first, and a photo whose depth was evicted recomputes it from its original automatically). The panel's
"Storage" section shows the size and has "Clear cache"; `GET /api/status` reports `cache: {bytes, entries,
max_bytes}`. `uv run nvs gc --older-than 30d` lists sessions not used for 30 days (add `--yes` to delete them);
`uv run nvs backfill-background --all` builds the layer for old sessions in one go.

**For contributors.** Node 20+ is needed to build the browser app in `web/` (TypeScript, Vite, Preact, raw WebGL2):

```powershell
cd web
npm ci
npm run build                 # writes web/dist, which `nvs serve` hosts at /
```

Frontend development (hot reload, `/api` proxied to the Python server):

```powershell
uv run nvs serve --stub --dev          # terminal 1: --dev also accepts the Vite page's origin
cd web; npm run dev                    # terminal 2: http://localhost:5173
npm run fixtures                       # synthetic preview assets in web/fixtures/ (no server or model needed)
                                       # renderer dev page: http://localhost:5173/dev/renderer.html?scene=two_layers
npm run typecheck; npm test; npm run lint; npm run format
```

Browser tests (Playwright, in `web/e2e/`) run the built app against `nvs serve --stub --dev` on port 8799 with a
fresh data directory, using generated images only:

```powershell
cd web
npm run e2e:chromium          # builds, then runs the Chromium suite (about 30 s); uses the installed Google Chrome
npm run e2e                   # all browsers; Firefox and WebKit first need: npx playwright install firefox webkit
$env:PLAYWRIGHT_REAL = "1"; npm run e2e:chromium -- real   # opt-in: real depth model, 12 MP upload timing
```

`npx playwright install` downloads the browsers (a few hundred MB, stored outside the repo); Chromium does not need it
because the config uses the installed Chrome (`PW_CHANNEL=` empty switches to Playwright's own Chromium). Reports and
artefacts go to `web/e2e-results/` (not tracked). `uv run nvs export-preview photo.jpg out_dir/` writes the browser
preview assets for a real photo; `uv run python scripts/bench_server.py` benchmarks the whole server with the real
model. `dist`, `fixtures`, `e2e-results` and `node_modules` are not tracked.

## Known limits

- Holes are filled with a classical soft stand-in (web app) or only marked (CLI); generative infill is planned.
  Beyond that border the preview shows the plain backdrop.
- The browser preview is a depth mesh: thin structures (wires, fences) and depth edges can tear or smear a little
  more than in the full-resolution render. Only Chromium has been tested; Firefox and Safari are untested.
- Large moves create large holes; the quality of anything painted into them degrades quickly above ~25 % of
  the view. Telephoto photos have a very narrow field of view, so even a few degrees leave a wide
  out-of-frame strip.
- Depth comes from a single image: thin structures, reflections and the area right at depth edges can show
  halos or small unfilled specks.
- Depth Pro 2 H+ works at up to 4 MP (larger photos are downscaled for depth and the depth is guided-upsampled
  to full resolution); 24 MP photos render in about 9 s the first time.

## Troubleshooting

- *Port already in use*: `uv run nvs serve --port 8766` (or set `NVS_PORT`).
- *The page says "Loading the depth model" for a while*: the worker starts in the background (about 7 s, longer on the
  very first run while the weights download). You can add a photo meanwhile; it waits for the model.
- *"3D preview not available"* or a slow, jerky preview: the browser has WebGL 2 turned off or uses software
  rendering. Enable hardware acceleration in the browser settings and update the graphics driver; try Chrome or Edge.
- *"Your browser is rendering with the CPU"* banner: hardware acceleration is off; enable it in the browser settings.
  "Display was reset" means the graphics driver reset the page; the view comes back by itself.
- *"Background not ready"* when rendering: the soft background of an older photo is still being built; retry in a
  few seconds (or `nvs backfill-background --all`).
- *"Recomputing depth…"*: the cached depth of that photo was evicted; it is recomputed from the original.
- *"Not enough GPU memory"* in the page: close other GPU applications and retry (the model needs about 10.5 GiB at
  its peak).
- *A firewall prompt*: none should appear; the server only listens on 127.0.0.1. Do not expose it (`--host` with a
  non-loopback address needs `--i-know-this-is-unsafe` and gives anyone on the network control of your GPU and disk).

- *no CUDA GPU available*: install a current NVIDIA driver and check `nvidia-smi`. Without a GPU only
  `--device cpu --depth-file depth.npy` works (depth in metres at the image size).
- *GPU out of memory*: close other GPU applications (browsers and games use VRAM), or use `--depth-model s`
  (smaller, faster, lower quality). The process caps itself at 92 % of VRAM to keep the system responsive.
- *First run is slow*: the weights (about 3.6 GB) are downloaded once, and the first depth inference loads the
  model (about 5 s).
- *Wrong or missing focal length*: look at the `focal length:` line of the summary; pass `--focal-35mm` or
  `--f-px` if it says `default` or `estimator`.

## Development

```powershell
uv run ruff check           # lint
uv run ruff format --check  # formatting
uv run pytest -m "not slow" # fast tests (about 15 s; GPU tests skip without CUDA)
uv run pytest               # everything, including the depth model and the sample photos in data/samples
uv run python scripts/bench_render.py --with-depth   # stage timings at 2 / 12 / 24 MP
```

Code lives in `src/nvs/` (`core` camera, EXIF, I/O and shared types; `depth` model wrapper and refinement;
`render` splatting, holes and limits; `cli`). `tests/synth.py` is a small ray-caster that provides ground-truth
views for the tests.

## Third-party models and licences

- **Depth Pro 2** (<https://github.com/apple-aiml-research/ml-depth-pro-2>): the Python package is installed
  from Apple's repository (not copied here) under Apple's sample-code licence; the **model weights** are under
  Apple's research-only model licence (non-commercial scientific research and academic development). Apple
  Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License
  Agreement. The depth backend is an interface (`nvs.depth.base.DepthBackend`) so another model can be used
  where research-only terms do not fit. This project is not endorsed by Apple.
- **SDXL inpainting** (`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`, optional `infill` group): downloaded on
  request with `nvs fetch-model infill`, never part of this repository. The model card lists CreativeML Open RAIL++-M;
  its use restrictions apply to your use. This project is not endorsed by Stability AI.

## Licence of this repository

This project's own code is licensed under the [Apache License 2.0](LICENSE). That covers this code only: model
weights are separately licensed (see above) and are never distributed with it.
