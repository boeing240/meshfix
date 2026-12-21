# meshfix

[Русская версия](README.md)

A desktop tool for repairing 3D-scan meshes: cleans debris, fills holes,
smooths, simplifies the mesh and exports STL.
Narrative: **scan → repair → done**.

## Installation and running

```bash
pip install -e .
meshfix                      # or: python -m meshfix
python -m meshfix model.stl  # open a file right away
```

- Windows: drag and drop STL/OBJ/PLY onto `meshfix.bat`.
- Linux: `./meshfix.sh [file]`.
- In the window, a model is opened on the **File** tab on the left (**Open
  Model…**, recent files, **Save STL…**, **Close model**, **Exit**) or by
  dropping a file into the window.

## Building the Windows exe

The ready-to-run file is `dist/meshfix.exe`: a single file (~217 MB), no console
window, with a splash screen while it unpacks. Rebuild from the repository root:

```powershell
python -m pip install -e ".[build]"
python -m PyInstaller --noconfirm meshfix.spec
```

- `meshfix.spec` — onefile build: entry point `packaging/entry.py`, an explicit
  list of 37 VTK modules (PyVista loads `vtkmodules` lazily via `importlib`),
  splash `packaging/splash.png`, a filter for pymeshlab `.lib`/test files, and
  the `vtk` shim excluded (otherwise PyInstaller pulls all 156 VTK modules via
  `if TYPE_CHECKING: from vtk import *`).
- Run: `meshfix.exe [model.stl]` or drag STL/OBJ/PLY onto the exe.
- Measured on Xeon E5-1650: the window appears after ~9.5 s (onefile unpacking;
  an onedir build starts in ~3.6 s but is a ~730 MB folder).

### GitHub Releases

Pushing a `v*` tag runs `.github/workflows/release.yml`: it runs the tests,
builds `dist/meshfix.exe` on `windows-latest`, writes `meshfix.exe.sha256` and
publishes a GitHub Release with both files attached. `.github/workflows/ci.yml`
runs the test suite on every push to `main` and on pull requests.

The first release is [v0.1.0](https://github.com/boeing240/meshfix/releases/tag/v0.1.0)
with `meshfix.exe` and `meshfix.exe.sha256` attached.

## How to use

The UI is in English.

1. Open a model (STL / OBJ / PLY) on the **File** tab — diagnostics appear in the floating
   **Model report** card in the top-right corner over the 3D view (opening it
   does not shrink the view): Watertight, Shells, Holes, Non-manifold
   edges/vertices, Self-intersections, Spikes, Rough faces (noise), Triangles,
   Volume, Size. The report is hidden by default; the **▸ Model report** button
   in the top bar opens and collapses it.
2. Press **AUTO REPAIR** in the **Auto Repair** block — a pipeline with the
   recommended settings: cleanup, removing small fragments, hole filling,
   shape-preserving smoothing (cotangent Taubin; sharp edges, boundary and
   seams are pinned), auto-simplification >300k → 300k. Under the button there
   is a short settings summary; in the collapsible **Settings** section every
   step can be enabled or disabled and tuned: **Clean up mesh**, **Remove small
   fragments** (< 1% of the largest shell), **Repair topology**, **Fill holes
   up to** (3.0 mm), **Smooth surface** (10 steps), **Simplify large meshes**
   (> 300 000 → 300 000). Dependent fields are disabled when a step is off;
   **Reset defaults** restores the recommended values; settings persist between
   runs. Skipped steps are logged as `Skipped (off): …`. Holes larger than the
   threshold are treated as real openings and stay open (the diameter is the
   area-equivalent diameter of the loop; hole diameters are shown in the status
   and report). If there are several large shells, the app asks whether to keep
   only the largest. If large holes remain (and hole filling was enabled), it
   offers to close them with Poisson reconstruction. While work is running, a
   progress banner sits under the top bar above the 3D view: the operation
   name, the current stage (for example "Repairing self-intersections"), a
   percentage or a running bar, the elapsed time and **Cancel**; when it ends
   the banner keeps the result for 3–4 s ("Analysis done: Watertight" /
   "needs attention", "Cancelled", "Error: …"). The window stays responsive
   and the camera can be rotated. The
   **Auto Repair** block collapses when its header is clicked.
3. In the **Selection** block, the top row has four icon buttons for selection
   modes: **Brush** (B) — hold LMB and paint over the model (RMB orbits without
   leaving the brush), **Box** (R) — drag a rectangle (the frame is visible
   while dragging), **Hole** (H) — click a hole, **Part** (P) — click a face to
   select the whole connected smooth piece up to sharp edges (on a smooth scan
   with no edges — the region facing roughly the same way). There is no
   separate View mode: when no button is active, LMB orbits and the wheel
   zooms; clicking the active button again or pressing **Esc** clears the mode.
   Below the buttons is a hint for the active mode. Below that are the selected
   face counter, **Undo Sel** (undoes only the selection change, leaves the
   model untouched), **Clear**, **Invert** and the **Front side only** checkbox
   (on by default: selects only the side facing the camera). Hold **Ctrl** to
   add another area to the selection, **Alt** to remove an area. Above the
   counter is the smart selection list **Select** (Defect holes, All holes,
   Open boundary, Sharp edges (rim), Flat faces, Largest flat face, Front side,
   Outer surface, Inner / recessed, Rough scan (noise), Spikes,
   Self-intersections, Non-manifold places, Largest shell, Other shells) and
   the **Select** button; below Clear/Invert are **Grow +** and **Shrink −**
   (add/remove one ring of faces).
4. The **Selected faces** block shows actions only when something is selected
   (otherwise it shows a hint). Pick an **Action** from the list — only its
   parameters are shown below, with the run button under them:
   - **Fill Hole** — **Smooth edge** (straighten a ragged rim), **Trim rim**
     (mm, cut a strip around the hole) and **Fair patch** (smoothed patch:
     centroids relax into a smooth surface — for large irregular holes);
   - **Close End** — **Smooth edge** and **End length** (mm, extrude the rim
     outward and cap it; 0 = flush);
   - **Make Wall** — **Thickness** (mm) and direction **Outward / Inward /
     Both**;
   - **Smooth Selected** — smoothing strength **Light / Medium / Strong**;
   - **Delete Selected Faces**.
   Without a selection the same operations are available on the whole model in
   the **Whole model** block (see below).
5. The **Whole model** block works the same way: choose an **Action**, set its
   parameters (if any) and press the button below:
   **Fill Holes** (whole model, no selection: **Max hole** — mm, 0 = all holes;
   **Trim rim**; **Fair patch**; **Smooth edge**),
   **Close Ends** (close every open boundary; **End length** and
   **Smooth edge**), **Make Wall** (thickness and direction for the whole open
   surface; not applicable to a closed model),
   **Reconstruct Surface (Poisson)**, **Remove Loose Parts**, **Smooth Model**
   (Light / Medium / Strong presets; shape, dimensions and sharp edges are
   preserved), **Simplify** (target triangle count and a "Before → after"
   preview), **Place on Ground** (center XY, bottom at Z = 0),
   **Cut by Plane + Cap** (X/Y/Z axis, coordinate in mm, Keep below/above —
   cuts and caps the cut), **Remesh (isotropic)** (target edge length in mm),
   **Fix Normals** (consistent outward normals), **Fix with MeshFix**
   (self-intersections and topology; **closes holes — do not use on parts with
   real openings**), **Remove Spikes** (pulls needle vertices toward their
   neighbors).
6. Model history — the **←** (back) and **→** (forward) arrows in the top bar
   above the 3D view, separate from the tools: up to 10 steps, the arrow
   tooltip names the operation (**Back: <operation>** / **Forward:
   <operation>**), and the current state is shown in grey next to them
   (**Original model** or the last operation); **Ctrl+Z** / **Ctrl+Y** /
   **Ctrl+Shift+Z**. The same bar has **Reset** (back to the original model) and
   the **Show edges** checkbox. Selection undo (**Undo Sel**) lives in the
   **Selection** block and does not touch model history.
7. **Save STL…** — binary STL, the original file is never overwritten. If the
   model still has unresolved issues (NEEDS ATTENTION), it warns first.
8. The **AI Assistant** block is embedded in the window footer (below the 3D
   view and the left panel) and collapsed by default to one line
   `▸ AI Assistant · off` on the right; expanding it shrinks the scene in height
   and never covers it. It is off by default: the status says "AI is OFF —
   nothing leaves this computer". The **Use AI assistant** checkbox enables it;
   while unchecked, the app makes no network requests. Connection settings
   (**▸ Connection settings**) are hidden by default until filled; once filled
   (a server other than the default local one, a model or an API key) they are
   shown right away. When enabled, set **Server** to any OpenAI-compatible API
   (local llama-server / Ollama / LM Studio or a cloud provider), optionally
   **Model** (empty = the first model on the server) and **API key** (for the
   cloud; stored locally). **Test connection** checks the server and its model
   list. Use the **What's wrong?**, **What next?**, **Fix it** buttons or ask
   your own question: the assistant receives the model state (diagnostics, holes
   and diameters, loop classification "real opening / defect", Auto Repair
   settings, the last report, the selection, the log tail) and answers; the
   model file is never sent. **Clear** clears the chat and its history. In
   normal mode, when the model suggests a next step, an **Apply: …** button
   appears (for example **Auto Repair (holes ≤ 15 mm)**). The **Fix it** button
   (or a request containing "fix"/"почини") enables agent mode: the assistant
   runs steps itself via `ACTION: …` lines (auto_repair, fill_defects, smooth,
   simplify, place, loose_parts, poisson), the app runs them in order, sends
   results back and updates the model; every step can be undone with Undo.
   Real openings (a pipe/duct end, a round planar rim with a tubular wall) are
   classified separately from defects: the assistant is forbidden to fill them,
   `poisson` is rejected while an opening exists, the Auto Repair limit is
   capped just below the smallest opening, and `fill_defects` repairs only
   defects.
   The assistant works with selections: the state includes the selected face
   count and which holes the selection touches; in agent mode (or with **Fix
   it** when a selection exists) it applies actions only to the selection —
   **Fill Selected Hole**, **Close Selected End**, **Make Wall on Selection**,
   **Smooth Selected**, **Delete Selected Faces**. The model can select regions
   itself: `select_defects`, `select_hole index=N`, `select_holes`, and
   geometry-based selections: `select_boundary`, `select_sharp angle=`,
   `select_planar angle= largest=1`,
   `select_facing direction=front|back|top|bottom|left|right angle=`,
   `select_outer depth=`, `select_inner depth=`, `select_rough angle=`,
   `select_spikes`, `select_selfint`, `select_nonmanifold`,
   `select_shell which=largest|others|smallest|index=N`, `grow_selection`,
   `shrink_selection`, `select_clear`, then edit only those faces. For example,
   "select defect holes and fill only them" runs `select_defects` →
   `fill_hole`, "select the part rim" — `select_sharp`, "select the whole front
   face" — `select_planar largest=1` (or `select_facing direction=front`),
   "select inner elements" — `select_inner`, "select the outer surface and make
   a wall" — `select_outer` → `make_wall`. A selection-only request never runs
   destructive actions. Whole-model actions without a selection are `fill_holes`
   (max_mm, trim_mm, smooth_edge, fair; with real openings max_mm is
   automatically capped below the smallest opening), `close_ends` (length,
   smooth_edge) and `make_wall_all` (thickness, direction). Also available:
   `plane_cut` (axis, coordinate, keep), `remesh target_mm=`, `fix_normals`,
   `meshfix`, `remove_spikes`, `fill_hole fair=1`. Filling a selection that
   touches a real opening is rejected; `trim_mm` for the AI is capped at 1 mm;
   `meshfix` is rejected with real openings and without topology problems;
   `plane_cut` — if the plane does not intersect the model; `make_wall_all` —
   if the model is already closed. For explicit commands (cut, remesh, normals,
   spikes, self-intersections, wall, fill all holes, close ends) a
   deterministic fallback works when the local model does not emit an ACTION.
   For reasoning models the client sets the recommended sampling:
   gpt-oss-20b — `temperature=1.0`, `top_p=1.0`, `reasoning_effort=low`,
   `max_tokens` 1024; GLM-4.7-Flash — `temperature=0.7`, `top_p=1.0`,
   `min_p=0.01`, `repeat_penalty=1.0`; regular models get 2048 tokens and a
   360 s timeout. If any model spends all tokens on reasoning and returns an
   empty answer, the request is repeated once with a short "answer with the
   final result only" hint. Local servers receive `enable_thinking=false`
   (not gpt-oss). Regular models (Qwen3.5-2B etc.) use `temperature=0.2`.
   Requests use structured output (`response_format: json_schema`): the model
   returns JSON `{"answer": "...", "actions": [{"action": "...",
   "params": {...}}]}` with the allowed action names constrained by an enum;
   if the server does not support the schema (HTTP 400) or returns plain
   text, the client automatically falls back to the text `ACTION:` /
   `SUGGEST:` protocol. After every agent action the app compares diagnostics
   before/after (real openings, hole count, watertight, volume,
   self-intersections, non-manifold, spikes) and shows the delta in the
   result; a result that made the mesh worse (closed a real opening, more
   holes, lost watertightness, too large a volume change, new topology
   defects; `close_ends` and `make_wall_all` that close real openings when the
   request does not explicitly ask to close ends / make a wall / run Poisson)
   is rolled back (not applied) and the model receives the reason
   and the delta. Default numeric parameters are derived from geometry: the
   state includes the median edge length; `remesh` without target_mm uses it,
   `make_wall`/`make_wall_all` without thickness use 2% of the largest
   dimension (0.5–5 mm), `plane_cut` without a coordinate uses the bbox
   midpoint, and the `trim_mm` cap scales with the median edge (0.1–1 mm).
   Ambiguous holes are marked `ambiguous`, and the assistant must ask the
   user before filling them. The state also carries a "Deterministic safe
   plan" line. For model and prompt evaluation there is a headless harness:
   `python -m meshfix.ai_eval --url http://127.0.0.1:8080/v1 --model <name>
   [--case <name>] [--real <scan.stl>] [--json out.json]` — 9 synthetic cases
   (pipe with defect and openings, spikes, self-intersections, noisy sphere,
   wall, cut, remesh, question) plus a real scan; it prints PASS/FAIL, metric
   deltas and timing. With GLM-4.7-Flash all 9 synthetic cases pass; the real
   Kawasaki duct scan fails: filling its defects adds self-intersections, so
   the verifier rolls the fill back, and Poisson closes the duct openings
   (volume +24%).
9. **Log** is collapsed by default — expand it by clicking its header when you
   need the detailed operation log. The **Auto Repair** block collapses when
   its header is clicked.

## Status

Version 0.1.0 — [release v0.1.0](https://github.com/boeing240/meshfix/releases/tag/v0.1.0).
Test suite: 343 tests (`python -m unittest discover -s tests`).
Highlights:
- left inspector with the File tab (Open Model…, recent files, Save STL…,
  Close model, Exit), model name in the header, progress banner above the
  scene, dark theme with round history arrows;
- one-click Auto Repair pipeline with per-step settings;
- brush/box/hole/part selection, multi-area selection with Ctrl/Alt, smart
  geometry-based selections (defects, sharp edges, planar/front/outer/inner,
  rough, spikes, self-intersections, non-manifold, shells);
- hole filling with trim/fair/smooth-edge, Close End, Make Wall, Poisson,
  MeshFix, plane cut with cap, isotropic remesh, normals, spike removal,
  shape-preserving smoothing, simplification, Place on Ground;
- floating Model report overlay that does not shrink the 3D view, AI Assistant
  embedded in the footer and collapsed by default;
- optional AI assistant: any OpenAI-compatible server (local or cloud), normal
  and agent modes, selection-aware actions, real-opening protection;
- one-file Windows build and GitHub Releases built by Actions on `v*` tags.

Detailed development notes and history are in [docs/history.md](docs/history.md)
(Russian); the functional requirements are in
[docs/requirements.md](docs/requirements.md) (Russian).

## Documentation

- [docs/requirements.md](docs/requirements.md) — functional requirements and
  acceptance criteria (Russian).
- [docs/state.md](docs/state.md) — current work (Russian).
- [docs/history.md](docs/history.md) — development history and benchmarks (Russian).
