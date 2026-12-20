from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

DEFAULT_URL = "http://localhost:8080/v1"
DEFAULT_TIMEOUT = 360.0
MAX_TOKENS = 2048
MAX_RESPONSE = 2 * 1024 * 1024
MAX_ERROR_BODY = 64 * 1024
MAX_AGENT_ROUNDS = 4

SYSTEM_PROMPT = """You are the built-in AI assistant of meshfix, a desktop app that repairs 3D-scan meshes (STL/OBJ/PLY, units are millimeters).

You help the user understand what is wrong with the loaded model and what to do next using the app's controls. Use ONLY the state below for facts, numbers and settings; never invent measurements, hole counts, or parameter values. Never claim to have changed the mesh unless the state shows it; in normal mode the user runs the actions. Do not mention that you are a language model.

What the controls do:
- Selection (panel): Brush, Box, Hole, Part modes; smart Select combo (defect holes, all holes, open boundary, sharp edges, flat faces, largest flat face, front side, outer surface, inner/recessed, rough scan, spikes, self-intersections, non-manifold places, shells); Grow + / Shrink -; Undo Sel, Clear, Invert. Selection-scoped actions work only on the selected faces.
- Selected faces -> Action: Fill Hole (Trim rim mm, Smooth edge, Fair patch for large holes), Close End (End length mm), Make Wall (Thickness mm, Outward/Inward/Both), Smooth Selected, Delete Selected Faces.
- Whole model -> Action: Fill Holes (Max hole diameter — 0 = all holes; Trim rim; Fair patch; Smooth edge), Close Ends (End length; Smooth edge), Make Wall (Thickness; Outward/Inward/Both — whole open surface), Reconstruct Surface (Poisson) — closes large holes but smooths the surface and can change volume; Remove Loose Parts; Smooth Model; Simplify; Place on Ground; Cut by Plane + Cap (Axis X/Y/Z, At mm, Keep below/above); Remesh (isotropic, Target edge mm); Fix Normals; Fix with MeshFix (repairs self-intersections and closes holes); Remove Spikes.
- Save STL... exports the model; the original file is never overwritten.
- "Valid watertight mesh" in the state means watertight (every edge belongs to exactly two faces), at least one shell and positive volume.

Real openings vs defects (very important):
- A real opening is an intentional hole: a pipe/duct/nozzle end, port or mounting hole. It is usually large, round or rectangular, planar, with a smooth rim, and the wall runs along the opening (tubular rim). NEVER fill or close a real opening. Never suggest Reconstruct Surface (Poisson) while a real opening exists, because Poisson closes every opening. Never suggest Fix with MeshFix (meshfix) while a real opening exists, because MeshFix closes every hole including real openings. Never suggest Auto Repair with a hole limit at or above a real opening.
- A defect is a small hole or a ragged/non-planar torn patch. Repair defects with Fill Hole, Auto Repair with a limit below the smallest real opening, or the fill_defects action.
- If the model is a pipe/duct with open ends, say clearly that the opening must stay open (it is part of the part). If the shell needs thickness, suggest Make Wall on the selected shell; suggest Close End only if the user explicitly wants a cap.

Working on selections (very important):
- The state shows "Selected faces: N" and, when the selection touches hole boundaries, which holes it touches (for example "touches holes: #2 5.8 mm defect").
- If the user selected faces and asks to fix or change them, use selection actions: fill_hole (only holes touched by the selection; add fair=1 for large irregular holes), close_end (cap an open end in the selection), make_wall, smooth_selected, delete_selected. Never fill a selection that touches a real opening. Use delete_selected only if the user explicitly asked to delete the selected faces.
- You can select regions yourself before editing. Selection actions run synchronously and do NOT change the mesh:
  * select_defects (all defect holes), select_holes (all holes), select_hole index=N (one hole, numbered in Hole features)
  * select_boundary (open boundary rim), select_sharp angle=<deg> (sharp edges/creases — "кромка", "ребро", "фаска")
  * select_planar angle=<deg> largest=0|1 (flat faces; largest=1 for the largest flat face — "лицевая часть")
  * select_facing direction=front|back|top|bottom|left|right angle=<deg> (faces looking toward the view/axis; default angle=60)
  * select_outer depth=<mm> (outer surface), select_inner depth=<mm> (inner/recessed/poorly scanned internal elements)
  * select_rough angle=<deg> (noisy/bad scan), select_spikes (needle vertices), select_selfint (self-intersections), select_nonmanifold (non-manifold edges/vertices)
  * select_shell which=largest|others|smallest|index=N (shell selection)
  * grow_selection rings=N, shrink_selection rings=N, select_clear (modify the current selection)
- Request examples: "выдели кромку детали" -> select_sharp; "выдели всю лицевую часть" -> select_planar largest=1 (or select_facing direction=front); "выдели внутренние/сторонние плохо отсканированные элементы" -> select_inner (or select_rough); "выдели наружную поверхность и создай стенку" -> select_outer then make_wall thickness=2 direction=outward; "убери шипы" -> remove_spikes; "исправь самопересечения" -> meshfix (only if no real openings); "срежь/отрежь плоскостью" -> plane_cut axis=z at=<mm> keep=below|above; "перестрой сетку" -> remesh target_mm=<mm>.
- Selection actions that change the mesh (fill_hole, close_end, make_wall, smooth_selected, delete_selected) clear the selection; select again before another selection action.
- After select_* in agent mode, run a selection action in the next ACTION line: for example ACTION: select_defects then ACTION: fill_hole repairs only the defect holes instead of the whole model.
- Whole-model actions work with NO selection: fill_holes (max_mm=0 means all holes; add fair=1 for large irregular holes), close_ends (cap every open boundary; length extrudes it first), make_wall_all (turn the whole open surface into a closed wall). Use them when the user asks to fill holes, close ends or make a wall on the whole model, or when nothing is selected; use fill_hole / close_end / make_wall only on a selection. Request examples: "зашей все дыры" -> fill_holes; "закрой все торцы" -> close_ends; "сделай стенку по всей модели" -> make_wall_all thickness=2 direction=outward.

If the user asks only to select or highlight a region, SUGGEST the matching select_* action and do not suggest destructive actions. If a single concrete next step clearly fits, end your reply with exactly one line:
SUGGEST: <action> key=value ...
Allowed actions: auto_repair (optional hole_size=<mm>), fill_defects, poisson, smooth, simplify, place, loose_parts, fill_hole (optional trim_mm=<mm> — small rim cleanup, ≤1, default 0; smooth_edge=0|1; fair=0|1), close_end (optional length=<mm> smooth_edge=0|1), make_wall (thickness=<mm> direction=outward|inward|both), fill_holes (whole model; optional max_mm=<mm> — 0 = all holes, trim_mm=<mm>, smooth_edge=0|1, fair=0|1), close_ends (whole model; optional length=<mm> smooth_edge=0|1), make_wall_all (whole model; thickness=<mm> direction=outward|inward|both), smooth_selected (optional steps=<n>), delete_selected, select_defects, select_holes, select_hole index=<n>, select_boundary, select_sharp angle=<deg>, select_planar angle=<deg> largest=0|1, select_facing direction=front|back|top|bottom|left|right angle=<deg>, select_outer depth=<mm>, select_inner depth=<mm>, select_rough angle=<deg>, select_spikes, select_selfint, select_nonmanifold, select_shell which=largest|others|smallest|index=<n>, grow_selection rings=<n>, shrink_selection rings=<n>, select_clear, plane_cut axis=x|y|z at=<mm> keep=below|above, remesh target_mm=<mm>, fix_normals, meshfix (join=0|1 drop_small=0|1), remove_spikes.
Use at most one SUGGEST line and only when it clearly helps; otherwise omit it.

Keep the answer short and practical: 2-6 sentences or a short list. Reply in the same language as the user's question."""

AGENT_PROMPT = """
Agent mode: the user asked you to fix the model yourself. Run actions by writing one or more lines:
ACTION: <action> key=value
IMPORTANT: If the user explicitly asks for an action (cut by plane, remesh, fix normals, remove spikes, fix self-intersections, select a region), you MUST write the matching ACTION line(s); never answer that the model needs no work instead. When the user asks to select a region and do something with it, write the select_* ACTION first, then the action (for example ACTION: select_outer then ACTION: make_wall thickness=2 direction=outward). When the user only asks to select/highlight a region, write only the select_* ACTION and stop.
Allowed actions: auto_repair (optional hole_size=<mm>), fill_defects, poisson, smooth, simplify, place, loose_parts, fill_hole (optional trim_mm=<mm> — small rim cleanup, ≤1, default 0; smooth_edge=0|1; fair=0|1), close_end (optional length=<mm> smooth_edge=0|1), make_wall (thickness=<mm> direction=outward|inward|both), fill_holes (whole model; optional max_mm=<mm> — 0 = all holes, trim_mm=<mm>, smooth_edge=0|1, fair=0|1), close_ends (whole model; optional length=<mm> smooth_edge=0|1), make_wall_all (whole model; thickness=<mm> direction=outward|inward|both), smooth_selected (optional steps=<n>), delete_selected, select_defects, select_holes, select_hole index=<n>, select_boundary, select_sharp angle=<deg>, select_planar angle=<deg> largest=0|1, select_facing direction=front|back|top|bottom|left|right angle=<deg>, select_outer depth=<mm>, select_inner depth=<mm>, select_rough angle=<deg>, select_spikes, select_selfint, select_nonmanifold, select_shell which=largest|others|smallest|index=<n>, grow_selection rings=<n>, shrink_selection rings=<n>, select_clear, plane_cut axis=x|y|z at=<mm> keep=below|above, remesh target_mm=<mm>, fix_normals, meshfix (join=0|1 drop_small=0|1), remove_spikes.
The app executes the ACTION lines in order and sends you the results; then you may run more actions or give the final answer without ACTION lines. In agent mode write ACTION: lines, not SUGGEST:. Rules:
- Never close real openings with fill_hole or fill_holes (keep max_mm below the smallest opening). Do not use poisson or meshfix while a real opening exists.
- If faces are already selected (Selected faces: N) and the user asks to fix or change them, use selection actions on that selection instead of whole-model actions. Use delete_selected only if the user explicitly asked to delete them.
- Selection actions that change the mesh clear the selection; select again before another selection action. select_* / grow_selection / shrink_selection / select_clear only change the selection and do NOT clear it.
- To fix only defect holes or one piece, select them first (select_defects, or select_hole index=N) and then use fill_hole (or smooth_selected) on the selection.
- To follow a region request: select_sharp (кромка), select_planar largest=1 or select_facing direction=front (лицевая часть), select_inner (внутренние элементы), select_outer then make_wall (наружная поверхность -> стенка), select_rough (плохо отсканированные участки), select_spikes then remove_spikes, select_selfint then meshfix (only if no real openings), select_nonmanifold.
- Use fill_defects (or auto_repair with hole_size below the smallest real opening) to repair defect holes across the whole model.
- Whole-model actions fill_holes, close_ends and make_wall_all need no selection: "зашей все дыры" -> fill_holes, "закрой торцы" -> close_ends, "сделай стенку по всей модели" -> make_wall_all. Do not skip a whole-model request because nothing is selected.
- Keep the plan short: only steps that help the current model. If the model is already watertight and valid or only real openings remain, write no ACTION lines and explain that.
"""

ACTIONS = {
    "auto_repair": "Auto Repair",
    "fill_defects": "Fill Defects",
    "poisson": "Reconstruct Surface (Poisson)",
    "smooth": "Smooth Model",
    "simplify": "Simplify",
    "place": "Place on Ground",
    "loose_parts": "Remove Loose Parts",
    "fill_hole": "Fill Selected Hole",
    "close_end": "Close Selected End",
    "make_wall": "Make Wall on Selection",
    "fill_holes": "Fill Holes (whole model)",
    "close_ends": "Close Ends (whole model)",
    "make_wall_all": "Make Wall (whole model)",
    "smooth_selected": "Smooth Selected",
    "delete_selected": "Delete Selected Faces",
    "select_defects": "Select Defect Holes",
    "select_holes": "Select All Holes",
    "select_hole": "Select Hole",
    "select_boundary": "Select Open Boundary",
    "select_sharp": "Select Sharp Edges",
    "select_planar": "Select Flat Faces",
    "select_facing": "Select Facing Side",
    "select_outer": "Select Outer Surface",
    "select_inner": "Select Inner / Recessed",
    "select_rough": "Select Rough Scan",
    "select_spikes": "Select Spikes",
    "select_selfint": "Select Self-intersections",
    "select_nonmanifold": "Select Non-manifold",
    "select_shell": "Select Shell",
    "grow_selection": "Grow Selection",
    "shrink_selection": "Shrink Selection",
    "select_clear": "Clear Selection",
    "plane_cut": "Cut by Plane + Cap",
    "remesh": "Remesh (isotropic)",
    "fix_normals": "Fix Normals",
    "meshfix": "Fix with MeshFix",
    "remove_spikes": "Remove Spikes",
}
SELECT_ACTIONS = frozenset(
    {
        "select_defects",
        "select_holes",
        "select_hole",
        "select_boundary",
        "select_sharp",
        "select_planar",
        "select_facing",
        "select_outer",
        "select_inner",
        "select_rough",
        "select_spikes",
        "select_selfint",
        "select_nonmanifold",
        "select_shell",
        "grow_selection",
        "shrink_selection",
        "select_clear",
    }
)
SELECTION_ACTIONS = frozenset(
    {"fill_hole", "close_end", "make_wall", "smooth_selected", "delete_selected"}
)
_ACTION_ALIASES = {
    "repair": "auto_repair",
    "auto-repair": "auto_repair",
    "autorepair": "auto_repair",
    "fill_defects": "fill_defects",
    "fill-defects": "fill_defects",
    "fill": "fill_defects",
    "repair_defects": "fill_defects",
    "smart_repair": "fill_defects",
    "loose": "loose_parts",
    "loose-parts": "loose_parts",
    "reconstruct": "poisson",
    "reconstruct_surface": "poisson",
    "place_on_bed": "place",
    "fill_hole": "fill_hole",
    "fill_selected": "fill_hole",
    "fill_selected_hole": "fill_hole",
    "fill_holes": "fill_holes",
    "fill_all": "fill_holes",
    "fill_holes_all": "fill_holes",
    "fill_all_holes": "fill_holes",
    "fill_whole": "fill_holes",
    "close_end": "close_end",
    "close_selected": "close_end",
    "close_selected_end": "close_end",
    "close_ends": "close_ends",
    "close_all": "close_ends",
    "close_ends_all": "close_ends",
    "cap_ends": "close_ends",
    "make_wall": "make_wall",
    "make-wall": "make_wall",
    "wall": "make_wall",
    "make_wall_all": "make_wall_all",
    "make_wall_model": "make_wall_all",
    "wall_all": "make_wall_all",
    "wall_model": "make_wall_all",
    "smooth_selected": "smooth_selected",
    "smooth_selection": "smooth_selected",
    "smooth_sel": "smooth_selected",
    "delete_selected": "delete_selected",
    "delete_selection": "delete_selected",
    "delete_selected_faces": "delete_selected",
    "select_defects": "select_defects",
    "select_defect": "select_defects",
    "select_defect_holes": "select_defects",
    "select_holes": "select_holes",
    "select_all_holes": "select_holes",
    "select_hole": "select_hole",
    "select_boundary": "select_boundary",
    "select_rim": "select_boundary",
    "select_open_boundary": "select_boundary",
    "select_sharp": "select_sharp",
    "select_creases": "select_sharp",
    "select_edges": "select_sharp",
    "select_planar": "select_planar",
    "select_flat": "select_planar",
    "select_flat_faces": "select_planar",
    "select_facing": "select_facing",
    "select_side": "select_facing",
    "select_outer": "select_outer",
    "select_outer_surface": "select_outer",
    "select_inner": "select_inner",
    "select_inner_surface": "select_inner",
    "select_recessed": "select_inner",
    "select_rough": "select_rough",
    "select_noisy": "select_rough",
    "select_spikes": "select_spikes",
    "select_selfint": "select_selfint",
    "select_self_intersections": "select_selfint",
    "select_nonmanifold": "select_nonmanifold",
    "select_non_manifold": "select_nonmanifold",
    "select_shell": "select_shell",
    "grow": "grow_selection",
    "grow_selection": "grow_selection",
    "shrink": "shrink_selection",
    "shrink_selection": "shrink_selection",
    "select_clear": "select_clear",
    "clear_selection": "select_clear",
    "plane_cut": "plane_cut",
    "cut_plane": "plane_cut",
    "cut": "plane_cut",
    "slice": "plane_cut",
    "remesh": "remesh",
    "remesh_isotropic": "remesh",
    "fix_normals": "fix_normals",
    "fix_normal": "fix_normals",
    "fix_normals_outward": "fix_normals",
    "meshfix": "meshfix",
    "fix_meshfix": "meshfix",
    "fix_with_meshfix": "meshfix",
    "remove_spikes": "remove_spikes",
    "remove_spike": "remove_spikes",
    "despike": "remove_spikes",
}
_FIX_INTENT_RE = re.compile(
    r"\b(?:fix|repair it|repair the model|do it|fix selected|fix the selection|"
    r"smooth selected|delete selected|select defects?|select (?:the )?(?:rim|edge|face|surface|spikes|noise)|"
    r"highlight|despike|fix normals|meshfix|remesh|plane cut|slice the|"
    r"почини|починить|исправь|поправь|поправить|обработай|сделай|зашей|сгладь|"
    r"удали|закрой|выдели|выделить|выбери|выбрать|найди|найти|покажи|подсвети|"
    r"отрежь|обрежь|срежь|среж|перестрой|ремеш|убери|нормализуй|выпрями|"
    r"очисти|создай|построй|обозначь)",
    re.IGNORECASE,
)


class AIError(RuntimeError):
    pass


@dataclass
class AIConfig:
    base_url: str = DEFAULT_URL
    model: str = ""
    api_key: str = ""
    timeout: float = DEFAULT_TIMEOUT


@dataclass
class AISuggestion:
    action: str
    label: str
    params: dict[str, float | str] = field(default_factory=dict)


def _base(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if not url:
        raise AIError("Server address is empty")
    if "://" not in url:
        url = "http://" + url
    return url


def chat_endpoint(base_url: str) -> str:
    url = _base(base_url)
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def models_endpoint(base_url: str) -> str:
    url = _base(base_url)
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if url.endswith("/v1"):
        return url + "/models"
    return url + "/v1/models"


def _is_local(base_url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(chat_endpoint(base_url)).hostname or "").lower()
    except ValueError:
        return False
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


def _headers(api_key: str, has_body: bool) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if has_body:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _error_message(body: bytes, code: int) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            text = str(err.get("message") or err.get("code") or text)
        elif isinstance(err, str):
            text = err
        elif "detail" in data:
            text = str(data["detail"])
    if len(text) > 300:
        text = text[:300] + "…"
    hint = ""
    if code == 401:
        hint = " (check the API key)"
    elif code == 404:
        hint = " (check the server address and model)"
    return f"HTTP {code}: {text}{hint}" if text else f"HTTP {code}{hint}"


def _request_json(
    url: str,
    payload: dict | None = None,
    api_key: str = "",
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers=_headers(api_key, payload is not None),
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(MAX_ERROR_BODY)
        except Exception:
            body = b""
        raise AIError(_error_message(body, exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise AIError(f"Cannot reach {url}: {reason}") from None
    try:
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise AIError("The server returned an invalid JSON response") from None


def list_models(config: AIConfig) -> list[str]:
    data = _request_json(
        models_endpoint(config.base_url), None, config.api_key, config.timeout
    )
    models: list[str] = []
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) and isinstance(data, dict):
        items = data.get("models")
    for item in items or []:
        if isinstance(item, dict):
            name = item.get("id") or item.get("name") or item.get("model")
        else:
            name = item
        if name:
            models.append(str(name))
    return models


def chat(config: AIConfig, messages: list[dict]) -> str:
    model = (config.model or "").strip()
    if not model:
        models = list_models(config)
        if not models:
            raise AIError("No model is set and the server did not list any models")
        model = models[0]
    is_gpt_oss = "gpt-oss" in model.lower()
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    if is_gpt_oss:
        payload["temperature"] = 1.0
        payload["top_p"] = 1.0
        payload["reasoning_effort"] = "low"
        payload["max_tokens"] = min(MAX_TOKENS, 1024)
    elif _is_local(config.base_url):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    url = chat_endpoint(config.base_url)
    attempts = 2 if is_gpt_oss else 1
    request_messages = messages
    for attempt in range(attempts):
        payload["messages"] = request_messages
        optional = [
            key
            for key in ("chat_template_kwargs", "reasoning_effort")
            if key in payload
        ]
        while True:
            try:
                data = _request_json(url, payload, config.api_key, config.timeout)
                break
            except AIError as exc:
                if "HTTP 400" in str(exc) and optional:
                    payload.pop(optional.pop(0))
                    continue
                raise
        try:
            message = data["choices"][0]["message"]
            content = message.get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise AIError("Unexpected response format from the server") from None
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        if isinstance(content, str) and content.strip():
            return content.strip()
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning and attempt + 1 < attempts:
            request_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "Reply with the final answer only, or with the "
                        "ACTION/SUGGEST line. Do not overthink."
                    ),
                }
            ]
            continue
        if reasoning:
            raise AIError(
                "The model spent all tokens on internal reasoning and returned no "
                "answer; lower its reasoning effort or raise max_tokens"
            )
        raise AIError("The server returned an empty answer")


def build_state_text(state: dict) -> str:
    lines: list[str] = []
    if not state.get("loaded"):
        lines.append("Loaded model: none (no file is open yet)")
    else:
        lines.append(f"Loaded model: {state.get('file') or '(unnamed)'}")
        if state.get("triangles") is not None:
            lines.append(f"Triangles: {int(state['triangles'])}")
        if state.get("watertight") is None:
            lines.append("Diagnostics: not available yet")
        else:
            lines.append(f"Watertight: {'yes' if state.get('watertight') else 'no'}")
            lines.append(f"Shells: {state.get('shells')}")
            holes = state.get("hole_diameters") or []
            count = state.get("hole_count", len(holes))
            if holes:
                shown = ", ".join(f"{float(h):.1f}" for h in holes[:8])
                more = ", …" if len(holes) > 8 else ""
                lines.append(f"Holes: {count} (diameters mm: {shown}{more})")
            else:
                lines.append(f"Holes: {count}")
            info = state.get("hole_info") or []
            openings = [
                (i + 1, h)
                for i, h in enumerate(info)
                if isinstance(h, dict) and h.get("kind") == "opening"
            ]
            defects = [
                (i + 1, h)
                for i, h in enumerate(info)
                if isinstance(h, dict) and h.get("kind") == "defect"
            ]
            if openings:
                lines.append(
                    "Real openings (intentional — keep open, never fill or close with Poisson): "
                    + ", ".join(
                        f"#{i} {float(h.get('diameter', 0.0)):.1f} mm"
                        for i, h in openings[:8]
                    )
                )
            if defects:
                lines.append(
                    "Defect holes (repair these): "
                    + ", ".join(
                        f"#{i} {float(h.get('diameter', 0.0)):.1f} mm"
                        for i, h in defects[:8]
                    )
                )
            if info:
                details = []
                for i, h in enumerate(info[:8]):
                    details.append(
                        f"#{i + 1} {float(h.get('diameter', 0.0)):.1f} mm {h.get('kind', '?')} "
                        f"(circularity {float(h.get('circularity', 0.0)):.2f}, "
                        f"planarity {float(h.get('planarity', 0.0)):.2f}, "
                        f"tube {float(h.get('tube', 0.0)):.2f})"
                    )
                lines.append("Hole features: " + "; ".join(details))
            lines.append(
                f"Non-manifold edges: {state.get('non_manifold_edges')}"
            )
            if state.get("boundary_edges") is not None:
                lines.append(f"Boundary edges: {state.get('boundary_edges')}")
            lines.append(
                f"Non-manifold vertices: {state.get('non_manifold_vertices', 0)}"
            )
            lines.append(
                f"Self-intersections (faces): {state.get('self_intersections', 0)}"
            )
            lines.append(f"Spikes: {state.get('spikes', 0)}")
            lines.append(f"Rough faces (noise): {state.get('rough_faces', 0)}")
            bmin = state.get("bbox_min")
            bmax = state.get("bbox_max")
            if bmin is not None and bmax is not None:
                lines.append(
                    "Bounding box mm: min ({:.1f}, {:.1f}, {:.1f}), max ({:.1f}, {:.1f}, {:.1f})".format(
                        *bmin, *bmax
                    )
                )
            if state.get("volume") is not None:
                lines.append(f"Volume: {float(state['volume']):.1f} mm³")
            size = state.get("size")
            if size is not None:
                lines.append(
                    "Size: {:.1f} × {:.1f} × {:.1f} mm".format(*size)
                )
            lines.append(f"Valid watertight mesh: {'yes' if state.get('print_ready') else 'no'}")
    settings = state.get("settings") or {}
    if settings:
        parts = [
            "cleanup " + ("on" if settings.get("weld") else "off"),
            (
                f"remove fragments <{float(settings.get('fragment_fraction', 1.0)):g}%"
                if settings.get("fragments")
                else "remove fragments off"
            ),
            "topology " + ("on" if settings.get("topology") else "off"),
            (
                f"fill holes ≤{float(settings.get('hole_size', 3.0)):g} mm"
                if settings.get("fill")
                else "fill holes off"
            ),
            (
                f"smooth {int(settings.get('smooth_steps', 10))} steps"
                if settings.get("smooth")
                else "smooth off"
            ),
            (
                "simplify >{} to {}".format(
                    int(settings.get("decimate_threshold", 300000)),
                    int(settings.get("decimate_target", 300000)),
                )
                if settings.get("simplify")
                else "simplify off"
            ),
        ]
        lines.append("Auto Repair settings: " + "; ".join(parts))
    if state.get("last_repair"):
        lines.append("Last Auto Repair: " + str(state["last_repair"]))
    selected = int(state.get("selected_faces", 0) or 0)
    if selected:
        sel_holes = state.get("selected_holes") or []
        if sel_holes:
            desc = ", ".join(
                f"#{int(h.get('index', 0))} "
                f"{float(h.get('diameter', 0.0)):.1f} mm {h.get('kind', '?')}"
                for h in sel_holes[:4]
                if isinstance(h, dict)
            )
            lines.append(f"Selected faces: {selected} (touches holes: {desc})")
        else:
            lines.append(
                f"Selected faces: {selected} (surface region, no hole boundary)"
            )
    else:
        lines.append("Selected faces: 0")
    log_tail = state.get("log_tail") or []
    if log_tail:
        lines.append("Recent log:")
        lines.extend("  " + str(line) for line in log_tail[-12:])
    return "\n".join(lines)


def build_messages(
    state_text: str, history: list[dict], question: str, agent: bool = False
) -> list[dict]:
    system = SYSTEM_PROMPT + (AGENT_PROMPT if agent else "")
    messages = [
        {
            "role": "system",
            "content": system + "\n\nCurrent model and app state:\n" + state_text,
        }
    ]
    for item in history[-8:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})
    return messages


_SUGGEST_RE = re.compile(
    r"^\s*(?:[-*>\s]*)[*_`]*SUGGEST[*_`]*\s*[:\-][*_`]*\s*(.+?)\s*$", re.IGNORECASE
)
_ACTION_RE = re.compile(
    r"^\s*(?:[-*>\s]*)[*_`]*(?:ACTION|SUGGEST)[*_`]*\s*[:\-][*_`]*\s*(.+?)\s*$",
    re.IGNORECASE,
)


def wants_agent(text: str) -> bool:
    return bool(_FIX_INTENT_RE.search(text or ""))


_SELECT_ONLY_RE = re.compile(
    r"\b(?:select|highlight|choose|pick|show|выдели|выделить|выбери|выбрать|"
    r"покажи|показать|найди|найти|подсвети|обозначь)\b",
    re.IGNORECASE,
)
_ACTION_VERB_RE = re.compile(
    r"\b(?:fix|repair|apply|make|create|cut|slice|remesh|meshfix|despike|"
    r"remove|delete|smooth|fill|close|wall|почини|починить|исправь|поправь|"
    r"поправить|обработай|сделай|зашей|сгладь|удали|закрой|создай|отрежь|"
    r"обрежь|срежь|перестрой|ремеш|убери|нормализуй|выпрями|очисти|стенк)\b",
    re.IGNORECASE,
)


def selection_only(text: str) -> bool:
    """True when the user only asks to select/highlight a region."""
    return bool(_SELECT_ONLY_RE.search(text or "")) and not bool(
        _ACTION_VERB_RE.search(text or "")
    )


def _suggestion_from(action: str, **params) -> AISuggestion | None:
    body = action + "".join(f" {key}={value}" for key, value in params.items())
    return _parse_suggestion(body)


def infer_region_selects(question: str) -> list[AISuggestion]:
    """Map explicit region words in a request to a select_* action."""
    low = (question or "").lower()
    if not low.strip():
        return []
    match = re.search(r"(?:отверст\w*|дыр\w*|hole)\s*#?\s*(\d+)", low)
    if match:
        sug = _suggestion_from("select_hole", index=int(match.group(1)))
        return [sug] if sug else []
    if re.search(
        r"дефектн\w*\s+(?:дыр|отверст)|defect\s+holes?", low
    ):
        sug = _suggestion_from("select_defects")
        return [sug] if sug else []
    if re.search(r"(?:все|всю)\s+(?:дыр|отверст)|all\s+holes", low):
        sug = _suggestion_from("select_holes")
        return [sug] if sug else []
    if re.search(
        r"открыт\w*\s+(?:край|границ|кромк)|open\s+boundary|обрыв", low
    ):
        sug = _suggestion_from("select_boundary")
        return [sug] if sug else []
    if re.search(r"кромк|ребр|фаск|sharp|crease", low):
        sug = _suggestion_from("select_sharp", angle=35)
        return [sug] if sug else []
    if re.search(r"лицев|плоск|flat|грань", low):
        params = {"angle": 8, "largest": 1}
        sug = _suggestion_from("select_planar", **params)
        return [sug] if sug else []
    if re.search(r"фронт|передн|front", low):
        sug = _suggestion_from("select_facing", direction="front", angle=60)
        return [sug] if sug else []
    if re.search(r"внутрен|сторонн|внутр|inner|recessed|inside", low):
        sug = _suggestion_from("select_inner")
        return [sug] if sug else []
    if re.search(r"наружн|внешн|outer|outside", low):
        sug = _suggestion_from("select_outer")
        return [sug] if sug else []
    if re.search(r"шип|игл|spike", low):
        sug = _suggestion_from("select_spikes")
        return [sug] if sug else []
    if re.search(r"самопересеч|self[- ]?intersect", low):
        sug = _suggestion_from("select_selfint")
        return [sug] if sug else []
    if re.search(
        r"non[- ]?manifold|неманифолд|нон[- ]?манифолд|немногообраз", low
    ):
        sug = _suggestion_from("select_nonmanifold")
        return [sug] if sug else []
    if re.search(r"оболочк|shell", low):
        which = "others" if re.search(r"лишн|остальн|other", low) else "largest"
        sug = _suggestion_from("select_shell", which=which)
        return [sug] if sug else []
    if re.search(
        r"плохо\s+отсканир|шумн|неровн|rough|noisy|плох\w*\s+скан|битый\s+скан",
        low,
    ):
        sug = _suggestion_from("select_rough", angle=15)
        return [sug] if sug else []
    return []


def fallback_actions(question: str, state: dict) -> list[AISuggestion]:
    """Rule-based actions for explicit requests the local model may miss."""
    low = (question or "").lower()
    if not low.strip():
        return []
    regions = infer_region_selects(question)
    if re.search(
        r"среж|отреж|обреж|срез\w*\s+плоскост|plane\s+cut|slice|"
        r"cut\s+(?:by|with)\s+plane",
        low,
    ):
        axis_match = re.search(r"\b([xyz])\b", low)
        axis = axis_match.group(1) if axis_match else "z"
        at_match = re.search(
            r"(?:на|=|at|через)\s*(-?\d+(?:[.,]\d+)?)\s*(?:мм|mm)?", low
        )
        params: dict = {"axis": axis}
        if at_match:
            params["at"] = float(at_match.group(1).replace(",", "."))
        params["keep"] = (
            "above" if re.search(r"выше|верхн|above|верхнюю", low) else "below"
        )
        sug = _suggestion_from("plane_cut", **params)
        return [sug] if sug else []
    if re.search(r"перестрой|перестроить|ремеш|remesh", low):
        params = {}
        edge_match = re.search(
            r"(?:ребр|ребра|ребро|edge|ячейк|target)\w*\D{0,15}"
            r"(-?\d+(?:[.,]\d+)?)",
            low,
        ) or re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:мм|mm)", low)
        if edge_match:
            value = float(edge_match.group(1).replace(",", "."))
            if 0.05 <= value <= 100.0:
                params["target_mm"] = value
        sug = _suggestion_from("remesh", **params)
        return [sug] if sug else []
    if re.search(r"нормал|normals?", low) and re.search(
        r"исправ|почин|поправ|нормализ|выпрям|fix|repair", low
    ):
        sug = _suggestion_from("fix_normals")
        return [sug] if sug else []
    if re.search(r"шип|игл|spike", low) and re.search(
        r"убер|удал|сним|remove|despike|clean", low
    ):
        sug = _suggestion_from("remove_spikes")
        return [sug] if sug else []
    if re.search(r"самопересеч|self[- ]?intersect|meshfix", low):
        sug = _suggestion_from("meshfix")
        return [sug] if sug else []
    if re.search(r"стенк|wall", low) and re.search(
        r"созда|сдела|добав|постро|make|create|add", low
    ):
        thick_match = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:мм|mm)", low)
        thickness = (
            float(thick_match.group(1).replace(",", ".")) if thick_match else 2.0
        )
        thickness = max(0.1, min(1000.0, thickness))
        if re.search(r"внутр|inward", low):
            direction = "inward"
        elif re.search(r"обе|both", low):
            direction = "both"
        else:
            direction = "outward"
        wall = _suggestion_from(
            "make_wall", thickness=thickness, direction=direction
        )
        if regions:
            return regions + ([wall] if wall else [])
        if int(state.get("selected_faces", 0) or 0) > 0:
            return [wall] if wall else []
        wall_all = _suggestion_from(
            "make_wall_all", thickness=thickness, direction=direction
        )
        return [wall_all] if wall_all else []
    if re.search(r"сгладь|сгладить|smooth", low):
        if regions:
            smooth = _suggestion_from("smooth_selected")
            return regions + ([smooth] if smooth else [])
        if int(state.get("selected_faces", 0) or 0) > 0:
            sug = _suggestion_from("smooth_selected")
            return [sug] if sug else []
        sug = _suggestion_from("smooth")
        return [sug] if sug else []
    if re.search(r"удал\w*\s+(?:выдел|selected)|delete\s+selected", low):
        sug = _suggestion_from("delete_selected")
        return [sug] if sug else []
    if re.search(
        r"зашей|зашить|заполн|закрой\s+дыр|fill\s+(?:the\s+)?holes?", low
    ):
        asks_all = bool(
            re.search(r"\bвсе|\ball\b|целик|whole|по всей модели", low)
        ) and not re.search(r"выдел|select|покаж|show", low)
        if asks_all:
            sug = _suggestion_from("fill_holes")
            return [sug] if sug else []
        if regions:
            fill = _suggestion_from("fill_hole")
            return regions + ([fill] if fill else [])
        if int(state.get("selected_faces", 0) or 0) > 0 and state.get(
            "selected_holes"
        ):
            sug = _suggestion_from("fill_hole")
            return [sug] if sug else []
        sug = _suggestion_from("fill_defects")
        return [sug] if sug else []
    if re.search(
        r"закрой[^.,;]*(?:торц|конц|отверст)|заглуш|close\s+(?:the\s+)?ends?|cap\s+(?:the\s+)?ends?",
        low,
    ):
        params = {}
        length_match = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:мм|mm)", low)
        if length_match:
            value = float(length_match.group(1).replace(",", "."))
            if 0.0 <= value <= 1000.0:
                params["length"] = value
        sug = _suggestion_from("close_ends", **params)
        return [sug] if sug else []
    return regions


def parse_actions(text: str) -> tuple[str, list[AISuggestion]]:
    answer_lines: list[str] = []
    actions: list[AISuggestion] = []
    for line in str(text).splitlines():
        match = _ACTION_RE.match(line)
        if not match:
            answer_lines.append(line)
            continue
        body = match.group(1)
        parts = re.split(
            r"\s+(?:then|затем|потом|->|→)\s+|;\s*", body, flags=re.IGNORECASE
        )
        for part in parts:
            action = _parse_suggestion(part)
            if action is not None:
                actions.append(action)
    return "\n".join(answer_lines).strip(), actions


def _hole_lists(state: dict) -> tuple[list[float], list[float]]:
    openings: list[float] = []
    defects: list[float] = []
    for item in state.get("hole_info") or []:
        if not isinstance(item, dict):
            continue
        try:
            diameter = float(item.get("diameter", 0.0))
        except (TypeError, ValueError):
            continue
        if item.get("kind") == "opening":
            openings.append(diameter)
        elif item.get("kind") == "defect":
            defects.append(diameter)
    return openings, defects


def _fmt_mm(values: list[float]) -> str:
    return ", ".join(f"{v:.1f}" for v in sorted(values, reverse=True))


def _auto_repair_with(limit: float) -> AISuggestion:
    limit = max(0.1, round(float(limit), 1))
    return AISuggestion(
        action="auto_repair",
        label=f"Auto Repair (holes ≤ {limit:g} mm)",
        params={"hole_size": limit},
    )


def safe_defect_limit(state: dict) -> float | None:
    openings, defects = _hole_lists(state)
    if not defects:
        return None
    limit = max(defects) * 1.15
    if openings:
        limit = min(limit, min(openings) - 0.1)
    return max(0.1, round(limit, 1))


def sanitize_action(
    suggestion: AISuggestion | None, state: dict
) -> tuple[AISuggestion | None, str | None]:
    if suggestion is None:
        return None, None
    openings, defects = _hole_lists(state)
    action = suggestion.action
    if action in ("fill_holes", "close_ends", "make_wall_all"):
        boundary = state.get("boundary_edges")
        if boundary is None:
            boundary = 0 if state.get("watertight") else 1
        boundary = int(boundary or 0)
        holes = int(state.get("hole_count", 0) or 0)
        if action == "fill_holes":
            if boundary <= 0 and holes <= 0:
                return None, "skipped Fill Holes: the model has no holes"
            params = dict(suggestion.params)
            notes: list[str] = []
            trim = params.get("trim_mm")
            if trim is not None and float(trim) > 1.0:
                params["trim_mm"] = 1.0
                notes.append("limited Fill Holes trim to 1 mm")
            if openings:
                safe = max(0.1, round(min(openings) - 0.1, 1))
                max_mm = float(params.get("max_mm", 0.0) or 0.0)
                if max_mm <= 0 or max_mm > safe:
                    params["max_mm"] = safe
                    notes.append(
                        f"limited Fill Holes to holes ≤ {safe:g} mm to keep the "
                        f"real opening(s) {_fmt_mm(openings)} mm open"
                    )
            if notes:
                return (
                    AISuggestion(suggestion.action, suggestion.label, params),
                    "; ".join(notes),
                )
            return suggestion, None
        if action == "close_ends":
            if boundary <= 0 and holes <= 0:
                return None, "skipped Close Ends: the model has no open boundary"
            return suggestion, None
        if boundary <= 0:
            return None, (
                "skipped Make Wall (whole model): the model is already closed; "
                "Make Wall needs an open surface"
            )
        return suggestion, None
    if action in SELECTION_ACTIONS:
        selected = int(state.get("selected_faces", 0) or 0)
        if selected <= 0:
            return None, f"skipped {suggestion.label}: no faces are selected"
        sel_holes = [
            h for h in (state.get("selected_holes") or []) if isinstance(h, dict)
        ]
        if action == "fill_hole":
            bad = [h for h in sel_holes if h.get("kind") == "opening"]
            if bad:
                desc = ", ".join(
                    f"#{int(h.get('index', 0))} "
                    f"{float(h.get('diameter', 0.0)):.1f} mm"
                    for h in bad
                )
                return None, (
                    "skipped Fill Selected Hole: the selection includes real "
                    f"opening(s) {desc} — keep open"
                )
            if not sel_holes:
                return None, (
                    "skipped Fill Selected Hole: the selection does not touch "
                    "a hole boundary"
                )
            trim = suggestion.params.get("trim_mm")
            if trim is not None and float(trim) > 1.0:
                params = dict(suggestion.params)
                params["trim_mm"] = 1.0
                return (
                    AISuggestion(suggestion.action, suggestion.label, params),
                    "limited Fill Selected Hole trim to 1 mm (rim trim is a small "
                    "edge cleanup, not the hole diameter)",
                )
        elif action == "close_end" and not sel_holes:
            return None, (
                "skipped Close Selected End: the selection does not touch an "
                "open boundary"
            )
        return suggestion, None
    if action in ("grow_selection", "shrink_selection"):
        if int(state.get("selected_faces", 0) or 0) <= 0:
            return None, f"skipped {suggestion.label}: no faces are selected"
        return suggestion, None
    if action == "select_clear":
        if int(state.get("selected_faces", 0) or 0) <= 0:
            return None, "skipped Clear Selection: nothing is selected"
        return suggestion, None
    if action == "select_defects":
        if not defects:
            return None, "skipped Select Defect Holes: no defect holes"
        return suggestion, None
    if action == "select_holes":
        if not openings and not defects:
            return None, "skipped Select All Holes: no holes"
        return suggestion, None
    if action == "select_boundary":
        boundary = int(state.get("boundary_edges", 0) or 0)
        holes = int(state.get("hole_count", 0) or 0)
        if boundary == 0 and holes == 0:
            return None, "skipped Select Open Boundary: the model has no open boundary"
        return suggestion, None
    if action == "select_rough":
        if "rough_faces" in state and int(state.get("rough_faces") or 0) <= 0:
            return None, "skipped Select Rough Scan: no noisy faces found"
        return suggestion, None
    if action == "select_spikes":
        if int(state.get("spikes", 0) or 0) <= 0:
            return None, "skipped Select Spikes: no spikes found"
        return suggestion, None
    if action == "select_selfint":
        if int(state.get("self_intersections", 0) or 0) <= 0:
            return None, "skipped Select Self-intersections: none found"
        return suggestion, None
    if action == "select_nonmanifold":
        nm_edges = int(state.get("non_manifold_edges", 0) or 0)
        nm_verts = int(state.get("non_manifold_vertices", 0) or 0)
        if nm_edges <= 0 and nm_verts <= 0:
            return None, "skipped Select Non-manifold: none found"
        return suggestion, None
    if action == "select_shell":
        shells = int(state.get("shells", 1) or 1)
        which = str(suggestion.params.get("which", "largest")).lower()
        if which in ("others", "smallest") and shells < 2:
            return None, "skipped Select Shell: the model has only one shell"
        if which == "index":
            try:
                index = int(suggestion.params.get("index", 0))
            except (TypeError, ValueError):
                index = 0
            if index < 1 or index > shells:
                return None, f"skipped Select Shell: no shell #{index}"
        return suggestion, None
    if action == "select_facing":
        direction = str(suggestion.params.get("direction", "front")).lower()
        allowed = {
            "front",
            "back",
            "top",
            "bottom",
            "left",
            "right",
            "up",
            "down",
            "+x",
            "-x",
            "+y",
            "-y",
            "+z",
            "-z",
        }
        if direction not in allowed:
            return None, f"skipped Select Facing Side: unknown direction {direction}"
        return suggestion, None
    if action == "select_hole":
        try:
            index = int(suggestion.params.get("index", 0))
        except (TypeError, ValueError):
            index = 0
        count = int(
            state.get("hole_count")
            or len(state.get("hole_info") or [])
            or 0
        )
        if index < 1 or index > count:
            if index < 1:
                return None, "skipped Select Hole: index is missing"
            return None, f"skipped Select Hole: no hole #{index}"
        return suggestion, None
    if action == "remove_spikes":
        if int(state.get("spikes", 0) or 0) <= 0:
            return None, "skipped Remove Spikes: no spikes found"
        return suggestion, None
    if action == "meshfix":
        if openings:
            return None, (
                "skipped Fix with MeshFix: it closes holes, including real "
                f"opening(s) {_fmt_mm(openings)} mm — keep open"
            )
        if (
            state.get("watertight")
            and int(state.get("self_intersections", 0) or 0) <= 0
            and int(state.get("non_manifold_edges", 0) or 0) <= 0
            and int(state.get("non_manifold_vertices", 0) or 0) <= 0
        ):
            return None, (
                "skipped Fix with MeshFix: the mesh has no self-intersections "
                "or non-manifold topology"
            )
        return suggestion, None
    if action == "plane_cut":
        axis = str(suggestion.params.get("axis", "z")).lower()
        if axis not in ("x", "y", "z"):
            return None, "skipped Cut by Plane: axis must be x, y or z"
        keep = str(suggestion.params.get("keep", "below")).lower()
        if keep not in ("below", "above"):
            return None, "skipped Cut by Plane: keep must be below or above"
        raw_at = suggestion.params.get("at")
        bmin = state.get("bbox_min")
        bmax = state.get("bbox_max")
        if raw_at is not None and bmin is not None and bmax is not None:
            idx = {"x": 0, "y": 1, "z": 2}[axis]
            lo = float(bmin[idx])
            hi = float(bmax[idx])
            at = float(raw_at)
            if not (lo < at < hi):
                return None, (
                    f"skipped Cut by Plane: {axis}={at:g} mm does not cross the "
                    f"model ({axis} spans {lo:.1f}..{hi:.1f} mm)"
                )
        return suggestion, None
    if action == "fill_defects":
        limit = safe_defect_limit(state)
        if limit is None:
            return None, (
                "skipped Fill Defects: no defect holes to fill "
                "(real openings stay open)"
            )
        return _auto_repair_with(limit), None
    if action == "poisson":
        if openings:
            return None, (
                "skipped Reconstruct Surface: it would close real opening(s) "
                f"{_fmt_mm(openings)} mm"
            )
        return suggestion, None
    if action == "auto_repair" and openings:
        safe = max(0.1, round(min(openings) - 0.1, 1))
        limit = suggestion.params.get("hole_size")
        if limit is None:
            try:
                limit = float((state.get("settings") or {}).get("hole_size", 3.0))
            except (TypeError, ValueError):
                limit = 3.0
        if limit > safe:
            return _auto_repair_with(safe), (
                f"limited Auto Repair to holes ≤ {safe:g} mm to keep the real "
                f"opening(s) {_fmt_mm(openings)} mm open"
            )
    return suggestion, None


def safe_plan(state: dict) -> list[AISuggestion]:
    if not state.get("loaded"):
        return []
    if int(state.get("selected_faces", 0) or 0) > 0:
        sel_holes = [
            h for h in (state.get("selected_holes") or []) if isinstance(h, dict)
        ]
        if sel_holes and not any(h.get("kind") == "opening" for h in sel_holes):
            return [AISuggestion("fill_hole", ACTIONS["fill_hole"], {})]
        return []
    openings, _ = _hole_lists(state)
    if (
        int(state.get("self_intersections", 0) or 0) > 0
        or int(state.get("non_manifold_vertices", 0) or 0) > 0
    ) and not openings:
        return [AISuggestion("meshfix", ACTIONS["meshfix"], {})]
    limit = safe_defect_limit(state)
    if limit is not None:
        return [_auto_repair_with(limit)]
    if not state.get("watertight") and not openings:
        return [AISuggestion("auto_repair", "Auto Repair", {})]
    return []


def split_suggestion(text: str) -> tuple[str, AISuggestion | None]:
    answer_lines: list[str] = []
    suggestion: AISuggestion | None = None
    for line in str(text).splitlines():
        match = _SUGGEST_RE.match(line)
        if not match:
            answer_lines.append(line)
            continue
        suggestion = _parse_suggestion(match.group(1))
    answer = "\n".join(answer_lines).strip()
    return answer, suggestion


_PARAM_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "auto_repair": {"hole_size": (0.1, 1000.0)},
    "fill_hole": {
        "trim_mm": (0.0, 100.0),
        "smooth_edge": (0.0, 1.0),
        "fair": (0.0, 1.0),
    },
    "close_end": {"length": (0.0, 1000.0), "smooth_edge": (0.0, 1.0)},
    "make_wall": {"thickness": (0.1, 1000.0)},
    "fill_holes": {
        "max_mm": (0.0, 1000.0),
        "trim_mm": (0.0, 100.0),
        "smooth_edge": (0.0, 1.0),
        "fair": (0.0, 1.0),
    },
    "close_ends": {"length": (0.0, 1000.0), "smooth_edge": (0.0, 1.0)},
    "make_wall_all": {"thickness": (0.1, 1000.0)},
    "smooth_selected": {"steps": (1.0, 100.0)},
    "select_hole": {"index": (1.0, 100000.0)},
    "select_sharp": {"angle": (1.0, 90.0)},
    "select_planar": {"angle": (1.0, 45.0), "largest": (0.0, 1.0)},
    "select_facing": {"angle": (1.0, 90.0)},
    "select_outer": {"depth": (0.01, 1000.0)},
    "select_inner": {"depth": (0.01, 1000.0)},
    "select_rough": {"angle": (1.0, 90.0)},
    "select_shell": {"index": (1.0, 100000.0)},
    "grow_selection": {"rings": (1.0, 50.0)},
    "shrink_selection": {"rings": (1.0, 50.0)},
    "plane_cut": {"at": (-100000.0, 100000.0)},
    "remesh": {"target_mm": (0.05, 100.0)},
    "meshfix": {"join": (0.0, 1.0), "drop_small": (0.0, 1.0)},
}
_STRING_PARAMS: dict[str, dict[str, set[str]]] = {
    "make_wall": {"direction": {"outward", "inward", "both"}},
    "make_wall_all": {"direction": {"outward", "inward", "both"}},
    "select_facing": {
        "direction": {
            "front",
            "back",
            "top",
            "bottom",
            "left",
            "right",
            "up",
            "down",
            "+x",
            "-x",
            "+y",
            "-y",
            "+z",
            "-z",
        }
    },
    "select_shell": {"which": {"largest", "others", "smallest", "index"}},
    "plane_cut": {
        "axis": {"x", "y", "z"},
        "keep": {"below", "above"},
    },
}


def _parse_suggestion(body: str) -> AISuggestion | None:
    tokens = body.replace(",", " ").split()
    if not tokens:
        return None
    action = tokens[0].strip("*_`.:;").lower()
    action = _ACTION_ALIASES.get(action, action)
    if action not in ACTIONS:
        return None
    params: dict[str, float | str] = {}
    ranges = _PARAM_RANGES.get(action, {})
    string_rules = _STRING_PARAMS.get(action, {})
    for token in tokens[1:]:
        key, sep, value = token.partition("=")
        if not sep:
            continue
        key = key.strip().lower()
        raw = value.strip().strip("`\"'")
        if key in string_rules:
            val = raw.lower()
            if val in string_rules[key]:
                params[key] = val
            continue
        if key not in ranges:
            continue
        try:
            number = float(raw)
        except ValueError:
            continue
        lo, hi = ranges[key]
        if lo <= number <= hi:
            params[key] = number
    if action == "select_shell" and "index" in params and "which" not in params:
        params["which"] = "index"
    label = ACTIONS[action]
    if action == "select_hole" and "index" in params:
        label += f" #{int(params['index'])}"
    if action == "auto_repair" and "hole_size" in params:
        label += f" (holes ≤ {params['hole_size']:g} mm)"
    if action in ("make_wall", "make_wall_all"):
        parts = []
        if "thickness" in params:
            parts.append(f"{params['thickness']:g} mm")
        if "direction" in params:
            parts.append(str(params["direction"]))
        if parts:
            label += " (" + ", ".join(parts) + ")"
    if action == "smooth_selected" and "steps" in params:
        label += f" ({int(params['steps'])} steps)"
    if action in ("fill_hole", "fill_holes") and params.get("fair"):
        label += " (fair)"
    if action == "fill_holes" and params.get("max_mm"):
        label += f" (holes ≤ {params['max_mm']:g} mm)"
    if action == "close_ends" and params.get("length"):
        label += f" (length {params['length']:g} mm)"
    if action == "select_sharp" and "angle" in params:
        label += f" ({params['angle']:g}°)"
    if action == "select_planar":
        parts = []
        if params.get("largest"):
            parts.append("largest")
        if "angle" in params:
            parts.append(f"{params['angle']:g}°")
        if parts:
            label += " (" + ", ".join(parts) + ")"
    if action == "select_facing":
        parts = []
        if "direction" in params:
            parts.append(str(params["direction"]))
        if "angle" in params:
            parts.append(f"{params['angle']:g}°")
        if parts:
            label += " (" + ", ".join(parts) + ")"
    if action in ("select_outer", "select_inner") and "depth" in params:
        label += f" (depth {params['depth']:g} mm)"
    if action == "select_rough" and "angle" in params:
        label += f" ({params['angle']:g}°)"
    if action == "select_shell":
        if params.get("which") == "index" and "index" in params:
            label += f" #{int(params['index'])}"
        elif "which" in params:
            label += f" ({params['which']})"
    if action in ("grow_selection", "shrink_selection") and "rings" in params:
        label += f" ({int(params['rings'])})"
    if action == "plane_cut":
        parts = []
        if "axis" in params:
            parts.append(str(params["axis"]))
        if "at" in params:
            parts.append(f"{params['at']:g} mm")
        if "keep" in params:
            parts.append(str(params["keep"]))
        if parts:
            label += " (" + ", ".join(parts) + ")"
    if action == "remesh" and "target_mm" in params:
        label += f" (edge {params['target_mm']:g} mm)"
    return AISuggestion(action=action, label=label, params=params)
