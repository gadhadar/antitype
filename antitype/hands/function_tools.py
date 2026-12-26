"""Plain function-tool versions of the computer toolset members.

Gateways such as OpenRouter speak the Anthropic Messages API but reject Anthropic's built-in
`computer_*` tool types. Tool names and inputs here match what ComputerUseWorker executes.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

_POINT = {
    "type": "array",
    "items": {"type": "integer"},
    "minItems": 2,
    "maxItems": 2,
    "description": "[x, y] in pixels of the most recent full screenshot, origin top-left.",
}
_KEYS = {"type": "string", "description": 'Key or "+"-joined combo, e.g. "Return" or "cmd+space".'}
_SECONDS = {"type": "number", "description": "Seconds, 0.1 to 5."}


def _tool(
    name: str, description: str, props: dict[str, Any] | None = None, required: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": props or {},
            "required": list(required),
        },
    }


def needs_function_tools(base_url: str) -> bool:
    host = (urlsplit(base_url).hostname or "").lower()
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def build_function_tools() -> list[dict[str, Any]]:
    at = {"coordinate": _POINT}
    tools = [
        _tool("screenshot", "Capture the current screen."),
        _tool(
            "zoom",
            "View a screen region at higher detail.",
            {
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "[x0, y0, x1, y1] in pixels of the most recent full screenshot.",
                }
            },
            ("region",),
        ),
        _tool("cursor_position", "Get the current mouse position."),
        _tool("mouse_move", "Move the mouse.", at, ("coordinate",)),
        _tool("left_click", "Left-click at a point.", at, ("coordinate",)),
        _tool("right_click", "Right-click at a point.", at, ("coordinate",)),
        _tool("middle_click", "Middle-click at a point.", at, ("coordinate",)),
        _tool("double_click", "Double-click at a point.", at, ("coordinate",)),
        _tool("triple_click", "Triple-click at a point.", at, ("coordinate",)),
        _tool("left_mouse_down", "Press and hold the left mouse button.", at),
        _tool("left_mouse_up", "Release the left mouse button.", at),
        _tool(
            "left_click_drag",
            "Drag from start_coordinate to coordinate.",
            {"start_coordinate": _POINT, "coordinate": _POINT},
            ("start_coordinate", "coordinate"),
        ),
        _tool("type", "Type text at the keyboard focus.", {"text": {"type": "string"}}, ("text",)),
        _tool(
            "key",
            "Press a key or shortcut.",
            {"text": _KEYS, "repeat": {"type": "integer", "minimum": 1}},
            ("text",),
        ),
        _tool(
            "hold_key",
            "Hold a key or shortcut.",
            {"text": _KEYS, "duration": _SECONDS},
            ("text", "duration"),
        ),
        _tool(
            "scroll",
            "Scroll at a point.",
            {
                "coordinate": _POINT,
                "scroll_direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "scroll_amount": {"type": "integer", "minimum": 1},
            },
            ("coordinate", "scroll_direction", "scroll_amount"),
        ),
        _tool("wait", "Wait for the screen to update.", {"duration": _SECONDS}, ("duration",)),
    ]
    tools[-1]["cache_control"] = {"type": "ephemeral"}
    return tools
