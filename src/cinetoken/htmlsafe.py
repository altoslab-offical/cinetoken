"""Stdlib-only helpers for inlining data into generated HTML (used by mg and relay)."""

from __future__ import annotations

import json


def script_json(v) -> str:
    """JSON safe to inline in an HTML <script>: on-screen text comes from scripts and film lines, so '</script>'
    or '<!--' in it must not end the script element."""
    return (json.dumps(v).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
