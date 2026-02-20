"""
Resolve MediaPipe `solutions` (face_detection, face_mesh, etc.) across versions.

mediapipe 0.10.22–0.10.30: still had mp.solutions.
mediapipe 0.10.31+: legacy `mediapipe.solutions` was removed; use pin: mediapipe<=0.10.21
  or migrate to mediapipe.tasks (larger change).

This module tries `from mediapipe import solutions` then falls back to `mp.solutions`.
"""
from __future__ import annotations

from typing import Any, Optional

mp = None  # type: ignore
mp_solutions: Optional[Any] = None

try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None

if mp is not None:
    try:
        from mediapipe import solutions as mp_solutions  # type: ignore
    except Exception:
        mp_solutions = getattr(mp, "solutions", None)

SOLUTIONS_AVAILABLE = mp_solutions is not None
