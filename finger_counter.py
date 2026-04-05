"""Count raised fingers from MediaPipe normalized landmarks.

Improvements over the original:
  - Tilt normalization   : landmarks are rotated so wrist→middle-MCP is the
                           vertical axis before any comparison is made.
  - MCP-based y-guard    : uses the knuckle (MCP, 3 below tip) instead of PIP
                           for a wider extended/curled margin.
  - Angle-based detection: primary signal is the PIP joint angle; a finger is
                           extended when that angle exceeds _STRAIGHT_DEG.
  - Presence filtering   : low-confidence landmarks are treated as 'not visible'
                           and the finger is conservatively counted as down.
"""
import math

_TIP_IDS = (4, 8, 12, 16, 20)
_STRAIGHT_DEG = 155.0   # PIP joint angle above this → finger extended
_MIN_PRESENCE = 0.5     # landmark presence score below this → skip finger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _angle_deg(a, b, c) -> float:
    """Angle in degrees at joint *b* in the chain a → b → c."""
    ax, ay = a.x - b.x, a.y - b.y
    cx, cy = c.x - b.x, c.y - b.y
    dot = ax * cx + ay * cy
    mag = math.hypot(ax, ay) * math.hypot(cx, cy)
    if mag < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / mag))))


class _P:
    """Lightweight landmark copy used for tilt-corrected coordinates."""
    __slots__ = ("x", "y", "z", "presence")

    def __init__(self, x: float, y: float, z: float = 0.0, presence: float = 1.0):
        self.x = x
        self.y = y
        self.z = z
        self.presence = presence


def _tilt_corrected(lm) -> list:
    """Return a rotated copy of *lm* so that the wrist→middle-MCP vector
    points straight up (−y in image space).  This makes y-comparisons
    reliable regardless of how the hand is tilted.
    """
    wx, wy = lm[0].x, lm[0].y
    dx, dy = lm[9].x - wx, lm[9].y - wy   # wrist → middle MCP
    theta = math.atan2(dx, -dy)            # angle from the "up" direction
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    result: list[_P] = []
    for p in lm:
        rx, ry = p.x - wx, p.y - wy
        nx = rx * cos_t + ry * sin_t + wx
        ny = -rx * sin_t + ry * cos_t + wy
        result.append(_P(nx, ny, p.z, getattr(p, "presence", 1.0)))
    return result


def _pres(lm_point) -> float:
    """Return landmark presence score, defaulting to 1.0 when absent or None."""
    v = getattr(lm_point, "presence", None)
    return float(v) if v is not None else 1.0


def _present(lm, *indices) -> bool:
    """True if every landmark in *indices* meets the minimum presence score."""
    return all(_pres(lm[i]) >= _MIN_PRESENCE for i in indices)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def count_raised(hand: dict) -> int:
    """Return how many fingers are up (0–5).

    *hand* must be a dict from HandDetector.find_hands with key ``norm_lm``
    (21 MediaPipe NormalizedLandmarks with .x, .y, .z and .presence).
    """
    lm = hand["norm_lm"]
    nlm = _tilt_corrected(lm)   # tilt-corrected copy for y / x comparisons

    fingers: list[int] = []

    # ── Thumb ────────────────────────────────────────────────────────────────
    # Presence guard on the four thumb joints + neighbour knuckles
    if not _present(lm, 2, 3, 4, 5, 17):
        fingers.append(0)
    else:
        # Determine which side the thumb is on from tilt-corrected landmarks:
        # if index MCP (5) is left of pinky MCP (17) → thumb extends leftward
        if nlm[5].x < nlm[17].x:
            fingers.append(1 if nlm[4].x < nlm[3].x else 0)
        else:
            fingers.append(1 if nlm[4].x > nlm[3].x else 0)

    # ── Index – Pinky ────────────────────────────────────────────────────────
    for i in range(1, 5):
        tip = _TIP_IDS[i]   # 8, 12, 16, 20
        dip = tip - 1
        pip = tip - 2
        mcp = tip - 3

        # Presence guard (improvement 5)
        if not _present(lm, tip, dip, pip, mcp):
            fingers.append(0)
            continue

        # Angle at PIP joint between MCP → PIP → DIP (improvement 4)
        ang = _angle_deg(lm[mcp], lm[pip], lm[dip])

        # y-guard: tip must be above MCP in tilt-corrected space (improvements 2 + 3)
        y_up = nlm[tip].y < nlm[mcp].y

        fingers.append(1 if ang > _STRAIGHT_DEG and y_up else 0)

    return sum(fingers)
