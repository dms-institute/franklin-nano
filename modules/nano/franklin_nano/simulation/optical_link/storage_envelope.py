"""Conservative all-lifetime bounds for the two-site delayed photon channel.

Use integer interval endpoints throughout the proof. Units are per write.
The caps assume 2,000 centers at either site, a bounded rest dose
and a nonnegative event contrast at most 0.518 in every write bin.
"""

from functools import lru_cache
from math import isqrt

S = 10**20
CENTERS = 2000
MAX_PUMP = 72 * S // 100
PEAK = 1518 * S // 1000
TAIL = 24 * S


def _up(n, d=S):
    return -(-n // d)


@lru_cache(maxsize=16384)
def _survival(x):
    """Outward-rounded exp(-x/S) in units of S, for 0 <= x/S <= 128."""
    if not 0 <= x <= 128 * S:
        raise ValueError("Exponent out of supported range")
    # Taylor series at x/256. Odd partial sum is a lower bound, even an upper.
    lo = hi = term_lo = term_hi = S
    for k in range(1, 19):
        term_lo = term_lo * x // (256 * k * S)
        term_hi = _up(term_hi * x, 256 * k * S)
        if k % 2:
            lo -= term_hi
            hi -= term_lo
        else:
            if k < 18:
                lo += term_lo
            hi += term_hi
    for _ in range(8):
        lo = lo * lo // S
        hi = min(S, _up(hi * hi))
    return lo, hi


def _fill(a, h):
    """Empty-center excitation probability for constant pump and decay."""
    if not a:
        return 0, 0
    lo, hi = _survival(a + h)
    return a * (S - hi) // (a + h), _up(a * (S - lo), a + h)


def _root_distance(base, delta):
    """Upper bound on (sqrt(base+delta) - sqrt(base)) squared."""
    if not delta:
        return 0
    diff = isqrt((base + delta) * S) + 1 - isqrt(base * S)
    return _up(diff * diff)


def _power_down(value, n):
    result = S
    while n:
        if n & 1:
            result = result * value // S
        value = value * value // S
        n //= 2
    return result


def _accuracy(h2):
    # Squared product affinity for two sets of independent centers.
    lower = _power_down(max(0, S - h2), 4 * CENTERS)
    return min(S, _up(S + isqrt((S - lower) * S) + 1, 2))


def box_upper(a0, a1, h0, h1, efficiency, gate_ratio, *, shaped=False):
    """Inputs and output are fixed-point integers in units of S.

    For either site q is the late detection probability when the first
    input rests. The event probability is q+d. Let b be the delayed
    detection probability per occupied center, r survival across the gap.
    q >= b*r*u and d <= b*r*x. The complementary mass is at least 1-b.
    """
    if not (
        all(type(v) is int for v in (a0, a1, h0, h1, efficiency, gate_ratio))
        and type(shaped) is bool
        and 0 <= a0 <= a1 <= MAX_PUMP
        and 0 <= h0 <= h1 <= TAIL
        and 0 <= efficiency <= S
        and 0 < gate_ratio <= 5 * S
    ):
        raise ValueError("Outside optical envelope")
    peak = _up(PEAK * a1)
    b = _up(efficiency * (S - _survival(_up(gate_ratio * h1))[0]))
    if shaped:
        # Reveal the last independent decay clock of write one. Here a is
        # the integrated rest pump since that time. A pump during write
        # two overwrites memory, so also reveal whether this happened.
        # Without that overwrite the excitation still has to survive write two.
        u = _fill(a0, 0)[0]
        x = _fill(peak, 0)[1] - _fill(a1, 0)[0]
        b = _up(b * _survival(h0)[1])
    else:
        u = _fill(2 * a0, 2 * h1)[0]
        # The first-write occupancy increment increases with a and decreases
        # with h in this domain. Its decay through write two is at least a+h.
        increment = _fill(peak, h0)[1] - _fill(a1, h0)[0]
        x = _up(increment * _survival(a0 + h0)[1])
    occupied = _up(b * _root_distance(u, x))
    empty = _root_distance(S - b, _up(b * x))
    return _accuracy(_up(occupied + empty, 2))


def certify(*, efficiency_ppm, gate_us, target_ppm, write_us=800, max_boxes=200000, shaped=False):
    """Cover every admissible pump and positive lifetime, or report inconclusive.

    The requested ceiling is accepted only if every leaf and the unbounded
    tail verify. Hitting the budget never produces a partial certificate.
    """
    if (
        type(shaped) is not bool
        or any(
            type(v) is not int for v in (efficiency_ppm, gate_us, target_ppm, write_us, max_boxes)
        )
        or not 0 <= efficiency_ppm <= 1000000
        or not 500000 < target_ppm <= 1000000
        or write_us <= 0
        or not 0 < gate_us <= 5 * write_us
        or max_boxes < 1
    ):
        raise ValueError("Invalid optical certificate request")
    efficiency = efficiency_ppm * S // 1000000
    ratio = _up(gate_us * S, write_us)
    target = target_ppm * S // 1000000
    # Once h exceeds 24, a first-write difference must survive the entire
    # second write. Union bound over 2C centers, then halve for accuracy.
    tail = min(S, S // 2 + CENTERS * _survival(TAIL)[1])
    stack = [(0, MAX_PUMP, 0, TAIL)]
    boxes = leaves = 0
    highest = tail
    while stack and boxes < max_boxes:
        a0, a1, h0, h1 = stack.pop()
        boxes += 1
        bound = box_upper(a0, a1, h0, h1, efficiency, ratio, shaped=shaped)
        if bound <= target:
            highest = max(highest, bound)
            leaves += 1
            continue
        if a1 - a0 <= 1 and h1 - h0 <= 1:
            stack.append((a0, a1, h0, h1))
            break
        if h1 - h0 > a1 - a0:
            mid = (h0 + h1) // 2
            stack.extend(((a0, a1, h0, mid), (a0, a1, mid, h1)))
        else:
            mid = (a0 + a1) // 2
            stack.extend(((a0, mid, h0, h1), (mid, a1, h0, h1)))
    done = not stack and highest <= target
    return dict(
        shaped=shaped,
        certified=done,
        upper_ppm=_up(highest * 1000000) if done else None,
        target_ppm=target_ppm,
        efficiency_ppm=efficiency_ppm,
        gate_us=gate_us,
        write_us=write_us,
        boxes=boxes,
        accepted_leaves=leaves,
        unresolved=len(stack),
        tail_upper_ppm=_up(tail * 1000000),
    )
