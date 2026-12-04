"""Decaf style group element codec over a tiny Edwards curve.

The curve is -x^2 + y^2 = 1 + 7 x^2 y^2 over the field 313, of order
328 = 8 * 41.  The base point has order 41, so only the even subgroup is
accepted.

An element encodes to two bytes: the x coordinate with the low bit of y
folded into bit fifteen.  Decoding rebuilds the square root of y, refuses
non-canonical field elements and refuses points outside the even subgroup.

Opening an element walks five ordered stages -- parse, field, curve,
subgroup, verdict -- and the seen book is written only at the verdict.
"""

from __future__ import annotations

import hashlib

ERROR = "invalid decaf element"

P = 313
D = 7
COFACTOR = 8
ORDER = 41
GROUP_ORDER = COFACTOR * ORDER
BX = 250
BY = 271
BASE = (BX, BY)
SIGN_BIT = 15
SIGN_MASK = (1 << SIGN_BIT) - 1
ELEMENT_LEN = 2
STAGES = ["parse", "field", "curve", "subgroup", "verdict"]
IDENTITY = (0, 1)


def parameters():
    """Curve, encoding and stage constants."""
    return {
        "p": P,
        "d": D,
        "cofactor": COFACTOR,
        "order": ORDER,
        "base": BASE,
        "sign_bit": SIGN_BIT,
        "element_len": ELEMENT_LEN,
        "stages": list(STAGES),
    }


def _inverse(value):
    return pow(value % P, -1, P)


def _sqrt(value):
    """Square root modulo 313 through Tonelli and Shanks."""
    value %= P
    if value == 0:
        return 0
    if pow(value, (P - 1) // 2, P) != 1:
        raise ValueError(ERROR)
    q = P - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 10
    while pow(z, (P - 1) // 2, P) != P - 1:
        z += 1
    m = s
    c = pow(z, q, P)
    t = pow(value, q, P)
    root = pow(value, (q + 1) // 2, P)
    while t != 1:
        i = 0
        probe = t
        while probe != 1:
            probe = probe * probe % P
            i += 1
        step = pow(c, 1 << (m - i - 1), P)
        root = root * step % P
        c = step * step % P
        t = t * c % P
        m = i
    return root


def add(point_one, point_two):
    """Unified Edwards addition."""
    x1, y1 = point_one
    x2, y2 = point_two
    shared = D * x1 * x2 * y1 * y2 % P
    x3 = (x1 * y2 + y1 * x2) * _inverse(1 + shared) % P
    y3 = (y1 * y2 + x1 * x2) * _inverse(1 - shared) % P
    return (x3, y3)


def scalar_mul(scalar, point):
    """Double and add over the Edwards curve."""
    if not isinstance(scalar, int) or isinstance(scalar, bool) or scalar < 0:
        raise ValueError(ERROR)
    result = IDENTITY
    addend = point
    while scalar:
        if scalar & 1:
            result = add(result, addend)
        addend = add(addend, addend)
        scalar >>= 1
    return result


def _is_field_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < P


def _on_curve(point):
    x, y = point
    return (-x * x + y * y) % P == (1 + D * x * x * y * y) % P


def _in_group(point):
    """Membership in the order-41 subgroup.

    A point is accepted when multiplying by the subgroup order collapses it
    to the identity, while multiplying by the cofactor does not.  The second
    clause ejects the identity (and every small-order point of order 2, 4 or
    8).  Points of order 82, 164 or 328 fail the first clause because 41
    times such a point is still a nontrivial torsion point.
    """
    if not isinstance(point, tuple) or len(point) != 2:
        return False
    x, y = point
    if not _is_field_int(x) or not _is_field_int(y):
        return False
    if not _on_curve(point):
        return False
    return (
        scalar_mul(ORDER, point) == IDENTITY
        and scalar_mul(COFACTOR, point) != IDENTITY
    )


def encode_point(point):
    """Two byte element: x with the parity of y folded into bit fifteen."""
    if not _in_group(point):
        raise ValueError(ERROR)

    x, y = point
    word = x | ((y & 1) << SIGN_BIT)
    return word.to_bytes(ELEMENT_LEN, "big")


def decode_point(blob):
    """Strict decode: canonical field element, square root and parity."""
    if not isinstance(blob, (bytes, bytearray)) or len(bytes(blob)) != ELEMENT_LEN:
        raise ValueError(ERROR)
    word = int.from_bytes(bytes(blob), "big")
    sign = (word >> SIGN_BIT) & 1
    x = word & SIGN_MASK
    if x >= P:
        raise ValueError(ERROR)
    if (1 - D * x * x) % P == 0:
        raise ValueError(ERROR)
    value = (1 + x * x) * _inverse(1 - D * x * x) % P
    if value == 0:
        # y is forced to zero; a set sign bit has no matching odd root.
        if sign:
            raise ValueError(ERROR)
        return (x, 0)
    root = _sqrt(value)
    if (root & 1) != sign:
        root = (-root) % P
    return (x, root)


def from_uniform(seed):
    """Map a seed to a group element through a wide hash."""
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        raise ValueError(ERROR)
    digest = hashlib.sha512(bytes(seed)).digest()
    scalar = int.from_bytes(digest, "little") % ORDER
    point = scalar_mul(scalar or 1, BASE)
    if not _in_group(point):
        point = BASE
    return point


def equal(point_one, point_two):
    """Two elements are equal when their canonical encodings agree."""
    return encode_point(point_one) == encode_point(point_two)


def new_state():
    """Elements already opened."""
    return {"seen": [], "count": 0}


def open_element(state, blob):
    """Five ordered stages; the seen book is written only at the verdict."""
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "bad_encoding",
        "stages": ["parse"],
        "point": None,
        "digest": None,
    }
    if not isinstance(state, dict) or not isinstance(state.get("seen"), list):
        raise ValueError(ERROR)
    if not isinstance(blob, (bytes, bytearray)) or len(bytes(blob)) != ELEMENT_LEN:
        return result
    raw = bytes(blob)
    x = int.from_bytes(raw, "big") & SIGN_MASK

    result["stage"] = "field"
    result["stages"] = STAGES[:2]
    if x >= P:
        result["reason"] = "bad_field"
        return result

    result["stage"] = "curve"
    result["stages"] = STAGES[:3]
    try:
        point = decode_point(raw)
    except ValueError:
        result["reason"] = "bad_curve"
        return result

    result["stage"] = "subgroup"
    result["stages"] = STAGES[:4]
    if not _in_group(point):
        result["reason"] = "bad_subgroup"
        return result

    result["stage"] = "verdict"
    result["stages"] = list(STAGES)
    if raw in state["seen"]:
        result["reason"] = "replay_element"
        return result

    state["seen"].append(raw)
    state["count"] = state.get("count", 0) + 1
    result["state"] = "accepted"
    result["reason"] = ""
    result["point"] = point
    result["digest"] = hashlib.sha256(raw + encode_point(point)).digest()
    return result
