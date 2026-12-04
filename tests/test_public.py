"""Public smoke tests for the decaf style element codec."""

from __future__ import annotations

import hashlib

import pytest

from decaf import (
    BASE,
    COFACTOR,
    D,
    ELEMENT_LEN,
    IDENTITY,
    ORDER,
    P,
    SIGN_BIT,
    STAGES,
    add,
    decode_point,
    encode_point,
    equal,
    from_uniform,
    new_state,
    open_element,
    parameters,
    scalar_mul,
)


def test_encoding_and_canonical_form() -> None:
    assert parameters()["p"] == P == 313
    assert parameters()["order"] == ORDER == 41
    assert parameters()["cofactor"] == COFACTOR == 8
    assert parameters()["element_len"] == ELEMENT_LEN == 2
    assert SIGN_BIT == 15
    assert encode_point(BASE).hex() == "80fa"
    assert encode_point(scalar_mul(2, BASE)).hex() == "00f8"
    assert encode_point(scalar_mul(3, BASE)).hex() == "0052"
    assert encode_point(scalar_mul(40, BASE)).hex() == "803f"
    for scalar in (1, 2, 3, 5, 7, 40):
        point = scalar_mul(scalar, BASE)
        assert decode_point(encode_point(point)) == point
    with pytest.raises(ValueError):
        decode_point(b"\x01\x39")
    with pytest.raises(ValueError):
        decode_point(b"\x7f\xff")
    with pytest.raises(ValueError):
        decode_point(b"\x01")
    with pytest.raises(ValueError):
        encode_point((0, 312))


def test_group_arithmetic() -> None:
    assert scalar_mul(ORDER, BASE) == IDENTITY
    assert scalar_mul(0, BASE) == IDENTITY
    assert add(IDENTITY, BASE) == BASE and add(BASE, IDENTITY) == BASE
    assert add(BASE, scalar_mul(40, BASE)) == IDENTITY
    for left in (1, 2, 3):
        for right in (5, 7, 9):
            assert add(scalar_mul(left, BASE), scalar_mul(right, BASE)) == scalar_mul(
                (left + right) % ORDER, BASE
            )
    assert scalar_mul(2, scalar_mul(5, BASE)) == scalar_mul(10, BASE)
    assert scalar_mul(COFACTOR, BASE) != IDENTITY
    assert scalar_mul(COFACTOR, (0, 312)) == IDENTITY
    assert encode_point(scalar_mul(7, BASE)).hex() == "8067"
    assert decode_point(bytes.fromhex("8067")) == scalar_mul(7, BASE)


def test_uniform_mapping() -> None:
    first = from_uniform(b"seed-one")
    assert first == (68, 5)
    assert encode_point(first).hex() == "8044"
    assert from_uniform(b"seed-two") == scalar_mul(3, BASE)
    assert from_uniform(b"seed-one") == first
    for seed in (b"a", b"uniform", b"\x00\x01"):
        digest = hashlib.sha512(seed).digest()
        scalar = int.from_bytes(digest, "little") % ORDER
        assert from_uniform(seed) == scalar_mul(scalar or 1, BASE)
    with pytest.raises(ValueError):
        from_uniform(b"")


def test_open_element_stages() -> None:
    state = new_state()
    accepted = open_element(state, encode_point(BASE))
    assert accepted["state"] == "accepted" and accepted["stage"] == "verdict"
    assert accepted["stages"] == STAGES and accepted["point"] == BASE
    assert state["count"] == 1
    assert open_element(new_state(), b"")["stage"] == "parse"
    assert open_element(new_state(), b"\x01\x39")["stage"] == "field"
    subgroup = open_element(new_state(), b"\x00\x00")
    assert (subgroup["stage"], subgroup["reason"]) == ("subgroup", "bad_subgroup")
    assert subgroup["stages"] == STAGES[:4]
    assert parameters()["stages"] == ["parse", "field", "curve", "subgroup", "verdict"]


def test_replay_and_equality() -> None:
    assert equal(BASE, scalar_mul(1, BASE))
    assert equal(BASE, scalar_mul(ORDER + 1, BASE))
    assert not equal(BASE, scalar_mul(2, BASE))
    state = new_state()
    blob = encode_point(BASE)
    assert open_element(state, blob)["state"] == "accepted"
    replay = open_element(state, blob)
    assert (replay["stage"], replay["reason"]) == ("verdict", "replay_element")
    assert state["count"] == 1 and len(state["seen"]) == 1
    fresh = new_state()
    assert open_element(fresh, b"\x00\x00")["reason"] == "bad_subgroup"
    assert fresh["seen"] == [] and fresh["count"] == 0
    assert open_element(fresh, encode_point(scalar_mul(2, BASE)))["state"] == "accepted"