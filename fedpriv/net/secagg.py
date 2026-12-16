"""Secure aggregation as separate client and server halves (Bonawitz et al. 2017).

``fedpriv.privacy.secure_aggregation`` runs every party in one process. Here
each school holds only its own secrets, and everything it sends goes through
the coordinator, which relays but cannot read:

====================  ============================  ===============================
stage                 school u sends                coordinator learns
====================  ============================  ===============================
1. AdvertiseKeys      c_u^PK, s_u^PK                 public keys → set U1
2. ShareKeys          Enc_{k_uv}(u, v, b_u[v], s_u^SK[v]) for each v   ciphertexts → U2
3. MaskedInput        y_u = x_u + PRG(b_u) ± Σ_v PRG(s_uv)   masked vectors → U3
4. Unmasking          b_v[u] for v ∈ U3, s_v^SK[u] for v ∈ U2∖U3   enough to strip masks
====================  ============================  ===============================

``k_uv`` comes from a second X25519 pair (c), so the relayed shares are
authenticated-encrypted (ChaCha20-Poly1305) between schools; the round
number and both ids are bound in as associated data. A school refuses to
unmask if fewer than t schools sent masked inputs, or if asked about a school
that never shared keys with it, so a malicious coordinator cannot get both
the self-mask seed and the mask key of the same school.
"""
from __future__ import annotations

import base64
import secrets

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from fedpriv.privacy.secure_aggregation import (
    FixedPoint,
    SecAggAbort,
    _raw,
    agree,
    prg,
    public_key_bytes,
    shamir_reconstruct,
    shamir_share,
)


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def unb64(s: str) -> bytes:
    return base64.b64decode(s)


def encode_words(v: np.ndarray) -> str:
    return b64(np.ascontiguousarray(v, dtype="<u8").tobytes())


def decode_words(s: str) -> np.ndarray:
    return np.frombuffer(unb64(s), dtype="<u8").astype(np.uint64)


def _pk(s: str) -> X25519PublicKey:
    return X25519PublicKey.from_public_bytes(unb64(s))


def _enc_key(sk: X25519PrivateKey, pk: X25519PublicKey) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=b"fedpriv-secagg-share-encryption").derive(sk.exchange(pk))


def threshold(n: int, frac: float = 0.5) -> int:
    return max(2, int(np.floor(frac * n)) + 1)


class SecAggClient:
    """One school's side of one secure-aggregation round."""

    def __init__(self, cid: str, rnd: int, fp: FixedPoint | None = None):
        self.cid, self.rnd = cid, rnd
        self.fp = fp or FixedPoint()
        self.c_sk = X25519PrivateKey.generate()      # encrypts shares in transit
        self.s_sk = X25519PrivateKey.generate()      # derives pairwise masks
        self.b = secrets.token_bytes(32)             # self-mask seed
        self.peers: dict[str, dict] = {}
        self.t = 0
        self.u2: list[str] = []
        self.held_b: dict[str, int] = {}             # shares I hold of others' b
        self.held_s: dict[str, int] = {}             # shares I hold of others' s^SK

    def _aad(self, sender: str, receiver: str) -> bytes:
        return f"{self.rnd}|{sender}|{receiver}".encode()

    # stage 1
    def advertise(self) -> dict:
        return {"c_pk": b64(public_key_bytes(self.c_sk.public_key())),
                "s_pk": b64(public_key_bytes(self.s_sk.public_key()))}

    # stage 2
    def share_keys(self, peers: dict[str, dict], t: int) -> dict[str, str]:
        if self.cid not in peers or t < 2 or t > len(peers):
            raise SecAggAbort("bad peer list or threshold")
        self.peers, self.t = peers, t
        xs = [p["x"] for p in peers.values()]
        b_sh = shamir_share(self.b, t, xs)
        s_sh = shamir_share(_raw(self.s_sk), t, xs)
        me = peers[self.cid]["x"]
        self.held_b[self.cid], self.held_s[self.cid] = b_sh[me], s_sh[me]
        out = {}
        for v, p in peers.items():
            if v == self.cid:
                continue
            key = _enc_key(self.c_sk, _pk(p["c_pk"]))
            nonce = secrets.token_bytes(12)
            msg = f"{b_sh[p['x']]:x}|{s_sh[p['x']]:x}".encode()
            out[v] = b64(nonce + ChaCha20Poly1305(key).encrypt(nonce, msg,
                                                               self._aad(self.cid, v)))
        return out

    # stage 3
    def masked_input(self, x: np.ndarray, u2: list[str], inbox: dict[str, str]) -> np.ndarray:
        if self.cid not in u2 or len(u2) < self.t or not set(u2) <= set(self.peers):
            raise SecAggAbort("too few schools shared keys")
        for u in u2:
            if u == self.cid:
                continue
            blob = unb64(inbox[u])
            key = _enc_key(self.c_sk, _pk(self.peers[u]["c_pk"]))
            sb, ss = ChaCha20Poly1305(key).decrypt(blob[:12], blob[12:],
                                                   self._aad(u, self.cid)).split(b"|")
            self.held_b[u], self.held_s[u] = int(sb, 16), int(ss, 16)
        self.u2 = list(u2)
        dim = len(x)
        y = self.fp.encode(x) + prg(self.b, dim, self.fp.bits)
        for v in u2:
            if v == self.cid:
                continue
            m = prg(agree(self.s_sk, _pk(self.peers[v]["s_pk"])), dim, self.fp.bits)
            y = y + m if self.cid < v else y - m
        return y

    # stage 4
    def unmask(self, u3: list[str]) -> dict:
        u3s = set(u3)
        if len(u3s) < self.t or not u3s <= set(self.u2):
            raise SecAggAbort("refusing to unmask: too few survivors or unknown schools")
        return {"b": {u: f"{self.held_b[u]:x}" for u in u3},
                "s": {v: f"{self.held_s[v]:x}" for v in self.u2 if v not in u3s}}


class SecAggServer:
    """The coordinator's side: relays messages and finishes the sum."""

    def __init__(self, fp: FixedPoint | None = None, threshold_frac: float = 0.5):
        self.fp = fp or FixedPoint()
        self.threshold_frac = threshold_frac
        self.keys: dict[str, dict] = {}
        self.cts: dict[str, dict[str, str]] = {}
        self.masked: dict[str, np.ndarray] = {}
        self.reveals: dict[str, dict] = {}
        self.t = 0

    def peers(self) -> dict[str, dict]:
        """Freeze U1 and give every member a Shamir evaluation point."""
        ids = sorted(self.keys)
        self.t = threshold(len(ids), self.threshold_frac)
        return {c: {**self.keys[c], "x": i} for i, c in enumerate(ids, start=1)}

    def u2(self) -> list[str]:
        return sorted(self.cts)

    def inbox(self, v: str) -> dict[str, str]:
        return {u: cts[v] for u, cts in self.cts.items() if v in cts}

    def u3(self) -> list[str]:
        return sorted(self.masked)

    def bytes_up(self) -> int:
        keys = 88 * len(self.keys)
        shares = sum(len(c) for cts in self.cts.values() for c in cts.values())
        inputs = sum(v.size * 8 for v in self.masked.values())
        reveals = sum(len(s) for r in self.reveals.values() for d in r.values()
                      for s in d.values())
        return keys + shares + inputs + reveals

    def finish(self) -> np.ndarray:
        u2, u3 = self.u2(), self.u3()
        if len(u3) < self.t or len(self.reveals) < self.t:
            raise SecAggAbort(f"{len(self.reveals)} unmask responses < threshold {self.t}")
        peers = self.peers()
        dim = len(next(iter(self.masked.values())))
        total = np.zeros(dim, dtype=self.fp.dtype)
        for y in self.masked.values():
            total = total + y

        def rebuild(kind: str, who: str) -> bytes:
            shares = {peers[h]["x"]: int(r[kind][who], 16) for h, r in self.reveals.items()
                      if who in r[kind]}
            return shamir_reconstruct(shares, self.t)

        for u in u3:
            total = total - prg(rebuild("b", u), dim, self.fp.bits)
        for v in (c for c in u2 if c not in self.masked):
            sk_v = X25519PrivateKey.from_private_bytes(rebuild("s", v))
            for h in u3:
                m = prg(agree(sk_v, _pk(self.keys[h]["s_pk"])), dim, self.fp.bits)
                total = total - m if h < v else total + m
        return self.fp.decode(total)
