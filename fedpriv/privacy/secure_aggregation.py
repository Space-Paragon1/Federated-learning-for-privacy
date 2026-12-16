"""Secure aggregation with dropout recovery (Bonawitz et al., CCS 2017).

The server learns the *sum* of the surviving schools' updates and nothing
else about any individual update, as long as fewer than ``t`` parties collude
(honest-but-curious model). This is a faithful single-process simulation of the
protocol's cryptography; only the network transport is simulated.

Round 0, AdvertiseKeys
    Each school u makes an X25519 key pair (s_u^SK, s_u^PK) and publishes s_u^PK.
Round 1, ShareKeys
    u draws a self-mask seed b_u and Shamir-shares both b_u and s_u^SK, t-of-n,
    with every other school. (In the real protocol the shares travel encrypted
    under a second key pair; here they go straight into each recipient's inbox.)
Round 2, MaskedInputCollection
    u encodes its update x_u in fixed point over ℤ/2^k and uploads

        y_u = x_u + PRG(b_u) + Σ_{v>u} PRG(s_uv) − Σ_{v<u} PRG(s_uv)   (mod 2^k)

    where s_uv = HKDF(DH(s_u^SK, s_v^PK)) = s_vu. Schools may drop out here.
Round 3, Unmasking
    For every survivor u, the others reveal their share of b_u; for every
    dropped school v, they reveal their share of s_v^SK. Nobody ever reveals
    both kinds of share for the same school, so no single update is exposed.
    The server rebuilds the seeds, strips the masks and decodes Σ x_u.

The pairwise masks cancel in the sum, and the self-masks stop the server from
learning a dropped school's update if its masked input arrives late.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

# Shamir sharing works over GF(p) with the Mersenne prime 2^521 − 1, wide enough
# to hold a 32-byte secret as a single field element.
PRIME = (1 << 521) - 1


class SecAggAbort(RuntimeError):
    """Raised when fewer than ``t`` schools survive, so the round must be discarded."""


# --------------------------------------------------------------------------- primitives

def prg(seed: bytes, n: int, bits: int = 64) -> np.ndarray:
    """Expand a 32-byte seed into ``n`` uniform words with ChaCha20 (fixed zero nonce)."""
    dtype = np.uint64 if bits == 64 else np.uint32
    nbytes = n * (bits // 8)
    enc = Cipher(algorithms.ChaCha20(seed, b"\x00" * 16), mode=None).encryptor()
    return np.frombuffer(enc.update(b"\x00" * nbytes), dtype=dtype).copy()


def agree(sk: X25519PrivateKey, pk: X25519PublicKey) -> bytes:
    shared = sk.exchange(pk)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=b"fedpriv-secagg-pairwise-mask").derive(shared)


def shamir_share(secret: bytes, t: int, xs: list[int]) -> dict[int, int]:
    """Split ``secret`` into shares at evaluation points ``xs``; any ``t`` rebuild it."""
    coeffs = [int.from_bytes(secret, "big")] + [secrets.randbelow(PRIME) for _ in range(t - 1)]
    out = {}
    for x in xs:
        acc = 0
        for c in reversed(coeffs):       # Horner
            acc = (acc * x + c) % PRIME
        out[x] = acc
    return out


def shamir_reconstruct(shares: dict[int, int], t: int, length: int = 32) -> bytes:
    """Lagrange interpolation at 0 from any ``t`` shares."""
    if len(shares) < t:
        raise SecAggAbort(f"need {t} shares, have {len(shares)}")
    pts = list(shares.items())[:t]
    secret = 0
    for i, (xi, yi) in enumerate(pts):
        num, den = 1, 1
        for j, (xj, _) in enumerate(pts):
            if i != j:
                num = num * (-xj) % PRIME
                den = den * (xi - xj) % PRIME
        secret = (secret + yi * num * pow(den, -1, PRIME)) % PRIME
    return secret.to_bytes(length, "big")


# --------------------------------------------------------------------------- fixed point

@dataclass(frozen=True)
class FixedPoint:
    """Two's-complement fixed point in ℤ/2^bits with ``frac_bits`` fractional bits."""

    bits: int = 64
    frac_bits: int = 24

    @property
    def dtype(self):
        return np.uint64 if self.bits == 64 else np.uint32

    @property
    def max_abs(self) -> float:
        return 2.0 ** (self.bits - 1 - self.frac_bits)

    def encode(self, x: np.ndarray) -> np.ndarray:
        if np.any(np.abs(x) >= self.max_abs):
            raise OverflowError(f"value outside ±{self.max_abs:g}; lower frac_bits")
        q = np.round(np.asarray(x, dtype=float) * 2.0 ** self.frac_bits).astype(np.int64)
        return q.astype(self.dtype)          # negative ints wrap to the top of the ring

    def decode(self, v: np.ndarray) -> np.ndarray:
        signed = v.astype(np.int64) if self.bits == 64 else v.astype(np.int32)
        return signed.astype(float) / 2.0 ** self.frac_bits


# --------------------------------------------------------------------------- protocol

def _raw(sk: X25519PrivateKey) -> bytes:
    return sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


@dataclass
class _Party:
    pid: str
    x: int                            # Shamir evaluation point (1-based)
    sk: X25519PrivateKey
    pk: X25519PublicKey
    b: bytes                          # self-mask seed
    inbox_b: dict[str, int] = field(default_factory=dict)   # shares of others' b
    inbox_s: dict[str, int] = field(default_factory=dict)   # shares of others' s^SK


@dataclass
class SecAggTranscript:
    n_selected: int
    n_survivors: int
    threshold: int
    dropped: list[str]
    masked_inputs: dict[str, np.ndarray]   # exactly what the server received
    bytes_up: int                          # per-round client→server traffic


class SecureAggregator:
    """Runs one round of the protocol over in-memory parties."""

    def __init__(self, fp: FixedPoint | None = None, threshold_frac: float = 0.5):
        self.fp = fp or FixedPoint()
        self.threshold_frac = threshold_frac

    def threshold(self, n: int) -> int:
        return max(2, int(np.floor(self.threshold_frac * n)) + 1)

    def aggregate(self, updates: dict[str, np.ndarray],
                  drop_after_sharing: set[str] = frozenset()) -> tuple[np.ndarray, SecAggTranscript]:
        """Return Σ updates over schools that did not drop, plus the server's view."""
        ids = sorted(updates)
        n, dim = len(ids), len(next(iter(updates.values())))
        t = self.threshold(n)
        if n - len(drop_after_sharing & set(ids)) < t:
            raise SecAggAbort(f"{n - len(drop_after_sharing)} survivors < threshold {t}")

        # Round 0 + 1: keys and shares.
        parties = {}
        for i, pid in enumerate(ids, start=1):
            sk = X25519PrivateKey.generate()
            parties[pid] = _Party(pid, i, sk, sk.public_key(), secrets.token_bytes(32))
        xs = [p.x for p in parties.values()]
        for u in parties.values():
            b_shares = shamir_share(u.b, t, xs)
            s_shares = shamir_share(_raw(u.sk), t, xs)
            for v in parties.values():
                v.inbox_b[u.pid] = b_shares[v.x]
                v.inbox_s[u.pid] = s_shares[v.x]

        # Round 2: masked inputs from survivors.
        survivors = [pid for pid in ids if pid not in drop_after_sharing]
        masked = {}
        for pid in survivors:
            u = parties[pid]
            y = self.fp.encode(updates[pid]) + prg(u.b, dim, self.fp.bits)
            for v in parties.values():
                if v.pid == pid:
                    continue
                m = prg(agree(u.sk, v.pk), dim, self.fp.bits)
                y = y + m if pid < v.pid else y - m
            masked[pid] = y

        # Round 3: unmask. Survivors reveal b-shares of survivors, s-shares of dropouts.
        total = np.zeros(dim, dtype=self.fp.dtype)
        for y in masked.values():
            total = total + y
        dropped = [pid for pid in ids if pid not in masked]
        for pid in survivors:
            b = shamir_reconstruct({parties[h].x: parties[h].inbox_b[pid] for h in survivors}, t)
            total = total - prg(b, dim, self.fp.bits)
        for pid in dropped:
            raw = shamir_reconstruct({parties[h].x: parties[h].inbox_s[pid] for h in survivors}, t)
            sk_v = X25519PrivateKey.from_private_bytes(raw)
            for h in survivors:
                m = prg(agree(sk_v, parties[h].pk), dim, self.fp.bits)
                # survivor h added +m if h < v, −m otherwise; undo it.
                total = total - m if h < pid else total + m

        word = self.fp.bits // 8
        bytes_up = len(masked) * dim * word + n * (32 + 2 * (n - 1) * 66)  # inputs + keys/shares
        transcript = SecAggTranscript(n, len(survivors), t, dropped, masked, bytes_up)
        return self.fp.decode(total), transcript


def public_key_bytes(pk: X25519PublicKey) -> bytes:
    return pk.public_bytes(Encoding.Raw, PublicFormat.Raw)
