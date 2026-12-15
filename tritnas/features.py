"""Independent feature ABI; original Unicode bytes remain distinct.
B27 alphabet follows RC3; this is not a B27N codec.
"""
import hashlib
import unicodedata
import numpy as np

ALPHABET = "abcdefghijklmnopqrstuvwxyz "
FEATURE_DIM = 256 + 27
ABI = "TNAS-FEATURE-v1"

def base27_ids(cvss):
    if any(c not in ALPHABET for c in cvss):
        raise ValueError("unsupported CVSS character; no silent stripping")
    return [ALPHABET.index(c) for c in cvss]

def features(text, cvss=None):
    raw = text.encode("utf-8")
    norm = unicodedata.normalize("NFC", text).encode("utf-8")
    a = np.zeros(FEATURE_DIM, np.float32)
    for i in norm:
        a[i] += 1
    a[:256] /= max(1, len(norm))
    if cvss is not None:
        ids = base27_ids(cvss)
        for i in ids:
            a[256+i] += 1
        a[256:] /= max(1, len(ids))
    return a, {"source":text, "source_sha256":hashlib.sha256(raw).hexdigest(),
               "cvss":cvss, "feature_abi":ABI}
