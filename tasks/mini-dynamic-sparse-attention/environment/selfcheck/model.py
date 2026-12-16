"""Integer trace conversion and an independent selection oracle."""


def scores_from_qk(q, keys):
    scores = []
    for key in keys:
        total = sum(a * b for a, b in zip(q, key, strict=True))
        scaled = (abs(total) // 16) * (-1 if total < 0 else 1)
        scores.append(max(-32768, min(32767, scaled)))
    return scores


def select(scores, indices, k):
    """Largest scores, earlier input on ties, then compact in input order."""
    ranks = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return [indices[i] for i in sorted(ranks)]


def mix32(x):
    x &= 0xffffffff
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)
