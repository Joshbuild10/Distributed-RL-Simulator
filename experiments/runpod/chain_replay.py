"""Discrete-event replay of a bounded-staleness RL pipeline (trainer -> broadcast -> generator -> trainer), to check
model.py's step time: max(G / k_r, U, B / k_b, (B + G + U) / (k + 2 - k_b)).

Schedule (a timed event graph, so earliest-start firing reaches the best period):
  - update j (producing version j) consumes batch j, which must be generated on version >= j - 1 - k
  - versions are broadcast only every k_b updates; the link sends one whole snapshot at a time (B)
  - the generator has k_r slots; a batch takes G; it starts once a slot is free AND the version it needs
    has arrived, and uses the newest arrived version
  - update j starts once update j - 1 is done and batch j is complete
Run: python experiments/runpod/chain_replay.py
"""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from feasibility import lag_splits                              # noqa: E402


def replay(B, G, U, k_b=1, k_r=1, k=2, n=400, cv=0.0, seed=0):
    """-> dict(period, max_lag, mean_lag). Durations are means; cv > 0 draws each instance lognormal."""
    rng = random.Random(seed)
    s2 = math.log(1 + cv * cv)
    draw = (lambda m: m * math.exp(rng.gauss(-s2 / 2, math.sqrt(s2)))) if cv > 0 else (lambda m: m)

    u_end = {0: 0.0}            # version 0 exists at t = 0 everywhere
    arrive = {0: 0.0}           # version -> time it is usable on the generator
    link_free = 0.0
    sent = [0]                  # broadcast versions, in order
    slot_free = [0.0] * k_r
    lags = []
    ptr = [0]

    def ensure_broadcast(upto):
        """Broadcast every k_b-th version up to `upto` (they exist once their update has ended)."""
        nonlocal link_free
        v = sent[-1] + k_b
        while v <= upto:
            start = max(u_end[v], link_free)
            link_free = start + draw(B)
            arrive[v] = link_free
            sent.append(v)
            v += k_b

    for j in range(1, n + 1):
        need = max(0, j - 1 - k)                          # oldest version cohort j may be generated on
        need_b = -(-need // k_b) * k_b                    # ... rounded up to a broadcast version
        # The version it needs must exist: its update ended before. (u_end has every version < j.)
        if need_b > j - 1:
            raise RuntimeError("lag budget smaller than the broadcast interval")
        ensure_broadcast(j - 1 if (j - 1) % k_b == 0 else need_b)
        s = j % k_r
        start = max(slot_free[s], arrive[need_b])
        # Newest version on the generator at `start` (>= need_b by construction).
        while ptr[0] + 1 < len(sent) and arrive[sent[ptr[0] + 1]] <= start + 1e-12:
            ptr[0] += 1
        ver = max(sent[ptr[0]], need_b)
        g = draw(G)
        ready = start + g
        slot_free[s] = ready
        u = draw(U)
        u_end[j] = max(u_end[j - 1], ready) + u
        lags.append((j - 1) - ver)
        if j % k_b == 0:
            ensure_broadcast(j)
    h = n - 840 if n > 1680 else n // 2         # 840 = lcm(1..8): whole super-periods for any k_b, k_r <= 8
    return dict(period=(u_end[n] - u_end[h]) / (n - h), max_lag=max(lags[h:]), mean_lag=sum(lags[h:]) / (n - h))


def model_period(B, G, U, k_b=1, k_r=1, k=2):
    """model.py's step: the slowest per-step stage or the version chain."""
    return max(U, G / k_r, B / k_b, (B + G + U) / (k + 2 - k_b))


def main():
    rng = random.Random(1)
    cases = []                                                  # (k_b, full overlap?, model / replay - 1)
    for _ in range(4000):
        B, G, U = (rng.uniform(1, 100) for _ in range(3))
        k = rng.randint(1, 8)
        k_r, k_b = rng.choice(lag_splits(k))
        p = replay(B, G, U, k_b, k_r, k, n=1800)["period"]
        cases.append((k_b, k >= 2 * k_b + k_r - 1, model_period(B, G, U, k_b, k_r, k) / p - 1))
    print("model / replay - 1 over 4,000 random (B, G, U), k = 1-8, every split the solver tries:")
    for name, pick in (("k_b = 1", lambda b, full: b == 1), ("k_b > 1, full overlap", lambda b, full: b > 1 and full),
                       ("k_b > 1, below full overlap", lambda b, full: b > 1 and not full)):
        e = [x for b, full, x in cases if pick(b, full)]
        print(f"  {name:<28}{len(e):>5} cases: {min(e):+.2%} to {max(e):+.2%}, mean {sum(e) / len(e):+.2%}")

    print("\nThe headline's tie (B = G = U = 405 s, k_b = k_r = 1): step by maximum staleness")
    for k in (1, 2, 3):
        print(f"  k = {k}: replay {replay(405, 405, 405, k=k)['period']:.1f} s, model {model_period(405, 405, 405, k=k):.1f} s")

    print("\nThe same at k = 2 with stage times varying from step to step (lognormal; model charges the means)")
    for cv in (0.05, 0.1, 0.2, 0.3):
        p = sum(replay(405, 405, 405, cv=cv, n=2000, seed=s)["period"] for s in range(5)) / 5
        print(f"  cv {cv:<5} replay {p:.0f} s, {p / 405 - 1:+.0%} on the model")


if __name__ == "__main__":
    main()
