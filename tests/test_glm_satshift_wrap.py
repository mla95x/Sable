"""SatShift(acc, k, bias, B) (gadgets.satshift_elem): its lookups over F_p.
At a shift beyond the wrap-free bound (glm_model.ss_kfree) a forged saturation passes them (the relation
wraps mod p); up to the bound, for sampled accumulators and biases, only the honest (q, o) does.
- The KDA decay logit (B = KZ_B): the model caps the decay weights' shift (glm_model._build_kda, KZ_ROW_MAX).
- NormUnit (k = mb + Eh - s, Eh <= 7): the KDA q^, k^ at mb = 16 reached k = 23 with B = 181; mb = QK_MB
  and NU_MB keep it wrap-free (glm_model.nu_wrap_free).  check_shifts covers the other sites."""
import random
from zk.field import P
from zk import glm_model as G

B = G.KZ_B
INV2 = (P + 1) // 2


def in_range(t, v):
    return 0 <= v % P < (1 << t)


def accepts(acc, k, bias, q, o, B=B):
    """satshift_elem's lookups for the claim (q, o), with the prover's best wh."""
    s = 1 << k
    if o == 0:
        return -B <= q <= B and in_range(k, acc + s * INV2 - s * (q - bias))
    if q != B * o:
        return False
    w = (o * (acc + s * bias) - (2 * B + 1) * s * INV2 - (1 if o == -1 else 0)) % P
    wh = w >> 15
    return wh < (1 << 15) and in_range(15, w - (wh << 15))


def honest(acc, k, bias, B=B):
    s = 1 << k
    r = (acc + (s >> 1)) // s + bias
    q = max(-B, min(B, r))
    return q, (r > q) - (r < q)


if __name__ == "__main__":
    # beyond the bound: a forged saturation (true logit 500, claimed +B)
    k, bias, acc = 20, 500, 0
    assert honest(acc, k, bias) == (500, 0) and accepts(acc, k, bias, 500, 0)
    assert accepts(acc, k, bias, B, 1), "the forged saturation should pass at k = 20"
    print(f"k = {k}: honest q = 500, forged saturation q = {B} accepted (relation wraps mod p)")
    # within the bound: only the honest claim passes
    rng = random.Random(3)
    checked = 0
    for bmax in (0, 900, 1858):
        kmax = G.kz_kmax(bmax)
        for k in range(1, kmax + 1):
            for _ in range(3):
                acc = rng.randrange(-(1 << 21) + 1, 1 << 21)
                bias = rng.randrange(-bmax, bmax + 1)
                hq, ho = honest(acc, k, bias)
                assert accepts(acc, k, bias, hq, ho), (acc, k, bias)
                for o in (-1, 0, 1):
                    for q in ([B * o] if o else range(-B, B + 1)):
                        if (q, o) != (hq, ho):
                            assert not accepts(acc, k, bias, q, o), (acc, k, bias, q, o)
                checked += 1
    print(f"k <= kz_kmax: {checked} sampled (acc, k, bias): only the honest claim passes")
    # NormUnit of the KDA q^, k^ (B = 181): at a proven shift of 16 + 7 a forged saturation passes
    Bq, k = 181, 16 + 7
    assert honest(10 << k, k, 0, Bq) == (10, 0) and accepts(10 << k, k, 0, Bq, 1, Bq)   # true q = 10, claimed +B
    assert G.ss_kfree(Bq, (G.QK_PRE + 1) * int(G.unit_table(G.L2C, "cpu", G.QK_MB).max())) >= G.QK_MB + 7
    assert not G.nu_wrap_free(G.L2C, 16, 0, Bq, G.QK_PRE + 1) and G.nu_wrap_free(G.L2C, G.QK_MB, 0, Bq, G.QK_PRE + 1)
    assert not G.nu_wrap_free(126.5, 20, 1, 127, 128) and G.nu_wrap_free(126.5, G.NU_MB, 1, 127, 128)
    print(f"NormUnit: forged saturation accepted at k = {k} (old mb = 16); mb = {G.QK_MB} / {G.NU_MB} wrap-free")
