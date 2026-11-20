"""Symbolic gradients of L_miss and L_pred (SymPy), checked against what the training code back-propagates.

Four parts:
  1. per-event identities, proved exactly for E = 2..6: the closed-form gradients w.r.t. the router logits z,
     and the sign of the L_pred gradient on a rank-masked (protected) expert;
  2. a whole window (T tokens, L layers, E experts) built exactly as written in router_training.tex, with the gates,
     layer weights, forecast and gamma kept symbolic; its gradient is compared with the closed form and with
     torch autograd through moecache.train.losses (both float64 and the fp32 softmax the code actually uses);
  3. the chain rule into the trainable router parameters, through the real HookedRouter.logits_of
     (proj.weight A_l, scale sigma_l; per_expert_scale must receive no gradient from these terms);
  4. where the code departs from the maths: the log clamp at 1e-12.

Run (local env only):  D:/envs/pytorch-env/python.exe tools/sympy_grads.py
"""

from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import sympy as sp
import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from moecache.model.gemma4_router import HookedRouter, RouterState  # noqa: E402
from moecache.train import losses as LS  # noqa: E402

LAM, MU, GAMMA = 0.1, 0.1, 0.8
RESULTS: list[bool] = []


# ------------------------------------------------------------------------------------------------------- helpers
def softmax(z):
    ex = [sp.exp(zi) for zi in z]
    s = sp.Add(*ex)
    return [e / s for e in ex]


def horizons(T, c):
    """Offsets j the code actually runs: 1..c, stopping once T - j <= 0 (losses.py lines 47-49)."""
    return list(range(1, min(c, T - 1) + 1))


def check(name, got, ref, rtol):
    got, ref = np.asarray(got, float), np.asarray(ref, float)
    err = float(np.max(np.abs(got - ref)))
    scale = max(float(np.max(np.abs(ref))), 1e-30)
    ok = err <= rtol * scale
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} max|diff| = {err:.2e}   max|ref| = {scale:.2e}")
    return ok


def build_losses(Z, resident, rank, g, w, P, c, gamma):
    """L_miss and L_pred of one window as SymPy expressions, exactly as in router_training.tex.

    Z [T, L, E] logits (SymPy expressions); resident, rank [T, L, E] bool (structure, not differentiated);
    g [T], w [L], P [T, L, E], gamma: symbols or numbers.
    """
    T, L, E = Z.shape
    pi = np.empty(Z.shape, dtype=object)
    for t in range(T):
        for l in range(L):
            pi[t, l, :] = softmax(list(Z[t, l, :]))

    # L_miss = 1/(W L) sum_t sum_l g_t w_l sum_e a_{tle} pi_{tle},  a = [e not in C] [e not in R]
    L_miss = sp.Add(*[
        g[t] * w[l] * pi[t, l, e]
        for t in range(T) for l in range(L) for e in range(E)
        if not resident[t, l, e] and not rank[t, l, e]
    ]) / (T * L)

    # L_pred = 1/Gamma sum_j gamma^(j-1) 1/((W-j) L) sum_t sum_l g_{t+j} w_l sum_e -q_{tle} m_{t+j,l,e} log pi_{t+j,l,e}
    J = horizons(T, c)
    Gamma = sp.Add(*[gamma ** (j - 1) for j in J])
    terms = []
    for j in J:
        inner = []
        for t in range(T - j):
            tp = t + j
            for l in range(L):
                Q = sp.Add(*P[t, l, :])
                inner += [
                    -g[tp] * w[l] * (P[t, l, e] / Q) * sp.log(pi[tp, l, e])
                    for e in range(E) if not rank[tp, l, e]
                ]
        terms.append(gamma ** (j - 1) * sp.Add(*inner) / ((T - j) * L))
    L_pred = sp.Add(*terms) / Gamma
    return L_miss, L_pred


def closed_form_dz(pi, resident, rank, g, w, P, c, gamma):
    """The closed-form gradients of the note, assembled per event (numpy)."""
    T, L, E = pi.shape
    a = (~resident & ~rank).astype(float)
    cm = (g[:, None] * w[None, :] / (T * L))[..., None]
    d_miss = cm * pi * (a - (pi * a).sum(-1, keepdims=True))  # c pi_k (a_k - sum_e pi_e a_e)

    q = P / P.sum(-1, keepdims=True)
    m = (~rank).astype(float)
    J = horizons(T, c)
    Gamma = sum(gamma ** (j - 1) for j in J)
    d_pred = np.zeros_like(pi)
    for j in J:
        kappa = (gamma ** (j - 1) / Gamma) * (g[j:, None] * w[None, :] / ((T - j) * L))[..., None] * q[:-j] * m[j:]
        d_pred[j:] += pi[j:] * kappa.sum(-1, keepdims=True) - kappa  # pi_k sum_e kappa_e - kappa_k
    return d_miss, d_pred


def torch_dz(z, resident, rank, g, w, P, c, gamma, fp32):
    """d/dz of the code's own losses via autograd. fp32=True uses LS.router_probs (softmax in float32), as training."""
    z = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    pi = LS.router_probs(z) if fp32 else torch.softmax(z, -1)
    dt = pi.dtype
    res_t, rank_t = torch.tensor(resident), torch.tensor(rank)
    g_t, w_t, P_t = (torch.tensor(x, dtype=dt) for x in (g, w, P))
    Lm = LS.expected_miss(pi, res_t, rank_t, g_t, w_t)
    Lp = LS.predictability(P_t, pi, rank_t, g_t, c, gamma, w_t)
    dm, = torch.autograd.grad(Lm, z, retain_graph=True)
    dp, = torch.autograd.grad(Lp, z)
    return float(Lm.detach()), float(Lp.detach()), dm.numpy(), dp.numpy()


def random_window(rng, T, L, E):
    z = rng.normal(0, 1.5, (T, L, E))
    resident = rng.random((T, L, E)) < 0.5
    rank = np.zeros((T, L, E), bool)
    top = np.argsort(-rng.normal(size=(T, L, E)), -1)[..., :1]  # r0 = 1 here so masked and unmasked both occur
    np.put_along_axis(rank, top, True, -1)
    g = np.concatenate([[1.0], rng.uniform(0.1, 1.0, T - 1)])
    w = rng.uniform(0.5, 1.5, L)
    w = w / w.mean()
    P = rng.uniform(0.05, 1.0, (T, L, E))
    return z, resident, rank, g, w, P


# -------------------------------------------------------------------------------------------------------- part 1
def part1(Es=range(2, 7)):
    print("\n[1] per-event identities, exact (sp.cancel of the difference == 0)")
    for E in Es:
        z = sp.symbols(f"z:{E}", real=True)
        a = sp.symbols(f"a:{E}", real=True)
        kap = sp.symbols(f"kappa:{E}", nonnegative=True)
        c = sp.Symbol("c", positive=True)
        pi = softmax(z)

        L_miss = c * sp.Add(*[ai * p for ai, p in zip(a, pi)])
        L_pred = -sp.Add(*[k * sp.log(p) for k, p in zip(kap, pi)])
        g_miss = sp.derive_by_array(L_miss, z)
        g_pred = sp.derive_by_array(L_pred, z)

        Ea = sp.Add(*[p * ai for p, ai in zip(pi, a)])
        K = sp.Add(*kap)
        ok_m = all(sp.cancel(g_miss[k] - c * pi[k] * (a[k] - Ea)) == 0 for k in range(E))
        ok_p = all(sp.cancel(g_pred[k] - (pi[k] * K - kap[k])) == 0 for k in range(E))
        ok_sum = sp.cancel(sp.Add(*g_miss)) == 0 and sp.cancel(sp.Add(*g_pred)) == 0  # softmax shift invariance
        for name, ok in (
            (f"E={E}  dL_miss/dz_k = c pi_k (a_k - sum_e pi_e a_e)", ok_m),
            (f"E={E}  dL_pred/dz_k = pi_k sum_e kappa_e - kappa_k", ok_p),
            (f"E={E}  sum_k dL/dz_k = 0 for both", ok_sum),
        ):
            RESULTS.append(bool(ok))
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    # sign of the L_pred gradient on a protected expert: kappa_0 = 0 (masked), the rest strictly positive
    E = 4
    z = sp.symbols(f"z:{E}", real=True)
    kp = sp.symbols(f"k:{E}", positive=True)
    pi = softmax(z)
    kap = (0,) + kp[1:]
    L_pred = -sp.Add(*[k * sp.log(p) for k, p in zip(kap, pi)])
    d0 = sp.simplify(sp.diff(L_pred, z[0]))
    ok = bool(d0.is_positive)
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  masked expert: dL_pred/dz_0 = {d0}  is_positive -> {d0.is_positive}")
    print("         (gradient descent lowers z_0: L_pred drains mass from the rank-protected experts)")

    # the same expert under L_miss (a_0 = 0, protected) is pushed up: its gradient is -c pi_0 sum_e pi_e a_e <= 0
    a = (0,) + sp.symbols(f"b:{E - 1}", positive=True)
    c = sp.Symbol("c", positive=True)
    dm0 = sp.factor(sp.diff(c * sp.Add(*[ai * p for ai, p in zip(a, pi)]), z[0]))
    ok = bool(dm0.is_negative)
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  same expert under L_miss: dL_miss/dz_0 is_negative -> {dm0.is_negative}"
          "  (pushed up, i.e. protected)")


# -------------------------------------------------------------------------------------------------------- part 2
def part2(T=4, L=2, E=3, c=2, seed=0):
    print(f"\n[2] whole window T={T} L={L} E={E} c={c}: SymPy vs closed form vs torch autograd of losses.py")
    rng = np.random.default_rng(seed)
    z0, resident, rank, g0, w0, P0 = random_window(rng, T, L, E)

    zs = sp.symbols(f"z:{T * L * E}", real=True)
    Ps = sp.symbols(f"P:{T * L * E}", positive=True)
    gs = sp.symbols(f"g:{T}", nonnegative=True)
    ws = sp.symbols(f"w:{L}", positive=True)
    gam = sp.Symbol("gamma", positive=True)
    Z = np.array(zs, dtype=object).reshape(T, L, E)
    P = np.array(Ps, dtype=object).reshape(T, L, E)

    L_miss, L_pred = build_losses(Z, resident, rank, gs, ws, P, c, gam)
    d_miss = sp.derive_by_array(L_miss, zs)
    d_pred = sp.derive_by_array(L_pred, zs)
    f = sp.lambdify([zs, Ps, gs, ws, gam], [L_miss, L_pred, list(d_miss), list(d_pred)], modules="numpy", cse=True)

    Lm_s, Lp_s, dm_s, dp_s = f(z0.ravel(), P0.ravel(), g0, w0, GAMMA)
    dm_s, dp_s = np.reshape(dm_s, (T, L, E)), np.reshape(dp_s, (T, L, E))

    pi0 = np.exp(z0) / np.exp(z0).sum(-1, keepdims=True)
    dm_c, dp_c = closed_form_dz(pi0, resident, rank, g0, w0, P0, c, GAMMA)
    Lm_64, Lp_64, dm_64, dp_64 = torch_dz(z0, resident, rank, g0, w0, P0, c, GAMMA, fp32=False)
    Lm_32, Lp_32, dm_32, dp_32 = torch_dz(z0, resident, rank, g0, w0, P0, c, GAMMA, fp32=True)

    check("L_miss value: SymPy vs losses.expected_miss (fp64)", Lm_64, Lm_s, 1e-12)
    check("L_pred value: SymPy vs losses.predictability (fp64)", Lp_64, Lp_s, 1e-12)
    check("dL_miss/dz: closed form vs SymPy", dm_c, dm_s, 1e-12)
    check("dL_pred/dz: closed form vs SymPy", dp_c, dp_s, 1e-12)
    check("dL_miss/dz: autograd fp64 vs SymPy", dm_64, dm_s, 1e-12)
    check("dL_pred/dz: autograd fp64 vs SymPy", dp_64, dp_s, 1e-12)
    check("dL_miss/dz: autograd, fp32 router_probs (as trained) vs SymPy", dm_32, dm_s, 1e-5)
    check("dL_pred/dz: autograd, fp32 router_probs (as trained) vs SymPy", dp_32, dp_s, 1e-5)

    scored = rank.copy()
    scored[0] = False  # token 0 is never at t+j, so L_pred has no gradient there
    print(f"         protected experts (t >= 1): dL_pred/dz all > 0 -> {bool((dp_s[scored] > 0).all())}; "
          f"dL_miss/dz all <= 0 -> {bool((dm_s[rank] <= 1e-15).all())}")


# -------------------------------------------------------------------------------------------------------- part 3
def part3(T=4, E=3, H=3, c=2, seed=1):
    print(f"\n[3] chain rule into the router parameters (real HookedRouter.logits_of), T={T} E={E} H={H}")
    rng = np.random.default_rng(seed)
    _, resident, rank, g0, w0, P0 = random_window(rng, T, 1, E)
    x = rng.normal(size=(T, H))
    A0 = rng.normal(0, 0.8, (E, H))
    s0 = rng.uniform(0.5, 1.5, H)
    eps = 1e-6
    r = H ** -0.5

    # torch: the project's router module around a stand-in norm (Gemma's router norm has no learned scale)
    proj = nn.Linear(H, E, bias=False)
    proj.weight.data = torch.tensor(A0)
    orig = SimpleNamespace(
        config=SimpleNamespace(top_k_experts=2), scalar_root_size=r,
        norm=nn.RMSNorm(H, eps=eps, elementwise_affine=False), proj=proj,
        scale=nn.Parameter(torch.tensor(s0)), per_expert_scale=nn.Parameter(torch.ones(E, dtype=torch.float64)),
    )
    router = HookedRouter(orig, 0, RouterState(1, E, 2)).double()
    z = router.logits_of(torch.tensor(x)).reshape(T, 1, E)
    pi = torch.softmax(z, -1)
    res_t, rank_t = torch.tensor(resident), torch.tensor(rank)
    g_t, w_t, P_t = torch.tensor(g0), torch.tensor(w0), torch.tensor(P0)
    loss = LAM * LS.expected_miss(pi, res_t, rank_t, g_t, w_t) + MU * LS.predictability(
        P_t, pi, rank_t, g_t, c, GAMMA, w_t)
    loss.backward()
    dA_t, ds_t = router.proj.weight.grad.numpy(), router.scale.grad.numpy()

    # SymPy: z_{t,k} = r sum_h A_{kh} n_{th} sigma_h, with n = RMSNorm(x) a constant (detached router input)
    As = sp.symbols(f"A:{E * H}", real=True)
    ss = sp.symbols(f"sigma:{H}", positive=True)
    Am = np.array(As, dtype=object).reshape(E, H)
    n = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps)
    Z = np.empty((T, 1, E), dtype=object)
    for t in range(T):
        for k in range(E):
            Z[t, 0, k] = sp.Add(*[Am[k, h] * sp.Float(n[t, h], 30) * ss[h] for h in range(H)]) * r
    Lm, Lp = build_losses(Z, resident, rank, list(g0), list(w0), P0, c, GAMMA)
    Ls = LAM * Lm + MU * Lp
    params = list(As) + list(ss)
    f = sp.lambdify([As, ss], list(sp.derive_by_array(Ls, params)), modules="numpy", cse=True)
    grad = np.asarray(f(A0.ravel(), s0), float)
    dA_s, ds_s = grad[: E * H].reshape(E, H), grad[E * H:]

    # closed form: delta = dL/dz, dA = sum_t delta_t (x) u_t with u_t = r n_t * sigma, dsigma_h = r sum_t n_th (A^T delta_t)_h
    zt = (A0 @ (n * s0).T).T * r
    pi0 = np.exp(zt) / np.exp(zt).sum(-1, keepdims=True)
    dm, dp = closed_form_dz(pi0[:, None, :], resident, rank, g0, w0, P0, c, GAMMA)
    delta = (LAM * dm + MU * dp)[:, 0, :]
    u = r * n * s0
    dA_c = delta.T @ u
    ds_c = r * (n * (delta @ A0)).sum(0)

    check("dL/dA (proj.weight): autograd vs SymPy", dA_t, dA_s, 1e-10)
    check("dL/dsigma (scale): autograd vs SymPy", ds_t, ds_s, 1e-10)
    check("dL/dA: closed form  delta^T (r n * sigma)  vs SymPy", dA_c, dA_s, 1e-10)
    check("dL/dsigma: closed form  r sum_t n_t * (A^T delta_t)  vs SymPy", ds_c, ds_s, 1e-10)
    ok = router.per_expert_scale.grad is None
    RESULTS.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  per_expert_scale gets no gradient from L_miss / L_pred (grad is None)")


# -------------------------------------------------------------------------------------------------------- part 4
def part4():
    print("\n[4] where the code departs from the maths: log(pi.clamp(min=1e-12)) in predictability")
    T, L, E = 2, 1, 3
    z = np.array([[[0.0, 1.0, -40.0]], [[0.0, 1.0, -40.0]]])  # expert 2 has pi ~ 1.5e-18 < 1e-12
    resident = np.zeros((T, L, E), bool)
    rank = np.zeros((T, L, E), bool)
    g, w = np.ones(T), np.ones(L)
    P = np.array([[[0.2, 0.2, 0.6]], [[0.2, 0.2, 0.6]]])  # the forecast wants expert 2
    pi = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    _, dp_c = closed_form_dz(pi, resident, rank, g, w, P, 1, GAMMA)
    _, _, _, dp_t = torch_dz(z, resident, rank, g, w, P, 1, GAMMA, fp32=False)
    masked = rank.copy()
    masked[1, 0, 2] = True  # the same event with expert 2 treated as rank-masked
    _, dp_m = closed_form_dz(pi, resident, masked, g, w, P, 1, GAMMA)
    print(f"  pi_t+1 = {np.array2string(pi[1, 0], precision=3)}   forecast q_t = {P[0, 0]}")
    print(f"  maths                     dL_pred/dz_t+1 = {np.array2string(dp_c[1, 0], precision=4)}")
    print(f"  code                      dL_pred/dz_t+1 = {np.array2string(dp_t[1, 0], precision=4)}")
    print(f"  maths, expert 2 masked    dL_pred/dz_t+1 = {np.array2string(dp_m[1, 0], precision=4)}")
    check("clamped expert == masked expert (code vs maths with m_2 = 0)", dp_t[1, 0], dp_m[1, 0], 1e-12)
    print("  -> once pi < 1e-12 the clamp drops that expert's whole term, as if it were rank-masked:"
          " L_pred can no longer pull it back up.")


def main():
    torch.set_default_dtype(torch.float64)
    part1()
    part2(c=2)
    part2(c=8)  # c > T - 1: the code runs only j = 1..T-1 and Gamma sums only those
    part3()
    part4()
    n_ok = sum(RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
