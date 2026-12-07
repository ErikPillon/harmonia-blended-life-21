#!/usr/bin/env python3
"""Harmonia Blended-Life 21 -- numerical part of the LIM project (Group 11).

Implements the formulas of the report (sections 3-7) and writes, into report/:
  tables/*.tex         LaTeX tables, \\input by harmonia_report.tex
  tables/numbers.tex   macros for every number quoted in the text
  figures/*.pdf        graphs of the policy value
  results.json         every computed quantity, for checking

Every run also checks that each policy value ends at the benefit it must pay
(nV = C_M at 75, with and without profit sharing, on every basis) and that the
prospective, retrospective and recursive formulas agree; it stops on any failure.

Run from the repository root:  python code/harmonia_calc.py   (needs numpy, matplotlib, openpyxl)
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
FIG = OUT / "figures"
TAB = OUT / "tables"
DATA = ROOT / "data"

# Every consistency check is recorded here and printed in appendix C of the report.
CHECKS: dict[str, dict] = {}


def record(key, label, formula, err, tol):
    """Keep the largest absolute error of one family of checks; stop if it exceeds the tolerance."""
    err = float(abs(err))
    assert err <= tol, (key, err)
    c = CHECKS.setdefault(key, dict(label=label, formula=formula, err=0.0, n=0, tol=tol))
    c["err"] = max(c["err"], err)
    c["n"] += 1

# ---------------------------------------------------------------------------
# 1. Mortality: Belgian regulatory Makeham tables, l_x = k s^x g^(c^x)
#    (Royal Decree of 17 Dec 1992, kept by the Royal Decree "Life" of 14 Nov 2003)
#    p_x = l_{x+1}/l_x = s * g^(c^x (c-1));  k only fixes l_0 = k g = 1,000,000.
# ---------------------------------------------------------------------------
MAKEHAM = {
    "MK": dict(k=1000450.59, s=0.999106875782, g=0.999549614043, c=1.103798111448),
    "MR": dict(k=1000266.63, s=0.999441703848, g=0.999733441115, c=1.101077536030),
    "FK": dict(k=1000097.39, s=0.999257048061, g=0.999902624311, c=1.118239062025),
    "FR": dict(k=1000048.56, s=0.999669730966, g=0.999951440172, c=1.116792453830),
}
MAX_AGE = 120
AGES = np.arange(MAX_AGE + 1)


def makeham_q(k, s, g, c):
    assert abs(k * g - 1e6) < 1.0, "l_0 must be 1,000,000"
    x = AGES.astype(float)
    q = 1.0 - s * g ** (c**x * (c - 1.0))
    q[-1] = 1.0  # close the table at 120
    return q


Q = {name: makeham_q(**par) for name, par in MAKEHAM.items()}
# Unisex tables (contracts from 21 Dec 2012): 50-50 mix of the male and female rates.
Q["XK"] = 0.5 * (Q["MK"] + Q["FK"])
Q["XR"] = 0.5 * (Q["MR"] + Q["FR"])


def shifted(q, years):
    """Age shift: rate of age x - years (years > 0 makes the life younger)."""
    return q[np.clip(AGES - years, 0, MAX_AGE)]


# ---------------------------------------------------------------------------
# 2. Product and assumptions
# ---------------------------------------------------------------------------
MATURITY_AGE = 75
I_TECH = 0.021        # guaranteed technical rate of Harmonia (product sheet)
I_HIGH = 0.031        # sensitivity: +1 percentage point (legal maximum 3.75%)
CD = 100_000.0        # death capital used in the tables (results are linear in C_D)
K = 0.5               # survival ratio: C_M = k C_D
ENTRY_AGES = (45, 55, 65)

EXP = dict(
    alpha=0.02,   # acquisition cost, share of C_D, paid at issue
    beta=0.04,    # collection loading, share of each tariff premium
    gamma=0.001,  # management cost per year, share of C_D
    fee=30.0,     # yearly policy fee (EUR)
    s12=0.02,     # surcharge for monthly payment
    tax=0.02,     # premium tax on life insurance (natural persons)
    b21=0.80,     # Branch 21 share of the total premium when the B23 rider is taken
)

# Profit sharing (section 6 example)
PS_YEAR = 5
RETURN_REALISED = 0.0335   # insurer's return in year 5
PS_SHARE = 0.80            # share of the excess return given to the policyholders
R_PS = PS_SHARE * (RETURN_REALISED - I_TECH)   # = 1.00 %

# Worked client. The estate value is kept constant: no inflation or growth of the property.
CLIENT = dict(x=55, y=52, sex_B="F", estate=400_000.0)
ANNUITY = dict(shift=3, gamma_pay=0.01)   # XR with a 3-year age shift at 75

# Usufruct conversion (Civil Code art. 4.64): u = 1 - (1 + I)^(-e), with
#   e = generational life expectancy of the usufructuary, Federal Planning Bureau (FPB) prospective tables;
#   I = average OLO yield 01/05/2024-30/04/2026 for a maturity equal to e, net of the 30% withholding tax,
#       at least 1% (Ministerial order of 1 July 2026, Belgian Official Gazette 3 July 2026).
USUFRUCT = dict(year=2026, rate=0.0272)  # I for the ages 45-60 in the 2026 table


@dataclass(frozen=True)
class Basis:
    label: str
    death: str  # table in years with a positive sum at risk
    life: str   # table in years with a negative sum at risk
    i: float


BASE = Basis("Base (XK/XR, 2.10%)", "XK", "XR", I_TECH)
HIGH = Basis("Higher rate (XK/XR, 3.10%)", "XK", "XR", I_HIGH)
MEN = Basis("Men only (MK/MR, 2.10%)", "MK", "MR", I_TECH)
BOTH = Basis("Men only and 3.10%", "MK", "MR", I_HIGH)


# ---------------------------------------------------------------------------
# 3. Actuarial building blocks on a vector of one-year rates q_{x+t}, t=0..n-1
# ---------------------------------------------------------------------------
def blocks(qv, i):
    n = len(qv)
    v = 1.0 / (1.0 + i)
    tp = np.concatenate([[1.0], np.cumprod(1.0 - qv)])
    disc = v ** np.arange(n + 1)
    a = float((disc[:n] * tp[:n]).sum())
    A = float((disc[1:] * tp[:n] * qv).sum())
    E = float(disc[n] * tp[n])
    return tp, a, A, E


def backward(qv, i, P, cd, cm):
    """Net policy values t=0..n by the recursion (t V + P)(1+i) = q C_D + p (t+1)V."""
    n = len(qv)
    v = 1.0 / (1.0 + i)
    V = np.empty(n + 1)
    V[n] = cm
    for t in range(n - 1, -1, -1):
        V[t] = v * (qv[t] * cd + (1 - qv[t]) * V[t + 1]) - P
    return V


def temp_annuities(qv, i):
    """a-due_{x+t : n-t} for t = 0..n."""
    n = len(qv)
    v = 1.0 / (1.0 + i)
    a = np.zeros(n + 1)
    for t in range(n - 1, -1, -1):
        a[t] = 1 + v * (1 - qv[t]) * a[t + 1]
    return a


def unit_values(qv, i, k):
    """EPV at t of term cover 1 + pure endowment k, for t = 0..n."""
    n = len(qv)
    v = 1.0 / (1.0 + i)
    u = np.empty(n + 1)
    u[n] = k
    for t in range(n - 1, -1, -1):
        u[t] = v * (qv[t] * 1.0 + (1 - qv[t]) * u[t + 1])
    return u


@dataclass
class Contract:
    x: int
    n: int
    k: float
    cd: float
    basis: Basis
    qv: np.ndarray
    use_death: np.ndarray
    tp: np.ndarray
    a: float
    A: float
    E: float
    P: float
    V: np.ndarray

    @property
    def cm(self):
        return self.k * self.cd

    @property
    def PT(self):
        return self.A / self.a

    @property
    def PE(self):
        return self.E / self.a


def price(x, k=K, cd=CD, basis=BASE):
    """Net premium and policy values; one table per age chosen by the sign of the sum at risk."""
    n = MATURITY_AGE - x
    ages = x + np.arange(n)
    qd, ql = Q[basis.death][ages], Q[basis.life][ages]
    use_death = np.ones(n, dtype=bool)
    for _ in range(100):
        qv = np.where(use_death, qd, ql)
        tp, a, A, E = blocks(qv, basis.i)
        P = cd * (A + k * E) / a
        V = backward(qv, basis.i, P, cd, k * cd)
        new = (cd - V[1:]) > 0
        if (new == use_death).all():
            break
        use_death = new
    else:
        raise RuntimeError("table assignment did not converge")
    c = Contract(x, n, k, cd, basis, qv, use_death, tp, a, A, E, P, V)
    check_policy_values(c)
    return c


def forward(qv, i, P, cd):
    """Run the recursion forward from 0V = 0: t+1V = ((tV + P)(1+i) - q C_D) / p."""
    n = len(qv)
    V = np.zeros(n + 1)
    for t in range(n):
        V[t + 1] = ((V[t] + P) * (1 + i) - qv[t] * cd) / (1 - qv[t])
    return V


def check_policy_values(c: Contract):
    v = 1 / (1 + c.basis.i)
    # boundary values: nothing at issue, exactly the survival capital at 75
    record("v0", r"Policy value at issue", r"${}_0V = 0$", c.V[0], 1e-6)
    record("vn", r"Policy value at 75 equals the payout", r"${}_nV = C_M$", c.V[c.n] - c.cm, 1e-6)
    # forward run from 0V = 0 must land on C_M
    Vf = forward(c.qv, c.basis.i, c.P, c.cd)
    record("fwd", r"Recursion run forward from ${}_0V=0$ ends at $C_M$",
           r"${}_nV^{\rightarrow} = C_M$", Vf[c.n] - c.cm, 1e-6)
    # prospective formula, all t
    for t in range(c.n + 1):
        _, a_t, A_t, E_t = blocks(c.qv[t:], c.basis.i) if t < c.n else (None, 0.0, 0.0, 1.0)
        pro = c.cd * A_t + c.cm * E_t - c.P * a_t
        record("pro", r"Prospective formula = recursion", r"all $t$", pro - c.V[t], 1e-6)
    # retrospective formula, t >= 1
    for t in range(1, c.n + 1):
        _, a_t, A_t, _ = blocks(c.qv[:t], c.basis.i)
        tEx = v**t * c.tp[t]
        retro = (c.P * a_t - c.cd * A_t) / tEx
        record("retro", r"Retrospective formula = recursion", r"all $t \ge 1$", retro - c.V[t], 1e-6)
    # linearity in k: tV = C_D (tV^T + k tV^E), with V^T ending at 0 and V^E at 1
    VT = backward(c.qv, c.basis.i, c.cd * c.PT, c.cd, 0.0) / c.cd
    VE = (backward(c.qv, c.basis.i, c.cd * c.PE, 0.0, c.cd) / c.cd)
    record("lin", r"Split into term and endowment parts", r"${}_tV = C_D({}_tV^T + k\,{}_tV^E)$",
           np.abs(c.cd * (VT + c.k * VE) - c.V).max(), 1e-6)
    record("linend", r"Unit values at 75", r"${}_nV^T = 0,\ {}_nV^E = 1$",
           max(abs(VT[c.n]), abs(VE[c.n] - 1)), 1e-12)


def tariff(c: Contract, exp=EXP, monthly=False):
    cd = c.cd
    P_inv = c.P + exp["gamma"] * cd
    P_tar = (P_inv + exp["alpha"] * cd / c.a) / (1 - exp["beta"])
    # equivalence on all cash flows: (1-beta) P_tar a = Pi + gamma C_D a + alpha C_D
    Pi = c.P * c.a
    record("equiv", r"Equivalence on all cash flows", r"$(1-\beta)P_{\text{tar}}\ddot a = \Pi + \gamma C_D\ddot a + \alpha C_D$",
           (1 - exp["beta"]) * P_tar * c.a - (Pi + exp["gamma"] * cd * c.a + exp["alpha"] * cd), 1e-6)
    s = exp["s12"] if monthly else 0.0
    P_comm = (1 + s) * P_tar + exp["fee"]
    P_billed = (1 + exp["tax"]) * P_comm
    P_comm_total = P_comm / exp["b21"]
    return dict(P=c.P, P_inv=P_inv, P_tar=P_tar, P_comm=P_comm, P_billed=P_billed,
                P_comm_B23=P_comm_total - P_comm, P_billed_total=(1 + exp["tax"]) * P_comm_total,
                alpha_share=exp["alpha"] * cd / c.a / (1 - exp["beta"]))


def gross_policy_values(c: Contract, exp=EXP):
    """Zillmer-type gross policy value  tV^g = tV - alpha C_D a_{x+t:n-t} / a_{x:n}."""
    at = temp_annuities(c.qv, c.basis.i)
    vg = c.V - exp["alpha"] * c.cd * at / at[0]
    record("gross0", r"Gross value just after the acquisition cost", r"${}_0V^g = -\alpha C_D$",
           vg[0] + exp["alpha"] * c.cd, 1e-6)
    record("grossn", r"Gross value at 75 equals the payout", r"${}_nV^g = C_M$", vg[c.n] - c.cm, 1e-6)
    # gross recursion of section 5.8, run forward from 0 before the acquisition cost
    tr = tariff(c, exp)
    i, W = c.basis.i, 0.0
    for t in range(c.n):
        W = ((W + (1 - exp["beta"]) * tr["P_tar"] - exp["gamma"] * c.cd - exp["alpha"] * c.cd * (t == 0)) * (1 + i)
             - c.qv[t] * c.cd) / (1 - c.qv[t])
        record("grossrec", r"Gross recursion = closed form", r"all $t \ge 1$", W - vg[t + 1], 1e-6)
    return vg


# ---------------------------------------------------------------------------
# 4. Sensitivity identities of section 4 (exact; checked numerically)
# ---------------------------------------------------------------------------
def identity_interest(c: Contract, c_star: Contract):
    vs = 1 / (1 + c_star.basis.i)
    t = np.arange(c.n)
    rhs = -(c_star.basis.i - c.basis.i) * np.sum(vs ** (t + 1) * c.tp[:-1] * (c.V[:-1] + c.P))
    return rhs / c_star.a, c_star.P - c.P


def identity_mortality(c: Contract, c_star: Contract):
    v = 1 / (1 + c.basis.i)
    t = np.arange(c.n)
    rhs = np.sum(v ** (t + 1) * c_star.tp[:-1] * (c_star.qv - c.qv) * (c.cd - c.V[1:]))
    return rhs / c_star.a, c_star.P - c.P


# ---------------------------------------------------------------------------
# 5. 130% condition: k_max for entry ages >= 67 (section 3.10)
# ---------------------------------------------------------------------------
def k_max(x, cd=CD, basis=BASE, exp=EXP, monthly=False):
    n = MATURITY_AGE - x
    pi = 1.0 / n  # level C_D: the last year binds
    s = exp["s12"] if monthly else 0.0
    cfac = (1 + exp["tax"]) * (1 + s) / (1 - exp["beta"])
    k = 0.0
    for _ in range(50):
        c = price(x, k, cd, basis)  # table choice for the current k
        knew = (c.a * (pi / (1.3 * cfac) - exp["gamma"] - (1 + exp["tax"]) * exp["fee"] / (cfac * cd))
                - c.A - exp["alpha"]) / c.E
        if abs(knew - k) < 1e-12:
            break
        k = knew
    c = price(x, k, cd, basis)
    tr = tariff(c, exp, monthly)
    record("kmax", r"Billed premium at $k_{\max}$ hits the 130\% limit", r"$P_{\text{billed}} = C_D/(1.3\,n)$",
           tr["P_billed"] - pi * cd / 1.3, 1e-6)
    return dict(x=x, n=n, k_max=k, P_billed=tr["P_billed"], limit=pi * cd / 1.3,
                CM=k * cd, sar_positive=bool(c.use_death.all()))


# ---------------------------------------------------------------------------
# 6. Profit sharing granted at the end of year 5 (section 6)
# ---------------------------------------------------------------------------
def profit_sharing(c: Contract, t0=PS_YEAR, r=R_PS):
    i = c.basis.i
    unit = unit_values(c.qv, i, c.k)          # EPV of (1 term + k endowment) per unit C_D
    endow = unit_values(c.qv, i, 1.0) - unit_values(c.qv, i, 0.0)  # EPV of pure endowment 1
    funds = c.V[t0 - 1] + c.P                  # funds held during year t0
    PS = r * funds
    # (a) paid-up addition in the same proportions (C_D and C_M = k C_D)
    dCD = PS / unit[t0]
    V_a = c.V.copy()
    V_a[t0:] += dCD * unit[t0:]
    # (b) whole amount to the maturity capital
    dCM_b = PS / endow[t0]
    V_b = c.V.copy()
    V_b[t0:] += dCM_b * endow[t0:]
    # (c) same rate granted every year from year t0 to maturity, as paid-up additions
    add_cd, add_cm, V_c = 0.0, 0.0, c.V.copy()
    for t in range(t0, c.n + 1):
        ps_t = r * (V_c[t - 1] + c.P)
        if t < c.n:
            add_cd += ps_t / unit[t]
            add_cm = c.k * add_cd
        else:
            add_cm += ps_t
        V_c[t] = c.V[t] + add_cd * unit[t] if t < c.n else c.cm + add_cm
    # the policy value with profit sharing must end at the new survival capital
    n = c.n
    record("psa", r"With profit sharing (a): value at 75 = new $C_M$", r"${}_nV = C_M + k\,\Delta C_D$",
           V_a[n] - (c.cm + c.k * dCD), 1e-6)
    record("psb", r"With profit sharing (b): value at 75 = new $C_M$", r"${}_nV = C_M + \Delta C_M$",
           V_b[n] - (c.cm + dCM_b), 1e-6)
    record("psc", r"With profit sharing (c): value at 75 = new $C_M$", r"${}_nV = C_M^{(c)}$",
           V_c[n] - (c.cm + add_cm), 1e-6)
    # each allocation is bought at the technical basis: the new value at t0 is old value + PS
    record("ps0", r"Profit sharing buys benefits worth exactly its amount", r"${}_5V^{\text{new}} = {}_5V + PS$",
           max(abs(V_a[t0] - c.V[t0] - PS), abs(V_b[t0] - c.V[t0] - PS)), 1e-6)
    # the larger policy value obeys the recursion with the larger benefits
    i, v = c.basis.i, 1 / (1 + c.basis.i)
    for t in range(t0, n):
        rhs = v * (c.qv[t] * (c.cd + dCD) + (1 - c.qv[t]) * V_a[t + 1]) - c.P
        record("psrec", r"Recursion after profit sharing (a)", r"$t \ge 5$", V_a[t] - rhs, 1e-6)
    return dict(t0=t0, rate=r, funds=funds, PS=PS, unit=unit[t0], endow=endow[t0],
                dCD_a=dCD, dCM_a=c.k * dCD, dCM_b=dCM_b,
                CD_c=c.cd + add_cd, CM_c=c.cm + add_cm, V_a=V_a, V_b=V_b, V_c=V_c)


# ---------------------------------------------------------------------------
# 7. Worked client: usufruct, death capital, annuity at 75
# ---------------------------------------------------------------------------
def life_annuity_due(q, age, i):
    v = 1 / (1 + i)
    qs = q[age:]
    tp = np.concatenate([[1.0], np.cumprod(1 - qs)])[:-1]
    return float(np.sum(v ** np.arange(len(tp)) * tp))


def joint_life_due(q, u, w, i):
    v = 1 / (1 + i)
    m = MAX_AGE - max(u, w)
    pu = np.concatenate([[1.0], np.cumprod(1 - q[u:u + m])])
    pw = np.concatenate([[1.0], np.cumprod(1 - q[w:w + m])])
    return float(np.sum(v ** np.arange(m + 1) * pu * pw))


def fpb_sheet(fname, sheet):
    """Read one FPB sheet: {age: {year: value}} (rows = ages, columns = calendar years)."""
    import openpyxl
    ws = openpyxl.load_workbook(DATA / "fpb" / fname, read_only=True, data_only=True)[sheet]
    rows = list(ws.iter_rows(values_only=True))
    years = [int(y) for y in rows[3][1:] if y is not None]
    out = {}
    for r in rows[4:]:
        if isinstance(r[0], (int, float)):
            out[int(r[0])] = dict(zip(years, (float(v) for v in r[1:1 + len(years)])))
    return out


FPB_QX = "DATA_FOR_Demo_QX_qx_bel_FR.xlsx"
FPB_GLEX = "DATA_FOR_Demo_QX_glex_bel_FR.xlsx"


def cohort_life_expectancy(q, age, year):
    """Complete life expectancy along the diagonal of a period table q[age][year] (UDD within the year)."""
    last = max(q[0])
    tp, e = 1.0, 0.0
    for k in range(200):
        a = age + k
        if a not in q:
            break
        qq = q[a][min(year + k, last)]
        e += tp * (1 - qq / 2)
        tp *= 1 - qq
    return e


def usufruct(sex, age, year=USUFRUCT["year"], rate=USUFRUCT["rate"], glex=None):
    e = glex[age][year]
    return 1 - (1 + rate) ** (-e), e


def usufruct_table():
    """Rebuild the official 2026 coefficients from the FPB file and compare with the published extract."""
    glex = {s: fpb_sheet(FPB_GLEX, f"GLEX-{s}") for s in ("F", "M")}
    qx = fpb_sheet(FPB_QX, "QX-F")
    rows = []
    with open(DATA / "usufruct_conversion_2026_extract.csv") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            s, age, I = r["sex"], int(r["age"]), float(r["I"]) / 100
            u, e = usufruct(s, age, rate=I, glex=glex[s])
            record("uf_e", r"FPB cohort life expectancy = official table", r"$e$ vs.\ Egx (2 decimals)",
                   e - float(r["Egx"]), 0.005 + 1e-9)
            record("uf_u", r"$1-(1+I)^{-e}$ = official conversion rate", r"in \% points; $I$ is published rounded",
                   100 * u - float(r["Conv"]), 0.06)
            rows.append(dict(sex=s, age=age, e=e, I=I, u=u, Egx=float(r["Egx"]), Conv=float(r["Conv"]) / 100))
    # our own cohort life expectancy from the q(x) file reproduces the FPB value
    e_own = cohort_life_expectancy(qx, CLIENT["y"], USUFRUCT["year"])
    record("uf_own", r"Cohort $e$ rebuilt from the FPB $q_x$", r"woman aged 52 in 2026",
           e_own - glex["F"][CLIENT["y"]][USUFRUCT["year"]], 0.005)
    return rows, glex, e_own


def client_example(glex):
    x, y = CLIENT["x"], CLIENT["y"]
    # Usufruct coefficient from the FPB generational life expectancy and the 2026 conversion rate.
    u, e = usufruct(CLIENT["sex_B"], y, glex=glex[CLIENT["sex_B"]])
    cd = round(CLIENT["estate"] * u, -3)
    c = price(x, K, cd, BASE)
    tr = tariff(c)
    trm = tariff(c, monthly=True)
    qa = shifted(Q["XR"], ANNUITY["shift"])
    ya = y + (MATURITY_AGE - x)
    a_x = life_annuity_due(qa, MATURITY_AGE, I_TECH)
    a_y = life_annuity_due(qa, ya, I_TECH)
    a_xy = joint_life_due(qa, MATURITY_AGE, ya, I_TECH)
    a_last = a_x + a_y - a_xy
    R_joint = c.cm / ((1 + ANNUITY["gamma_pay"]) * a_last)
    R_single = c.cm / ((1 + ANNUITY["gamma_pay"]) * a_x)
    # the reserve at 75 converts into the annuity without a jump
    record("ann", r"Reserve at 75 buys the annuity", r"${}_nV = C_M = R(1+\gamma_{\text{pay}})\,\ddot a'$",
           c.V[c.n] - R_joint * (1 + ANNUITY["gamma_pay"]) * a_last, 1e-6)
    return dict(x=x, y=y, estate=CLIENT["estate"], u=u, e=e, CD=cd, CM=c.cm, P=c.P, tariff=tr,
                monthly_instalment=trm["P_billed"] / 12, y_at_75=ya, a_x=a_x, a_y=a_y, a_xy=a_xy,
                a_last=a_last, R_joint=R_joint, R_single=R_single, contract=c)


# ---------------------------------------------------------------------------
# 8. Output helpers
# ---------------------------------------------------------------------------
def eur(v, d=0):
    if abs(v) < 0.5 * 10 ** (-d):
        v = 0.0
    out = f"{abs(v):,.{d}f}"
    return f"$-${out}" if v < 0 else out


def pct(v, d=2):
    return f"{100 * v:.{d}f}\\%"


def signed_pct(v, d=1):
    return f"{100 * v:+.{d}f}\\%".replace("-", "$-$")


def write(name, text):
    (TAB / name).write_text(text)


def macro(name, value):
    # numbers are also used in math mode, where a bare comma adds a space: protect it
    if re.fullmatch(r"[$\\\-+0-9,.%]+", str(value)):
        value = str(value).replace(",", "{,}")
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def main():
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    words = {45: "FortyFive", 55: "FiftyFive", 65: "SixtyFive"}

    res = {b.label: {x: price(x, basis=b) for x in ENTRY_AGES} for b in (BASE, HIGH, MEN, BOTH)}
    base, high, men, both = (res[b.label] for b in (BASE, HIGH, MEN, BOTH))
    tar = {lab: {x: tariff(c) for x, c in d.items()} for lab, d in res.items()}
    tb = tar[BASE.label]

    # every contract on the base basis keeps a positive sum at risk -> XK throughout
    sar_all_positive = all(c.use_death.all() for d in res.values() for c in d.values())

    numbers = ""
    numbers += macro("iTech", pct(I_TECH)) + macro("iHigh", pct(I_HIGH)) + macro("kRatio", f"{K}")
    numbers += macro("CDunit", eur(CD))
    numbers += macro("SARpositive", "positive in every year" if sar_all_positive else "negative in some years")

    # ---- Table: net premium building blocks ----
    rows = []
    for x in ENTRY_AGES:
        c = base[x]
        rows.append(f"{x} & {c.n} & {c.a:.4f} & {c.A:.4f} & {c.E:.4f} & {c.PT:.5f} & {c.PE:.5f} & {eur(c.P, 2)} \\\\")
        numbers += macro(f"Pnet{words[x]}", eur(c.P, 2))
        numbers += macro(f"Ptar{words[x]}", eur(tb[x]["P_tar"], 2))
        numbers += macro(f"Pbilled{words[x]}", eur(tb[x]["P_billed"], 2))
    write("tab_net.tex", "\n".join(rows) + "\n")

    # ---- Table: tariff layers ----
    rows = []
    for x in ENTRY_AGES:
        t = tb[x]
        rows.append(f"{x} & {eur(t['P'], 2)} & {eur(t['P_inv'], 2)} & {eur(t['P_tar'], 2)} & "
                    f"{eur(t['P_comm'], 2)} & {eur(t['P_billed'], 2)} & {eur(t['P_billed_total'], 2)} \\\\")
    write("tab_tariff.tex", "\n".join(rows) + "\n")
    # loading shares of the tariff premium, for the text
    for x in ENTRY_AGES:
        t = tb[x]
        numbers += macro(f"AcqShare{words[x]}", eur(t["alpha_share"], 2))

    # ---- Worked steps for entry age 45, quoted in the derivations of the text ----
    c, t = base[45], tb[45]
    v_n = (1 + c.basis.i) ** (-c.n)
    numbers += macro("WkA", f"{c.A:.4f}") + macro("WkE", f"{c.E:.4f}") + macro("Wka", f"{c.a:.4f}")
    numbers += macro("WkVn", f"{v_n:.4f}") + macro("WkNpx", f"{c.E / v_n:.4f}")
    # sum of the two rounded parts, so that the arithmetic shown in the text adds up
    numbers += macro("WkPi", eur(round(c.cd * c.A, 2) + round(c.cm * c.E, 2), 2)) + macro("WkPiA", eur(c.cd * c.A, 2))
    numbers += macro("WkPiE", eur(c.cm * c.E, 2))
    numbers += macro("WkPinv", eur(t["P_inv"], 2)) + macro("WkAcqYear", eur(EXP["alpha"] * c.cd / c.a, 2))
    numbers += macro("WkPcomm", eur(t["P_comm"], 2))
    lhs = (c.V[0] + c.P) * (1 + c.basis.i)
    numbers += macro("WkRecLHS", eur(lhs, 2)) + macro("WkqCD", eur(c.qv[0] * c.cd, 2))
    numbers += macro("Wkq", f"{c.qv[0]:.6f}") + macro("WkVone", eur(c.V[1], 2))
    assert abs((lhs - c.qv[0] * c.cd) / (1 - c.qv[0]) - c.V[1]) < 1e-8

    # ---- Table: sensitivity ----
    rows = []
    checks = []
    for x in ENTRY_AGES:
        P0, T0 = base[x].P, tb[x]["P_tar"]
        cells = [str(x), eur(P0, 2)]
        for d, td in ((high, tar[HIGH.label]), (men, tar[MEN.label]), (both, tar[BOTH.label])):
            cells += [eur(d[x].P, 2), signed_pct(d[x].P / P0 - 1)]
        rows.append(" & ".join(cells) + " \\\\")
        f1, d1 = identity_interest(base[x], high[x])
        f2, d2 = identity_mortality(base[x], men[x])
        checks.append(dict(x=x, interest_formula=f1, interest_direct=d1, mortality_formula=f2, mortality_direct=d2))
        record("idi", r"Interest identity reproduces $P^*-P$", r"eq.~\eqref{eq:id-i}, $i^*=3.10\%$", f1 - d1, 1e-6)
        record("idm", r"Mortality identity reproduces $P^*-P$", r"eq.~\eqref{eq:id-m}, men only", f2 - d2, 1e-6)
    write("tab_sens_net.tex", "\n".join(rows) + "\n")
    rows = []
    for x in ENTRY_AGES:
        T0 = tb[x]["P_tar"]
        cells = [str(x), eur(T0, 2)]
        for lab in (HIGH.label, MEN.label, BOTH.label):
            Tx = tar[lab][x]["P_tar"]
            cells += [eur(Tx, 2), signed_pct(Tx / T0 - 1)]
        rows.append(" & ".join(cells) + " \\\\")
    write("tab_sens_tar.tex", "\n".join(rows) + "\n")
    for x in ENTRY_AGES:
        numbers += macro(f"dPhigh{words[x]}", signed_pct(high[x].P / base[x].P - 1))
        numbers += macro(f"dPmen{words[x]}", signed_pct(men[x].P / base[x].P - 1))
        numbers += macro(f"dTarhigh{words[x]}", signed_pct(tar[HIGH.label][x]["P_tar"] / tb[x]["P_tar"] - 1))

    # Term and endowment parts separately (explains the men-only sign)
    rows = []
    for x in ENTRY_AGES:
        b, m = base[x], men[x]
        rows.append(f"{x} & {eur(CD * b.PT, 2)} & {eur(CD * m.PT, 2)} & {eur(K * CD * b.PE, 2)} & {eur(K * CD * m.PE, 2)} \\\\")
    write("tab_split.tex", "\n".join(rows) + "\n")

    # ---- k_max ----
    km = [k_max(x) for x in (66, 67, 68, 70)]
    rows = []
    for r in km[1:]:
        rows.append(f"{r['x']} & {r['n']} & {eur(r['limit'], 2)} & {r['k_max']:.3f} & {eur(r['CM'])} \\\\")
    write("tab_kmax.tex", "\n".join(rows) + "\n")
    numbers += macro("kmaxSixtySeven", f"{km[1]['k_max']:.3f}") + macro("kmaxSixtyEight", f"{km[2]['k_max']:.3f}")

    # ---- Policy values table ----
    rows = []
    for x in ENTRY_AGES:
        c, ch, cm = base[x], high[x], men[x]
        vg = gross_policy_values(c)
        ts = sorted(set([0, 1] + list(range(5, c.n + 1, 5))))
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Entry age $x={x}$, $n={c.n}$}}}} \\\\")
        for t in ts:
            sar = CD - c.V[t] if t > 0 else float("nan")
            sar_s = eur(sar) if t > 0 else "--"
            rows.append(f"{t} & {x + t} & {eur(c.V[t])} & {eur(vg[t])} & {eur(ch.V[t])} & {eur(cm.V[t])} & {sar_s} \\\\")
        if x != ENTRY_AGES[-1]:
            rows.append("\\addlinespace")
    write("tab_pv.tex", "\n".join(rows) + "\n")
    c45 = base[45]
    numbers += macro("VgOneFortyFive", eur(gross_policy_values(c45)[1]))
    risk = c45.qv * (c45.cd - c45.V[1:]) / (1 + c45.basis.i)   # risk premium, section 5.5
    numbers += macro("RiskFirstFortyFive", eur(risk[0])) + macro("RiskLastFortyFive", eur(risk[-1]))
    numbers += macro("VTenFortyFive", eur(c45.V[10]))
    # largest relative differences of the policy value
    for x in ENTRY_AGES:
        dh = high[x].V - base[x].V
        dm = men[x].V - base[x].V
        numbers += macro(f"maxdVhigh{words[x]}", eur(abs(dh).max()))
        numbers += macro(f"maxdVmen{words[x]}", eur(abs(dm).max()))

    # ---- Profit sharing (x = 55) ----
    cps = base[55]
    ps = profit_sharing(cps)
    rows = [
        f"Policy value at the start of year {PS_YEAR}, ${{}}_{PS_YEAR - 1}V$ & {eur(cps.V[PS_YEAR - 1], 2)} \\\\",
        f"Funds held during year {PS_YEAR}, ${{}}_{PS_YEAR - 1}V+P$ & {eur(ps['funds'], 2)} \\\\",
        f"Profit-sharing rate ${100 * PS_SHARE:.0f}\\%\\times({pct(RETURN_REALISED)}-{pct(I_TECH)})$ & {pct(R_PS)} \\\\",
        f"Profit sharing credited at $t={PS_YEAR}$ & {eur(ps['PS'], 2)} \\\\",
        f"Single premium per euro of $C_D$ (term + $k$ endowment) at age {55 + PS_YEAR} & {ps['unit']:.5f} \\\\",
        "\\midrule",
        f"(a) Paid-up addition: $\\Delta C_D$ & {eur(ps['dCD_a'], 2)} \\\\",
        f"\\phantom{{(a) }}$\\Delta C_M = k\\,\\Delta C_D$ & {eur(ps['dCM_a'], 2)} \\\\",
        f"\\phantom{{(a) }}New guarantees $C_D$ / $C_M$ & {eur(CD + ps['dCD_a'])} / {eur(cps.cm + ps['dCM_a'])} \\\\",
        f"(b) All to the survival capital: $\\Delta C_M$ & {eur(ps['dCM_b'], 2)} \\\\",
        f"(c) Same rate every year from year {PS_YEAR}: $C_D$ / $C_M$ at 75 & {eur(ps['CD_c'])} / {eur(ps['CM_c'])} \\\\",
    ]
    write("tab_ps.tex", "\n".join(rows) + "\n")
    numbers += macro("PSamount", eur(ps["PS"], 2)) + macro("PSrate", pct(R_PS))
    numbers += macro("PSdCD", eur(ps["dCD_a"], 2)) + macro("PSdCM", eur(ps["dCM_a"], 2))
    numbers += macro("PSdCMb", eur(ps["dCM_b"], 2))
    numbers += macro("PSdCDpct", pct(ps["dCD_a"] / CD)) + macro("PSdCMbpct", pct(ps["dCM_b"] / cps.cm))
    numbers += macro("PSCMc", eur(ps["CM_c"])) + macro("PSCDc", eur(ps["CD_c"]))
    numbers += macro("PSCMcpct", signed_pct(ps["CM_c"] / cps.cm - 1)) + macro("PSCDcpct", signed_pct(ps["CD_c"] / CD - 1))
    numbers += macro("PSreturn", pct(RETURN_REALISED)) + macro("PSshare", f"{PS_SHARE:.0%}".replace("%", "\\%"))

    # ---- Usufruct conversion (FPB) ----
    uf_rows, glex, e_own = usufruct_table()
    rows = []
    for r in uf_rows:
        if r["sex"] == "F" and r["age"] in (45, 50, 52, 55, 60, 72, 75) or r["sex"] == "M":
            sx = "woman" if r["sex"] == "F" else "man"
            rows.append(f"{sx} & {r['age']} & {r['e']:.2f} & {r['Egx']:.2f} & {100 * r['I']:.2f}\\% & "
                        f"{100 * r['u']:.2f}\\% & {100 * r['Conv']:.2f}\\% \\\\")
    write("tab_usufruct.tex", "\n".join(rows) + "\n")
    numbers += macro("UfEown", f"{e_own:.2f}")

    # ---- Client example ----
    ce = client_example(glex)
    t = ce["tariff"]
    rows = [
        f"Estate $V_{{\\text{{estate}}}}$ (kept constant); B a woman aged $y={ce['y']}$ & {eur(ce['estate'])} \\\\",
        f"Life expectancy of B (FPB, generation {USUFRUCT['year'] - ce['y']}) & {ce['e']:.2f} years \\\\",
        f"Usufruct coefficient $u_F({ce['y']}) = 1-(1+I)^{{-e}}$, $I={pct(USUFRUCT['rate'])}$ & {ce['u']:.4f} \\\\",
        f"Death capital $C_D=V_{{\\text{{estate}}}}\\,u_F(y)$, rounded & {eur(ce['CD'])} \\\\",
        f"Survival capital $C_M=k\\,C_D$ at 75 & {eur(ce['CM'])} \\\\",
        f"Net premium $P$ (A aged {ce['x']}, $n={MATURITY_AGE - ce['x']}$) & {eur(t['P'], 2)} \\\\",
        f"Tariff premium $P_{{\\text{{tar}}}}$ & {eur(t['P_tar'], 2)} \\\\",
        f"Billed premium, yearly / monthly instalment & {eur(t['P_billed'], 2)} / {eur(ce['monthly_instalment'], 2)} \\\\",
        f"Billed premium with the B23 rider (yearly) & {eur(t['P_billed_total'], 2)} \\\\",
        "\\midrule",
        f"$\\ddot a'_{{\\overline{{75:{ce['y_at_75']}}}}}$ (XR, age shift $-{ANNUITY['shift']}$, {pct(I_TECH)}) & {ce['a_last']:.4f} \\\\",
        f"Yearly annuity $R$ at 75, both alive (100\\% reversible) & {eur(ce['R_joint'], 2)} \\\\",
        f"Yearly annuity $R$ at 75 if B has died & {eur(ce['R_single'], 2)} \\\\",
    ]
    write("tab_client.tex", "\n".join(rows) + "\n")
    numbers += macro("ClientCD", eur(ce["CD"])) + macro("ClientU", f"{ce['u']:.4f}")
    numbers += macro("ClientRjoint", eur(ce["R_joint"], 2)) + macro("ClientRsingle", eur(ce["R_single"], 2))
    numbers += macro("ClientBilled", eur(t["P_billed"], 2)) + macro("ClientMonthly", eur(ce["monthly_instalment"], 2))
    numbers += macro("ClientRate", pct(USUFRUCT["rate"])) + macro("ClientYat", str(ce["y_at_75"]))
    numbers += macro("ClientE", f"{ce['e']:.2f}") + macro("ClientUpct", f"{100 * ce['u']:.2f}\\%")
    numbers += macro("ClientCM", eur(ce["CM"])) + macro("ClientP", eur(t["P"], 2))
    numbers += macro("ClientAlast", f"{ce['a_last']:.4f}")
    numbers += macro("ClientUnrounded", eur(ce["estate"] * ce["u"]))

    # ---- Assumptions table values ----
    numbers += macro("alphaPct", pct(EXP["alpha"])) + macro("betaPct", pct(EXP["beta"], 0))
    numbers += macro("gammaPct", pct(EXP["gamma"])) + macro("feeEUR", eur(EXP["fee"]))
    numbers += macro("sTwelvePct", pct(EXP["s12"], 0)) + macro("taxPct", pct(EXP["tax"], 0))
    numbers += macro("gammaPayPct", pct(ANNUITY["gamma_pay"], 0)) + macro("annShift", str(ANNUITY["shift"]))
    # a few rates, to show the tables
    rows = []
    for age in (45, 55, 65, 75):
        rows.append(f"{age} & " + " & ".join(f"{1000 * Q[n][age]:.3f}" for n in ("MK", "FK", "XK", "MR", "FR", "XR")) + " \\\\")
    write("tab_q.tex", "\n".join(rows) + "\n")
    # Makeham parameters, appendix
    rows = [f"{n} & {p['s']:.12f} & {p['g']:.12f} & {p['c']:.12f} \\\\" for n, p in MAKEHAM.items()]
    write("tab_makeham.tex", "\n".join(rows) + "\n")
    # annuity factor at 75 on XR with and without the age shift, against the FPB cohort life expectancy
    e_xr = 0.5 + life_annuity_due(Q["XR"], 75, 0.0) - 1
    e_xr3 = 0.5 + life_annuity_due(shifted(Q["XR"], ANNUITY["shift"]), 75, 0.0) - 1
    e_fpb_m = cohort_life_expectancy(fpb_sheet(FPB_QX, "QX-M"), 75, 2046)
    numbers += macro("eXRseventyfive", f"{e_xr:.1f}") + macro("eXRshiftseventyfive", f"{e_xr3:.1f}")
    numbers += macro("eFPBmanseventyfive", f"{e_fpb_m:.1f}")

    # ---- Consistency checks (appendix C) ----
    order = ["v0", "vn", "fwd", "pro", "retro", "lin", "linend", "gross0", "grossn", "grossrec", "equiv",
             "idi", "idm", "kmax", "ps0", "psa", "psb", "psc", "psrec", "ann", "uf_e", "uf_u", "uf_own"]
    assert set(order) == set(CHECKS), set(CHECKS) ^ set(order)
    rows = []
    for key in order:
        c = CHECKS[key]
        if c["err"] == 0:
            err = "0"
        else:
            m, e = f"{c['err']:.1e}".split("e")
            err = f"{m}\\times 10^{{{int(e)}}}"
        rows.append(f"{c['label']} & {c['formula']} & {c['n']} & ${err}$ \\\\")
    write("tab_checks.tex", "\n".join(rows) + "\n")
    numbers += macro("NumChecks", str(sum(c["n"] for c in CHECKS.values())))
    write("numbers.tex", numbers)

    # ---- results.json ----
    def contract_json(c: Contract):
        return dict(x=c.x, n=c.n, a=c.a, A=c.A, E=c.E, P=c.P, PT=c.PT, PE=c.PE,
                    V=c.V.round(4).tolist(), death_table_all_years=bool(c.use_death.all()))
    out = dict(
        assumptions=dict(i=I_TECH, i_high=I_HIGH, CD=CD, k=K, expenses=EXP, ps_rate=R_PS),
        contracts={lab: {x: contract_json(c) for x, c in d.items()} for lab, d in res.items()},
        tariffs=tar, identity_checks=checks, k_max=km,
        profit_sharing={k: (v.round(4).tolist() if isinstance(v, np.ndarray) else v) for k, v in ps.items()},
        client={k: v for k, v in ce.items() if k != "contract"},
        usufruct_2026=uf_rows,
        checks=CHECKS,
    )
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))

    make_figures(res, ps)
    print("ok: tables, numbers, figures written; all checks passed")


# ---------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
BLUES = ("#8fbcf0", "#257de0", "#0d3f80")              # one hue, light -> dark, by entry age
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
    })
    return plt


def thousands(ax):
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))


def end_marker(ax, x, y, text=None, dx=-4, dy=6, ha="right", color=INK):
    """Dot at the final policy value, optionally labelled: the visual check nV = payout."""
    ax.plot([x], [y], "o", ms=4.5, color=color, zorder=5, clip_on=False)
    if text:
        ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va="center" if abs(dy) < 5 else "baseline",
                    fontsize=8, color=INK)


def make_figures(res, ps):
    plt = setup_mpl()
    from matplotlib.ticker import MaxNLocator
    base = res[BASE.label]
    cm = K * CD

    # Figure 1: base policy value, three entry ages, against the age of A
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for col, x in zip(BLUES, ENTRY_AGES):
        c = base[x]
        ages = x + np.arange(c.n + 1)
        ax.plot(ages, c.V, color=col, label=f"entry age {x}")
        ax.plot([x], [0], "o", ms=3.5, color=col, clip_on=False, zorder=5)
        ax.annotate(f"$x={x}$", (ages[c.n // 2], c.V[c.n // 2]), textcoords="offset points",
                    xytext=(-6, 7), ha="right", color=INK, fontsize=8)
    ax.axhline(cm, color=INK2, lw=0.8, ls=(0, (2, 2)))
    end_marker(ax, 75, cm, r"${}_nV = C_M = 50{,}000$ for every entry age", dx=-6, dy=7)
    ax.text(66.3, 1500, r"${}_0V = 0$ at every entry age", color=INK2, fontsize=8)
    ax.set_xlim(45, 75.5)
    ax.set_ylim(0, 58_000)
    thousands(ax)
    ax.set_xlabel("Age of the insured parent A")
    ax.set_ylabel(r"Net policy value ${}_tV$ (EUR)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pv_base.pdf")
    plt.close(fig)

    # Figure 2: net and gross policy value, entry age 45
    c = base[45]
    vg = gross_policy_values(c)
    ages = 45 + np.arange(c.n + 1)
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(ages, c.V, color=BLUE, label=r"net ${}_tV$")
    ax.plot(ages, vg, color=ORANGE, ls=(0, (4, 2)), label=r"gross ${}_tV^g$ (after the acquisition cost)")
    ax.axhline(0, color=INK2, lw=0.8)
    end_marker(ax, 75, cm)
    ax.annotate(r"both end at ${}_nV = C_M = 50{,}000$", (75, cm), xytext=(67.5, 24_000), fontsize=8, color=INK,
                ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.annotate(r"${}_0V^g=-\alpha C_D=-2{,}000$", (45, vg[0]), textcoords="offset points", xytext=(8, -2),
                fontsize=8, color=INK, va="center")
    ax.plot([45], [vg[0]], "o", ms=3.5, color=ORANGE, clip_on=False, zorder=5)
    ax.set_xlim(45, 75.5)
    ax.set_ylim(-7_000, 56_000)
    thousands(ax)
    ax.set_xlabel("Age of A (entry age 45)")
    ax.set_ylabel("Policy value (EUR)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pv_gross.pdf")
    plt.close(fig)

    # Figures 3 and 4: base against one changed assumption, one panel per entry age
    for alt, col, fname, lab in ((HIGH, ORANGE, "fig_pv_interest.pdf", rf"$i^*={100 * I_HIGH:.2f}\%$"),
                                 (MEN, AQUA, "fig_pv_men.pdf", "men only (MK)")):
        fig, axes = plt.subplots(2, 3, figsize=(6.2, 3.9), sharex="col",
                                 gridspec_kw=dict(height_ratios=[2.2, 1], width_ratios=[30, 20, 10]))
        for j, x in enumerate(ENTRY_AGES):
            c0, c1 = base[x], res[alt.label][x]
            assert abs(c0.V[-1] - cm) < 1e-6 and abs(c1.V[-1] - cm) < 1e-6
            ages = x + np.arange(c0.n + 1)
            top, bot = axes[0, j], axes[1, j]
            top.plot(ages, c0.V, color=BLUE, label=rf"base, $i={100 * I_TECH:.2f}\%$, XK")
            top.plot(ages, c1.V, color=col, ls=(0, (4, 2)), label=lab)
            end_marker(top, 75, cm, r"$C_M$" if j == 2 else None, dx=-7, dy=-3)
            top.set_title(f"entry age {x}", fontsize=9, color=INK)
            top.set_ylim(0, 55_000)
            thousands(top)
            d = c1.V - c0.V
            bot.axhline(0, color=INK2, lw=0.8)
            bot.plot(ages, d, color=col, ls=(0, (4, 2)))
            bot.plot([x, 75], [0, 0], "o", ms=3.5, color=INK, clip_on=False, zorder=5)
            bot.set_xlim(x, 75)
            if j == 0:
                top.set_ylabel(r"${}_tV$ (EUR)")
                bot.set_ylabel(r"${}_tV^*-{}_tV$")
            else:
                top.tick_params(labelleft=False)
            bot.set_xlabel("age of A")
            bot.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        lo = min(min((res[alt.label][x].V - base[x].V).min() for x in ENTRY_AGES), 0)
        hi = max(max((res[alt.label][x].V - base[x].V).max() for x in ENTRY_AGES), 0)
        pad = 0.12 * (hi - lo)
        for j in range(3):
            axes[1, j].set_ylim(lo - pad, hi + pad)
            if j:
                axes[1, j].tick_params(labelleft=False)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(FIG / fname)
        plt.close(fig)

    # Figure 5: extra policy value created by profit sharing, entry age 55
    c = base[55]
    ages = 55 + np.arange(c.n + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.7))
    ext_a, ext_b, ext_c = ps["V_a"] - c.V, ps["V_b"] - c.V, ps["V_c"] - c.V
    t0 = PS_YEAR
    ages, ext_a, ext_b, ext_c = ages[t0:], ext_a[t0:], ext_b[t0:], ext_c[t0:]
    assert abs(ext_a[-1] - ps["dCM_a"]) < 1e-6 and abs(ext_b[-1] - ps["dCM_b"]) < 1e-6
    ax1.plot(ages, ext_a, color=BLUE, label=r"(a) paid-up addition ($C_D$ and $C_M$)")
    ax1.plot(ages, ext_b, color=ORANGE, ls=(0, (4, 2)), label=r"(b) all to $C_M$")
    ax1.set_title(r"one allocation at $t=5$", fontsize=9, color=INK)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    ax2.plot(ages, ext_c, color=AQUA, ls=(0, (1, 1.5)), lw=1.9)
    ax2.set_title(r"(c) same rate every year from $t=5$", fontsize=9, color=INK)
    end_marker(ax2, 75, ext_c[-1], rf"$= \Delta C_M = {ext_c[-1]:,.0f}$".replace(",", "{,}"), dx=-6, dy=2)
    end_marker(ax1, 75, ext_b[-1], rf"$=\Delta C_M = {ext_b[-1]:.2f}$", dx=-6, dy=5)
    end_marker(ax1, 75, ext_a[-1], rf"$=\Delta C_M = {ext_a[-1]:.2f}$", dx=-6, dy=-12)
    ax1.plot([60], [ps["PS"]], "o", ms=3.5, color=INK, zorder=5)
    ax1.annotate(rf"$PS = {ps['PS']:.2f}$", (60, ps["PS"]), textcoords="offset points", xytext=(5, -10),
                 fontsize=8, color=INK)
    for ax in (ax1, ax2):
        ax.axvline(55 + PS_YEAR, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_xlim(55, 75.5)
        ax.set_ylim(0, None)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("age of A (entry age 55)")
    ax1.set_ylim(0, 1.3 * ext_b.max())
    ax2.set_ylim(0, 1.18 * ext_c.max())
    ax1.set_ylabel(r"extra policy value (EUR)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ps.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
