# Understanding $\lVert w - A\phi\rVert^2$

Deterministic, no expectations, no gain. $w$ is a fixed target; $A=[\,\mathbf a_1\cdots\mathbf a_{N_m}\,]$; $|\phi_k|=1$.

## Exact expansion

With $b_k \triangleq \langle \mathbf a_k, w\rangle$ and Gram matrix $G=A^HA$ ($G_{kl}=\mathbf a_k^H\mathbf a_l$):

$$\lVert w - A\phi\rVert^2 = \underbrace{\lVert w\rVert^2}_{\text{fixed}} \;-\; \underbrace{2\sum_k \operatorname{Re}(\phi_k \bar b_k)}_{\text{cross (linear in }\phi)} \;+\; \underbrace{\sum_k \lVert \mathbf a_k\rVert^2}_{\text{diagonal energy}} \;+\; \underbrace{\sum_{k\ne l}\bar\phi_k\phi_l G_{kl}}_{\text{interference }(\pm)}.$$

## Sizes (entries are $O(1)$)

| piece | size |
|---|---|
| $\lVert \mathbf a_k\rVert^2 = \lVert \mathbf h_{1,k}\rVert^2\lVert \mathbf h_{2,k}\rVert^2$ | $\approx N_tN_r = p$ |
| diagonal energy $\sum_k\lVert \mathbf a_k\rVert^2$ | $\approx N_m\,p = N_m N_rN_t$ |
| cross term (best-aligned $\phi$) | $\approx \lVert w\rVert\, N_m$ |
| interference $\sum_{k\ne l}\bar\phi_k\phi_l G_{kl}$ | phase-controlled, $\pm$ |

## The point

**Blind $\phi$ baseline** (cross and interference $\approx 0$):

$$\lVert w - A\phi\rVert^2 \approx \lVert w\rVert^2 + N_m\,p.$$

Since $N_m p \gg \lVert w\rVert^2$, the output's *default* energy swamps the target — **this is the worry.** The phases must fight it.

**But the energy is a dial, not a floor.** As $\phi$ varies,

$$\lVert A\phi\rVert \ \in\ [\,0,\ \textstyle\sum_k\lVert\mathbf a_k\rVert\,] \approx [\,0,\ N_m\sqrt p\,],$$

with $N_m p$ only the *typical* (incoherent) value. The interference term is the lever: aligned $\to$ overshoot ($\sim N_m\sqrt p$), destructive $\to$ cancels down toward $0$.

## What the minimizer does

$$\min_\phi \lVert w - A\phi\rVert^2 = \operatorname{dist}(w,\mathcal I)^2, \qquad \mathcal I=\{A\phi:|\phi_k|=1\}.$$

To reach $0$ the optimal $\phi$ must, with one phase vector:

1. **cancel magnitude** — destructive interference pulls $\lVert A\phi\rVert$ from the default $\sim\!\sqrt{N_m p}$ down to the fixed $\lVert w\rVert$;
2. **point correctly** — align the surviving part with $w/\lVert w\rVert$.

Whether such $\phi$ hits $w$ *exactly* is the feasibility question $w\in\mathcal I$ (the "no holes" step).

## One line

$$\lVert w-A\phi\rVert^2 = \lVert w\rVert^2 \;-\; \underbrace{2\sum_k\operatorname{Re}(\phi_k\bar b_k)}_{\text{aim at }w,\ \le\,\lVert w\rVert N_m} \;+\; \underbrace{\sum_k\lVert\mathbf a_k\rVert^2 + \sum_{k\ne l}\bar\phi_k\phi_l G_{kl}}_{\lVert A\phi\rVert^2\ \in\ [0,\ N_m^2 p]}.$$

The $N_m p$ default energy is real but **cancellable**; hitting a fixed $w$ means cancelling it down to $\lVert w\rVert$ and aiming the remainder — both from one $\phi$.
