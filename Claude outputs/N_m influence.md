# The influence of $N_m$ (experiment analysis)

*Setup: minimize $\lVert W - H\rVert_F^2$ over unit-modulus phases $\phi$ (no gain), $H = H_{\mathrm{eq}}(\phi)$, via GD. Experiment ($n_t=n_r=3$, $p=9$): best at $N_m=64$, bad at $N_m=256$; $\lVert H\rVert_F$ grows with $N_m$ and drifts away from $\lVert W\rVert_F$. §11 turns this around: **choosing** $\lVert W\rVert=0.886\,N_m$ makes large $N_m$ help, passively.*

$w = \operatorname{vec}W$, $A = A_{\mathrm{eff}}$, $H \leftrightarrow A\phi$, so $\lVert W-H\rVert_F = \lVert w - A\phi\rVert_2$.

*(Equations are numbered on the right — refer to them by number.)*

---

## 1. The key inequality (rigorous, no assumptions)

Reverse triangle inequality:

$$\lVert W - H\rVert_F \ \ge\ \big|\,\lVert W\rVert_F - \lVert H\rVert_F\,\big|. \tag{1}$$

**The error is at least the gap between the norms.** Direction quality cannot help if the magnitudes don't match.

---

## 2. Exact decomposition — magnitude + direction (law of cosines)

The reverse triangle is one half of an exact identity. With cosine similarity $\cos\theta = \operatorname{Re}\langle W,H\rangle_F / (\lVert W\rVert_F\lVert H\rVert_F)$:

$$\lVert W-H\rVert_F^2 = \lVert W\rVert_F^2 + \lVert H\rVert_F^2 - 2\lVert W\rVert_F\lVert H\rVert_F\cos\theta. \tag{2}$$

Rearranged into the two error sources:

$$\lVert W-H\rVert_F^2 = \underbrace{\big(\lVert W\rVert_F-\lVert H\rVert_F\big)^2}_{\text{magnitude gap}} \;+\; \underbrace{2\,\lVert W\rVert_F\lVert H\rVert_F\,(1-\cos\theta)}_{\text{direction penalty}}. \tag{3}$$

- magnitude gap $=0 \iff \lVert H\rVert_F=\lVert W\rVert_F$;
- direction penalty $=0 \iff \cos\theta=1$ (aligned).

**Key reading.** Once the magnitudes match ($\lVert H\rVert_F=\lVert W\rVert_F$), the first term vanishes and

$$\lVert W-H\rVert_F^2 = 2\,\lVert W\rVert_F^2\,(1-\cos\theta). \tag{4}$$

So **all that is left to cancel is the cosine** — the direction. That is exactly why the gain helps: it forces the magnitude match, reducing the whole problem to driving $\cos\theta\to1$.

(Gain-optimal value: minimizing over $\alpha$ gives $\lVert\alpha H\rVert_F=\lVert W\rVert_F\cos\theta$ and $\min_\alpha\lVert W-\alpha H\rVert_F^2 = \lVert W\rVert_F^2\,\sin^2\theta$.)

---

## 3. The magnitude scale of $H$ — two cases

Start from the squared norm and split diagonal from cross terms:

$$\lVert H\rVert_F^2 = \Big\lVert\sum_k\phi_k\mathbf a_k\Big\rVert^2 = \sum_k\lVert\mathbf a_k\rVert^2 + \sum_{k\ne l}\phi_k\bar\phi_l\langle\mathbf a_l,\mathbf a_k\rangle, \tag{5}$$

with $\lVert\mathbf a_k\rVert^2 = \lVert\mathbf h_{1,k}\rVert^2\lVert\mathbf h_{2,k}\rVert^2 \approx N_tN_r = p$.

**Incoherent (raw cascade) — random/generic $\phi$.** Cross terms average to $\approx 0$; only the diagonal survives:

$$\lVert H\rVert_F \approx \sqrt{\textstyle\sum_k\lVert\mathbf a_k\rVert^2} = \sqrt{N_m\,p} = \sqrt{N_tN_r N_m}. \tag{6}$$

Energies add in quadrature → grows $\propto\sqrt{N_m}$. **This is what the experiment measures** ($\approx 24$ at $N_m{=}64$, $\approx 44$–$48$ at $256$).

**Coherent extreme — fully aligned to one direction $\hat w$.** Choose $\phi_k$ so every term projects positively onto $\hat w$; the $\hat w$-component is

$$\sum_k|\langle\hat w,\mathbf a_k\rangle| \approx 0.886\,N_m, \qquad 0.886 = \tfrac{\sqrt\pi}{2} = \mathbb E|\mathcal{CN}(0,1)|, \tag{7}$$

all $N_m$ terms in phase → grows $\propto N_m$ ($\approx 57$ at $N_m{=}64$).

**Which one is operative.** The $\lVert W-H\rVert$-minimizing solver does **not** reach the coherent extreme — that overshoots a fixed $W$ badly ($57 \gg \lVert W\rVert$). It sits near the **incoherent scale** $\sqrt{N_tN_rN_m}$ and must **cancel** it down to $\lVert W\rVert$. So the operative raw magnitude is

$$\lVert H\rVert_{\text{raw}} \approx \sqrt{N_tN_rN_m} \quad(\propto\sqrt{N_m}), \tag{8}$$

and (7)'s $0.886\,N_m$ is only the aligned upper extreme.

**Both cases are just the two values of the cross term in (5).** Split $\lVert H\rVert^2$ into the phase-independent diagonal and the phase-controlled cross:

$$\lVert H\rVert^2 = \underbrace{\sum_k\lVert\mathbf a_k\rVert^2}_{=\,N_m p\ \text{(fixed)}} \;+\; \underbrace{\sum_{k\ne l}\phi_k\bar\phi_l\langle\mathbf a_l,\mathbf a_k\rangle}_{\text{cross (phases control)}}. \tag{8'}$$

- **random $\phi$:** cross $\approx 0 \Rightarrow \lVert H\rVert=\sqrt{N_m p}$ — the raw cascade (6).
- **matched $\phi$:** cross $\approx (0.886\,N_m)^2 \Rightarrow \lVert H\rVert=\sqrt{N_m p + (0.886\,N_m)^2}\approx 0.886\,N_m$ — the aligned extreme (7).

The matched-$\phi$ value $(0.886\,N_m)^2$ is shown in **§10**: the aligned (parallel) component has amplitude $\lVert H_\parallel\rVert=\sum_k|b_k|\approx 0.886\,N_m$ (16), giving $\lVert H\rVert^2=\lVert H_\parallel\rVert^2+\lVert H_\perp\rVert^2=(0.886\,N_m)^2+N_m p$ (17). Matching term-by-term against (8′) identifies the cross with the aligned energy: $\text{cross}=\lVert H_\parallel\rVert^2\approx(0.886\,N_m)^2$.

So $0.886\,N_m$ is the **amplitude** $\lVert H_\parallel\rVert=\sqrt{\text{cross}}$; the cross *energy* is its square $(0.886\,N_m)^2$.

---

## 4. Why the error grows — the cancellation factor $\kappa$

The raw cascade (8) is $\lVert H\rVert_{\text{raw}} \approx \sqrt{N_tN_rN_m}$, and the solver must **cancel** it down to the fixed $\lVert W\rVert_F$. The amount of cancellation needed is

$$\kappa \ \triangleq\ \frac{\lVert H\rVert_{\text{raw}}}{\lVert W\rVert_F} \ =\ \frac{\sqrt{N_tN_rN_m}}{\lVert W\rVert_F}. \tag{9}$$

By the reverse triangle (1), if the solver only partially cancels — leaving $\lVert H\rVert_F$ between $\lVert W\rVert_F$ and the raw scale — then $\lVert W - H\rVert_F \ge |\lVert H\rVert_F - \lVert W\rVert_F|$. Larger $N_m \Rightarrow$ larger $\kappa \Rightarrow$ deeper cancellation $\Rightarrow$ harder for the solver (§5) $\Rightarrow$ bigger residual. The failure is not overshoot *per se* but **uncancelled raw energy**.

**Three regimes** (confirmed by experiment):

| regime | $\kappa$ | what happens |
|---|---|---|
| underfit | $\kappa < 1$ | raw cascade below $\lVert W\rVert$; too few elements / $N_m$ near $2p$ — can't build & align |
| **sweet spot** | $\kappa \approx 1.5\text{–}2.5$ | modest cancellation, enough DOF — solver succeeds, more $N_m$ helps |
| overshoot | $\kappa \gg 1$ | must destroy most of the energy — solver stalls, residual grows |

**Example (Exp 1, $p=9$, $\lVert W\rVert=6.82$):** $N_m{=}64 \Rightarrow \sqrt{9\cdot64}=24$, $\kappa=3.5$ → residual $0.10$ ✓. $N_m{=}256 \Rightarrow 48$, $\kappa=7.0$ → residual $0.61$ ✗ (the tail that won't cancel).

---

## 5. Why GD can't escape it

To reach $W$ the phases must cancel the raw energy (8) down to $\lVert W\rVert_F$ — the factor $\kappa$ of (9) grows $\propto\sqrt{N_m}$. The cancelling $\phi$ is a needle in the non-convex torus, and the deeper the cancellation (larger $\kappa$) the harder GD finds it. The global min is still $\approx 0$ for large $N_m$ ($w\in\mathcal I$), but **local GD doesn't reach it** at large $\kappa$ — it stalls with an uncancelled tail (Exp 1: $\lVert\tilde H\rVert\approx 2.4$ that won't go to $0$), so $\lVert H\rVert_F$ stays above $\lVert W\rVert_F$ and the residual grows.

---

## 6. The fix — a scalar gain $\alpha$

Let $\alpha$ absorb the magnitude. From (3), the optimal $\alpha$ zeroes the magnitude gap and leaves only the direction penalty:

$$\min_{\alpha}\lVert W - \alpha H\rVert_F^2 = \lVert W\rVert_F^2\,\sin^2\theta \approx \lVert W\rVert_F^2\,\frac{p}{N_m} \ \to\ 0, \qquad \alpha_\star = \frac{\langle H,W\rangle_F}{\lVert H\rVert_F^2}. \tag{10}$$

| | no gain | with gain $\alpha$ |
|---|---|---|
| $\lVert W-H\rVert_F$ vs $N_m$ | grows (uncancelled $\sqrt{N_tN_rN_m}$) | shrinks $\propto \sqrt{p/N_m}$ |
| job of the phases | aim **and** cancel magnitude (hard) | only aim (easy) |

**Same $\phi$, opposite trends** — the only difference is whether the $N_m$-scale magnitude is corrected.

---

## 7. Consistency floor on $\lVert W\rVert$ (from $N_m \ge 2p$)

If the target is trained with the **offline normalization** $\lVert W\rVert_F = \sqrt{N_m\,p}$, then $N_m \ge 2p$ forces a floor on the target norm:

$$\lVert W\rVert_F = \sqrt{N_m\,p} \ \ge\ \sqrt{2p\cdot p} \ =\ \sqrt2\,p. \tag{11}$$

So the smallest valid surface ($N_m = 2p$) already demands $\lVert W\rVert_F \ge \sqrt2\,p \approx 1.41\,p$.

**Caveat — a floor, but $\kappa$ still drifts.** The $\sqrt2\,p$ floor places you at $\kappa=1$ at the minimum surface $N_m=2p$ (there $\lVert W\rVert_F$ equals the raw cascade). For **fixed** $\lVert W\rVert_F$ and growing $N_m$, the raw cascade grows $\propto\sqrt{N_m}$, so $\kappa$ (9) sweeps **up** through the sweet spot and eventually into overshoot — exactly Exp 2 (rise to $N_m\approx1536$, then decline at $2048$). So the floor keeps you from starting underfit, but is not a cure; the magnitude *fix* is still the gain $\alpha$ (§6), which removes $\kappa$ from the picture entirely.

---

## 8. Tomorrow — things to try / check

1. **Post-hoc gain (no retraining).** For each trained $\phi$, compute $\alpha_\star = \langle A\phi, w\rangle / \lVert A\phi\rVert^2$ and measure $\lVert w - \alpha_\star A\phi\rVert$. **Prediction: $N_m=256$ now beats $N_m=64$**, error $\propto \sqrt{p/N_m}$. (Decisive test.)
2. **Plot** $\lVert H\rVert_F$ vs $N_m$ — confirm the raw $\approx\sqrt{N_tN_rN_m}$ line (6), the *solved* $\lVert H\rVert_F$ vs $\lVert W\rVert_F$, and $\cos\theta$ vs $N_m$ separately.
3. **Train with the gain:** add $\alpha$ as a learnable scalar (or solve it in closed form each step), minimize $\lVert W-\alpha A\phi\rVert^2$. Should make $N_m$ help monotonically.
4. If you want **passive (no gain)** to improve with $N_m$: GD must find the cancelling $\phi$. The solution *exists* for large $N_m$ ($w\in\mathcal I$) — vanilla GD just can't reach it. **Change the optimization problem (§9).**

---

## 9. Changing the optimization problem (the promising direction)

Vanilla GD on $\lVert W - A\phi\rVert^2$ overshoots because it fixes direction before cancelling magnitude (§5). For large $N_m$ feasibility is fine ($w\in\mathcal I$) — the issue is purely that GD doesn't *reach* the cancelling $\phi$. So reshape the problem so a solver can.

**It is a Unimodular Quadratic Program (UQP).** Drop the constant $\lVert w\rVert^2$:

$$\min_{|\phi_k|=1}\ \phi^H G\,\phi \;-\; 2\operatorname{Re}(\phi^H b), \qquad G = A^H A \succeq 0,\quad b = A^H w. \tag{12}$$

A quadratic objective with unit-modulus constraints — plain GD is the *weakest* tool for it. Better options, cheapest first:

1. **Riemannian optimization on the torus manifold.** $\{|\phi_k|=1\}$ is a product of unit circles — a smooth manifold. Riemannian CG / trust-region (retract onto $|\phi_k|=1$ each step) respects that geometry and escapes the overshoot basins that trap projected GD. *Highest value for least effort.*
2. **Magnitude penalty.** Minimize $\lVert W - A\phi\rVert^2 + \mu\,\lVert A\phi\rVert^2$ (or $+\mu(\lVert A\phi\rVert-\lVert W\rVert)^2$). Pushes the output energy down toward $\lVert W\rVert$, steering descent into the *cancelling* region. Anneal $\mu$.
3. **Semidefinite relaxation (SDR).** Lift $\Phi=\phi\phi^H\succeq0$, $\Phi_{kk}=1$, drop rank-1, solve the SDP, randomize/round. Strong solution + near-optimality certificate.
4. **Majorization–minimization (MM).** Closed-form iterative UQP updates that monotonically decrease the objective — often far better than GD.
5. **Scale-free + gain (easy hybrid).** Maximize $\cos\theta = \operatorname{Re}(\phi^H b)/(\lVert w\rVert\,\lVert A\phi\rVert)$ (ignores magnitude), then apply $\alpha$. The cosine-similarity route — sidesteps overshoot by construction.

**The honest boundary.** Changing the optimizer changes whether GD *finds* a solution — not whether one *exists*. If $w\notin\mathcal I$ no solver reaches zero; that is the no-holes question (**caveat.md**), separate from optimization. But for large $N_m$ with $w$ in the interior, a UQP-aware solver *should* recover $\lVert w - A\phi\rVert\to 0$ where GD fails.

---

## 10. Aside — maximizing cosine similarity (where $0.886\,N_m$ comes from)

This is a **different objective** from minimizing $\lVert W-H\rVert^2$ (§1–§5). It is the one where $0.886\,N_m$ is the natural magnitude, and it is the first step of the gain route. From scratch:

**Objective — align $H$ with the target direction $\hat w = W/\lVert W\rVert$:**

$$\cos\theta = \frac{\operatorname{Re}\langle\hat w, H\rangle}{\lVert H\rVert}, \qquad H=\sum_k\phi_k\mathbf a_k. \tag{13}$$

**Step 1 — best phases (matched filter).** Let $b_k \triangleq \langle\hat w,\mathbf a_k\rangle$ (one column's projection onto $\hat w$). The numerator is linear in the phases, $\operatorname{Re}\langle\hat w,H\rangle=\sum_k\operatorname{Re}(\phi_k b_k)$, maximized by $\phi_k=\bar b_k/|b_k|$:

$$\max_{|\phi_k|=1}\operatorname{Re}\langle\hat w,H\rangle = \sum_{k=1}^{N_m}|b_k|. \tag{14}$$

**Step 2 — size of that sum (the 0.886).** Each $b_k$ is one complex number with $\mathbb E|b_k|^2=\hat w^H\mathbb E[\mathbf a_k\mathbf a_k^H]\hat w=1$, so $b_k\approx\mathcal{CN}(0,1)$, and the mean magnitude of such a variable is

$$\mathbb E|b_k| = \tfrac{\sqrt\pi}{2}\approx 0.886. \tag{15}$$

*Caveat — $b_k$ is not actually Gaussian; $0.886$ is the large-$p$ value.* Each column $\mathbf a_k=\mathbf h_{1,k}\otimes\mathbf h_{2,k}$ has product-of-Gaussian ("Bessel"-$K_0$) entries, so $b_k=\hat{\mathbf h}_{2,k}^H\hat W\overline{\mathbf h}_{1,k}$ is a **Gaussian scale-mixture**, $b_k\mid\mathbf h_{1,k}\sim\mathcal{CN}(0,s^2)$ with random scale $s=\lVert\hat W\overline{\mathbf h}_{1,k}\rVert$ — heavier-tailed than Gaussian (for $p=1$ it *is* the Bessel product). Two facts follow:

$$\mathbb E|b_k|^2 = 1 \ \text{(exact, any }p), \qquad \mathbb E|b_k| = \tfrac{\sqrt\pi}{2}\,\mathbb E[s] \ \le\ 0.886, \quad \mathbb E[s]\xrightarrow[\,p=N_tN_r\to\infty\,]{}1. \tag{15'}$$

So $\mathbb E|b_k|^2=1$ — the backbone of (17),(21) — is **distribution-free**, while the sharp $0.886$ is the **Jensen ceiling**, reached only as $p=N_tN_r$ grows (the scale $s$ concentrates to $1$). It depends on $N_tN_r$, **not on $N_m$**: $b_k$ is per-column: $N_tN_r$ sets the per-term constant $\to 0.886$, and $N_m$ only **counts** the terms below.

Summing $N_m$ of them:

$$\sum_{k=1}^{N_m}|b_k| \approx 0.886\,N_m. \tag{16}$$

So **$0.886=\sqrt\pi/2$ = mean magnitude of one column's projection; $\times N_m$ = the aligned shadow.**

**Step 3 — size of $\lVert H\rVert$ at this config.** Matched phases align the $\hat w$-component but leave the perpendicular parts with random phases (they don't cancel).

*Per column (Pythagoras), the energy $p$ splits into the aligned slice and the rest:*

$$\lVert\mathbf a_{k,\perp}\rVert^2 = \underbrace{\lVert\mathbf a_k\rVert^2}_{=\,p} - \underbrace{|b_k|^2}_{=\,1} = p-1. \tag{16'}$$

So the parallel part adds **coherently** to $0.886\,N_m$, and the perpendicular parts add **incoherently** (cross terms cancel) to $\sqrt{\sum_k\lVert\mathbf a_{k,\perp}\rVert^2}=\sqrt{N_m(p-1)}\approx\sqrt{N_m p}$. By Pythagoras:

$$\lVert H\rVert \approx \sqrt{(0.886\,N_m)^2 + N_m\,p} \ \approx\ 0.886\,N_m \quad(N_m\gg p). \tag{17}$$

**Step 4 — the cosine.**

$$\cos\theta \approx \frac{0.886\,N_m}{\sqrt{(0.886\,N_m)^2+N_m p}} = \frac{1}{\sqrt{1+p/(0.785\,N_m)}} \ \xrightarrow[N_m\to\infty]{}\ 1. \tag{18}$$

So maximizing cosine lands at **$\lVert H\rVert\approx 0.886\,N_m$, $\cos\theta\approx 1$** (gap $1-\cos\theta\approx p/(1.57\,N_m)$).

**Why it matters / how it connects.**
- This is the **beamforming / matched-filter** solution — align, ignore magnitude.
- It is the **first step of the gain route**: land at $\lVert H\rVert\approx0.886\,N_m$, $\cos\theta\approx1$, then rescale by $\alpha=\lVert W\rVert/(0.886\,N_m)$ down to $\lVert W\rVert$; error $\to\lVert W\rVert\sin\theta\approx\lVert W\rVert\sqrt{p/N_m}$.
- It is **NOT** what minimizing $\lVert W-H\rVert^2$ does (§1–§5): there the magnitude penalty forbids $\lVert H\rVert=0.886\,N_m\gg\lVert W\rVert$, so the solver cancels down to $\lVert W\rVert$ and $0.886\,N_m$ never appears.

**One-line:** $0.886\,N_m=(\text{mean projection }\sqrt\pi/2)\times N_m$ is the magnitude of the cosine-maximizing (aligned) $H$ — central to the cosine/gain route, absent from the passive $\lVert W-H\rVert$ minimization.

---

## 11. The passive win — set $\lVert W\rVert = 0.886\,N_m$ (no gain, for $N_m\gg p$)

§10 maximizes the cosine and then needs a gain $\alpha$ to shrink $\lVert H\rVert\approx0.886\,N_m$ down to $\lVert W\rVert$. **Skip the gain by choosing the target norm to equal the aligned magnitude.** Set

$$\lVert W\rVert_F = 0.886\,N_m. \tag{19}$$

Then the matched filter of §10 is *already magnitude-matched* — the aligned $H$ has the right length by construction. The leftover is only the perpendicular energy of (17):

$$\lVert W-H\rVert_F^2 \;=\; \underbrace{(\lVert W\rVert-0.886\,N_m)^2}_{=\,0\ \text{by (19)}} \;+\; \underbrace{N_m\,p}_{\perp\ \text{part, from (17)}} \;=\; N_m\,p. \tag{20}$$

So the **relative** error is

$$\frac{\lVert W-H\rVert_F}{\lVert W\rVert_F} \;=\; \frac{\sqrt{N_m\,p}}{0.886\,N_m} \;=\; 1.13\,\sqrt{\frac{p}{N_m}} \;\xrightarrow[N_m\gg p]{}\; 0. \tag{21}$$

**This is a genuine gain-free result.** The matched filter (one closed-form phase choice, §10 Step 1 — no cancellation, no UQP, no holes) drives the error to zero *relative to the target*, purely by growing $N_m$:

- **direction:** aligned (easy, closed form, $\phi_k=\bar b_k/|b_k|$);
- **magnitude:** already right, because $\lVert W\rVert$ was *set* to the aligned scale $0.886\,N_m$;
- **leftover:** only $N_m\,p$, which is small next to $\lVert W\rVert^2=0.785\,N_m^2$ when $N_m\gg p$.

It achieves the **same $\sqrt{p/N_m}$ rate as the gain route** (§6, §10) — but the gain route rescales *any* $\lVert W\rVert$, whereas here you *pick* $\lVert W\rVert$ so no rescale is needed.

**The one condition: $N_m\gg p$, i.e. $\lVert W\rVert\gg p$.** Since $\lVert W\rVert=0.886\,N_m$, requiring $N_m\gg p$ is the same as $\lVert W\rVert\gg p$. This is exactly why Exp 2 at its matched point was still poor: there $N_m\approx226\approx1.77\,p$ — *not* $\gg p$ — so (21) gives $1.13\sqrt{p/N_m}\approx0.75$, not small. To cash in the result you need a large-norm teacher ($\lVert W\rVert\gg p$) and the correspondingly large $N_m=\lVert W\rVert/0.886$.

**Contrast with §4.** For a **fixed** $\lVert W\rVert$, growing $N_m$ raises $\kappa$ (9) and hurts (the raw cascade $\sqrt{N_tN_rN_m}$ outruns $\lVert W\rVert$). Here $\lVert W\rVert$ **grows with** $N_m$ along the aligned line $0.886\,N_m$, so $\kappa$ never blows up and large $N_m$ *helps*. Same machinery, opposite sign — set by whether $\lVert W\rVert$ tracks $N_m$ or is pinned.

---

### One-line takeaway

Law of cosines (3): $\lVert W-H\rVert_F^2 = (\lVert W\rVert_F-\lVert H\rVert_F)^2 + 2\lVert W\rVert_F\lVert H\rVert_F(1-\cos\theta)$. The raw cascade (6) $\lVert H\rVert_F\approx\sqrt{N_tN_rN_m}$ must be **cancelled** to $\lVert W\rVert_F$ (factor $\kappa$ (9) $\propto\sqrt{N_m}$); the deeper the cancellation the more the solver fails, so the residual grows. Match the magnitudes (one gain $\alpha$, (10)) and only the **cosine** remains — error $\to\lVert W\rVert_F\sqrt{p/N_m}\to0$.
