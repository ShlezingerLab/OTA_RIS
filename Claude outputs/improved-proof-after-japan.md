# Improved Proof — After Japan

*A simpler, step-by-step rebuild of the synthesis proof. We start with the convex-hull part and add pieces as we go.*

---

## 1. Setup

Let $N_t$ transmit antennas, $N_r$ receive antennas, $N_m$ metasurface elements, and operator dimension

$$p \triangleq N_r N_t.$$

Channels $H_1 \in \mathbb{C}^{N_m \times N_t}$, $H_2 \in \mathbb{C}^{N_r \times N_m}$ (i.i.d. Rayleigh). The surface applies a phase vector $\boldsymbol\phi = (\phi_1,\dots,\phi_{N_m})$ and realizes

$$H_{\mathrm{eq}}(\boldsymbol\phi) = H_2 \operatorname{diag}(\boldsymbol\phi) H_1.$$

Vectorizing ($\mathbf w = \operatorname{vec} W$, $\mathbf a_k = \mathbf h_{1,k} \otimes \mathbf h_{2,k}$):

$$\operatorname{vec} H_{\mathrm{eq}}(\boldsymbol\phi) = A_{\mathrm{eff}} \boldsymbol\phi = \sum_{k=1}^{N_m} \phi_k \mathbf a_k, \qquad A_{\mathrm{eff}} = [\,\mathbf a_1 \ \cdots \ \mathbf a_{N_m}\,] \in \mathbb{C}^{p \times N_m}.$$

Because $\lVert M \rVert_F = \lVert \operatorname{vec} M \rVert_2$, the synthesis cost is $\lVert \mathbf w - A_{\mathrm{eff}} \boldsymbol\phi \rVert_2$.

**Feasible set** — everything the surface can produce with unit-modulus phases:

$$\mathcal{I} \triangleq \Big\{ \sum_{k=1}^{N_m} \phi_k \mathbf a_k : |\phi_k| = 1 \Big\} \subset \mathbb{C}^p \cong \mathbb{R}^{D}, \qquad D \triangleq 2p.$$

---

## 2. Claim (free coefficients — no unit-modulus constraint)

**Claim.** If $N_m \ge p$ and the channels are generic, the *unconstrained* system has an exact solution.

Since $A_{\mathrm{eff}}$ (Khatri–Rao product) has full row rank $p$, its columns span $\mathbb{C}^p$, so $\operatorname{range}(A_{\mathrm{eff}}) = \mathbb{C}^p$ and $\mathbf w$ lies in the range. The minimum-norm solution

$$\mathbf u^\star = A_{\mathrm{eff}}^\dagger \mathbf w, \qquad A_{\mathrm{eff}} \mathbf u^\star = \mathbf w \quad(\text{zero error})$$

exists. **Catch:** the entries $u_k^\star$ are arbitrary complex numbers — they need **not** satisfy $|u_k^\star| = 1$. So this solution is not physically realizable by the surface; the whole remaining problem is the unit-modulus constraint, i.e. whether $\mathbf w \in \mathcal{I}$.

---

## 3. Lemma (membership test for the convex hull)

> **Lemma (supporting-hyperplane / membership test).** Let $C$ be a compact convex set and define its *support function*
> $$h_C(\mathbf c) = \max_{\mathbf x \in C} \langle \mathbf c, \mathbf x \rangle, \qquad \langle \mathbf c, \mathbf x\rangle = \operatorname{Re}(\mathbf c^H \mathbf x).$$
> Then for any point $\mathbf w$:
> $$\mathbf w \in C \iff \langle \mathbf c, \mathbf w\rangle \le h_C(\mathbf c) \ \ \text{for every unit direction } \mathbf c.$$

Here $\mathbf c$ is a **direction vector** (a probe), not a point of $C$. Idea: $h_C(\mathbf c)$ is how far $C$ reaches along $\mathbf c$; a point is inside $C$ iff it never out-reaches $C$ in any direction. Taking $C = \operatorname{conv}\mathcal{I}$ (compact, since $\mathcal{I}$ is the image of the torus), and using that $h_{\mathcal I} = h_{\operatorname{conv}\mathcal I}$, this is the tool to prove $\mathbf w \in \operatorname{conv}\mathcal{I}$.

---

## 4. Proof that $\mathbf w \in \operatorname{conv}\mathcal{I}$

**Step 1 — compute the reach.** The phases are free and independent, so the max splits term by term; aligning each $\phi_k$ to $\mathbf c^H \mathbf a_k$ gives its modulus:

$$h_{\mathcal I}(\mathbf c) = \max_{|\phi_k|=1} \operatorname{Re}\Big\langle \mathbf c, \sum_k \phi_k \mathbf a_k \Big\rangle = \sum_{k=1}^{N_m} |\langle \mathbf c, \mathbf a_k\rangle|.$$

**Step 2 — minimum reach is positive.** Define

$$\rho \triangleq \min_{\lVert \mathbf c\rVert = 1} h_{\mathcal I}(\mathbf c) = \min_{\lVert \mathbf c\rVert = 1} \sum_k |\langle \mathbf c, \mathbf a_k\rangle|.$$

Since the $\mathbf a_k$ span $\mathbb{C}^p$, no unit $\mathbf c$ is orthogonal to all of them, so $h_{\mathcal I}(\mathbf c) > 0$ for every $\mathbf c$; the minimum over the (compact) unit sphere is attained, so $\rho > 0$.

**Step 3 — short vectors pass every test.** Take any $\mathbf w$ with $\lVert \mathbf w\rVert \le \rho$. For every unit $\mathbf c$, Cauchy–Schwarz gives

$$\langle \mathbf c, \mathbf w\rangle \le \lVert \mathbf c\rVert\,\lVert \mathbf w\rVert = \lVert \mathbf w\rVert \le \rho \le h_{\mathcal I}(\mathbf c).$$

So $\mathbf w$ passes the membership test in all directions, hence $\mathbf w \in \operatorname{conv}\mathcal{I}$. As this holds for every such $\mathbf w$,

$$\boxed{\ \mathcal{B}(\mathbf 0, \rho) \subseteq \operatorname{conv}\mathcal{I}.\ }$$

---

## 5. The size of $\rho$ from $H_1, H_2$ statistics and $N_m$

$\rho$ is an exact number for a given channel, but its *typical* value follows a short chain from the fading statistics to $N_m$.

Fix a unit direction $\mathbf c$ and matricize it to $C \in \mathbb{C}^{N_r \times N_t}$ ($\operatorname{vec} C = \mathbf c$, $\lVert C\rVert_F = 1$).

**Step 1 — one term as a bilinear form.** Using $\mathbf a_k = \mathbf h_{1,k} \otimes \mathbf h_{2,k}$,

$$\langle \mathbf c, \mathbf a_k\rangle = \mathbf c^H \mathbf a_k = \mathbf h_{2,k}^H\, C\, \mathbf h_{1,k}^{*}.$$

Each term is a bilinear form in the two independent Gaussian vectors $\mathbf h_{1,k}, \mathbf h_{2,k}$.

**Step 2 — mean and variance (where the statistics enter).** The entries are i.i.d. zero-mean unit-variance, so $\mathbb{E}[\mathbf a_k] = \mathbf 0$ and

$$\mathbb{E}[\mathbf a_k \mathbf a_k^H] = \mathbb{E}[\mathbf h_{1,k}\mathbf h_{1,k}^H] \otimes \mathbb{E}[\mathbf h_{2,k}\mathbf h_{2,k}^H] = I_{N_t} \otimes I_{N_r} = I_p.$$

Hence each term is zero-mean with unit second moment:

$$\mathbb{E}\,\langle\mathbf c,\mathbf a_k\rangle = 0, \qquad \mathbb{E}\,|\langle\mathbf c,\mathbf a_k\rangle|^2 = \mathbf c^H I_p\, \mathbf c = \lVert \mathbf c\rVert^2 = 1.$$

This is the only place the fading model is used: i.i.d. unit-variance entries $\Rightarrow$ isotropic covariance $I_p$.

**Step 3 — mean modulus of one term.** A zero-mean, unit-second-moment complex term behaves like $\mathcal{CN}(0,1)$, for which $|\cdot|^2 \sim \mathrm{Exp}(1)$ and

$$\mathbb{E}\,|\langle\mathbf c,\mathbf a_k\rangle| = \Gamma(\tfrac32) = \frac{\sqrt\pi}{2} \approx 0.886.$$

**Step 4 — sum over the $N_m$ elements.** $h_{\mathcal I}(\mathbf c) = \sum_{k=1}^{N_m} |\langle\mathbf c,\mathbf a_k\rangle|$ is a sum of $N_m$ i.i.d. terms, so

$$\mathbb{E}\,h_{\mathcal I}(\mathbf c) = \frac{\sqrt\pi}{2}\,N_m,$$

and by the law of large numbers / concentration, $h_{\mathcal I}(\mathbf c) \approx \tfrac{\sqrt\pi}{2} N_m$ with high probability for each fixed $\mathbf c$.

**Step 5 — minimum over all directions.** An $\varepsilon$-net over the unit sphere plus a union bound makes the concentration *uniform* in $\mathbf c$ (the fluctuations are lower order in $N_m$), so the minimum is also pinned to the mean:

$$\rho = \min_{\lVert\mathbf c\rVert=1} h_{\mathcal I}(\mathbf c) \approx \frac{\sqrt\pi}{2}\,N_m \approx 0.886\,N_m.$$

**Chain in one line:** i.i.d. unit-variance $H_1, H_2$ $\Rightarrow$ $\mathbb{E}[\mathbf a_k\mathbf a_k^H] = I_p$ $\Rightarrow$ each term has mean modulus $\tfrac{\sqrt\pi}{2}$ $\Rightarrow$ sum of $N_m$ gives $\rho \approx 0.886\,N_m$.

---

## 6. From the hull $\operatorname{conv}\mathcal{I}$ into $\mathcal{I}$ itself

So far: $\mathcal{B}(\mathbf 0,\rho) \subseteq \operatorname{conv}\mathcal{I}$. But the surface realizes $\mathcal{I}$, not $\operatorname{conv}\mathcal{I}$, and $\mathcal{I} \subsetneq \operatorname{conv}\mathcal{I}$ (it is **not** convex). We want a ball *inside the real set*: $\mathcal{B}(\mathbf 0, R) \subseteq \mathcal{I}$, with $R < \rho$.

**Step B — closeness (Shapley–Folkman).** $\mathcal{I} = \mathcal{C}_1 \oplus \cdots \oplus \mathcal{C}_{N_m}$ is a Minkowski sum of circles $\mathcal{C}_k$ of radius $\lVert \mathbf a_k\rVert$. The theorem gives: every point of $\operatorname{conv}\mathcal{I}$ has a feasible point within

$$\Delta \triangleq \sqrt{2p}\,\max_k \lVert \mathbf a_k\rVert \approx \sqrt2\, N_r N_t \log N_m.$$

So for $\lVert \mathbf w\rVert \le \rho$, some $\boldsymbol\phi$ gives $\lVert \mathbf w - A_{\mathrm{eff}}\boldsymbol\phi\rVert \le \Delta$ — **approximate** synthesis (this part is fully rigorous).

**Step C — the exact interior ball.** Define the inner radius

$$R \triangleq \rho - \Delta \approx 0.886\, N_m - \sqrt2\, N_r N_t \log N_m.$$

*Target:* $\mathcal{B}(\mathbf 0, R) \subseteq \mathcal{I}$, which gives **exact** synthesis ($\lVert W - H_{\mathrm{eq}}\rVert_F = 0$) for every $\lVert W\rVert_F \le R$. One route: $\Phi(\boldsymbol\theta) = \sum_k \mathbf a_k e^{i\theta_k}$ reaches $\mathbf 0$ and is a submersion there (Jacobian spans $\mathbb{R}^{2p}$, which needs $N_m \ge 2p$), so by the open-mapping theorem a solid ball $\mathcal{B}(\mathbf 0, R) \subseteq \mathcal{I}$.

> **Caveat (important — this is the real gap).** Shapley–Folkman only says $\mathcal{I}$ is $\Delta$-*dense* in $\operatorname{conv}\mathcal{I}$: every point is **within $\Delta$** of a feasible point — "near," not "in." $\mathcal{I}$ could still have **tiny holes** (each smaller than $\Delta$) scattered *inside* $\mathcal{B}(\mathbf 0, R)$. So a given $\mathbf w$ with $\lVert\mathbf w\rVert \le R$ is only guaranteed within $\Delta$ of $\mathcal{I}$ (approximate), **not** inside it (exact), until those holes are ruled out. The ball being convex does **not** help — that is a property of the ball, not of $\mathcal{I}$. Ruling out holes inside the ball is exactly what the exact step (open mapping, or the Fourier/density route) must do. Until then, $R = \rho - \Delta$ is the right *radius*, but "$\mathcal{B}(\mathbf 0,R) \subseteq \mathcal{I}$" is an expectation, not yet a theorem.

**Picture (the sandwich).**

$$\mathcal{B}(\mathbf 0, R) \ \subseteq\ \mathcal{I} \ \subseteq\ \operatorname{conv}\mathcal{I} \ \supseteq\ \mathcal{B}(\mathbf 0, \rho), \qquad R \approx \rho - \Delta.$$

Both $\rho$ and $\Delta$ are explicit functions of $H_1, H_2, N_m$ (§5 for $\rho$; $\Delta$ from the column norms $\lVert \mathbf a_k\rVert^2 = \lVert\mathbf h_{1,k}\rVert^2\lVert\mathbf h_{2,k}\rVert^2$).

---

*Next: the "no-holes" step itself — see the companion file **fourier-proof.md** for the characteristic-function / density route that closes the caveat.*
