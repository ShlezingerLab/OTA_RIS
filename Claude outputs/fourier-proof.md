# Fourier Proof — No Holes via the Density

*A self-contained route to the exact interior ball. It replaces the open-mapping steps: instead of "reach the origin + Jacobian + open mapping," we show directly that the feasible set has no holes inside a ball, by proving a probability density is positive there.*

Companion to **improved-proof-after-japan.md** (which sets up the problem and proves $\mathcal{B}(\mathbf 0,\rho)\subseteq\operatorname{conv}\mathcal{I}$). This file does the final step: $\mathcal{B}(\mathbf 0,R)\subseteq\mathcal{I}$.

---

## 0. What we want

The feasible set is

$$\mathcal{I} = \Big\{ \sum_{k=1}^{N_m} \phi_k \mathbf a_k : |\phi_k| = 1 \Big\} \subset \mathbb{C}^p \cong \mathbb{R}^{D}, \qquad D = 2p.$$

**Goal.** Find $R > 0$ (a function of $H_1, H_2, N_m$) such that

$$\mathcal{B}(\mathbf 0, R) \subseteq \mathcal{I} \quad\Longrightarrow\quad \text{every } \lVert \mathbf w\rVert \le R \text{ is synthesized exactly.}$$

---

## 1. Randomize the phases

Let $\theta_1,\dots,\theta_{N_m}$ be i.i.d. uniform on $[0,2\pi)$, and form the random vector

$$X = \sum_{k=1}^{N_m} \mathbf a_k\, e^{i\theta_k} \in \mathbb{C}^p.$$

The **set of values $X$ can take is exactly $\mathcal{I}$** — it is the support of the distribution of $X$.

---

## 2. Key equivalence: "no holes" = "positive density"

Let $p_X$ be the probability density of $X$ (as a vector in $\mathbb{R}^D$). Then

$$p_X(\mathbf x) > 0 \ \text{ for all } \lVert \mathbf x\rVert \le R \quad\Longrightarrow\quad \mathcal{B}(\mathbf 0, R) \subseteq \mathcal{I}.$$

**Why.** A point of strictly positive density lies in the support of $X$; the support is contained in the closure of $\mathcal{I}$; and $\mathcal{I}$ is compact (the continuous image of the torus $\mathbb{T}^{N_m}$), hence closed, so $\mathrm{supp}(X) \subseteq \mathcal{I}$. If the density is positive on the whole open ball, that ball lies in the support, hence in $\mathcal{I}$.

So the entire "no holes" question becomes: **is the density of $X$ positive throughout $\mathcal{B}(\mathbf 0,R)$?**

---

## 3. The density via Fourier (characteristic function)

Because the phases are independent, the characteristic function of $X$ factorizes. Averaging $e^{i r\cos\theta}$ over a uniform phase gives the Bessel function $J_0$:

$$\varphi_X(\boldsymbol\xi) = \mathbb{E}\, e^{i\langle \boldsymbol\xi, X\rangle} = \prod_{k=1}^{N_m} \mathbb{E}\, e^{i\langle \boldsymbol\xi,\, \mathbf a_k e^{i\theta_k}\rangle} = \prod_{k=1}^{N_m} J_0\big(|\langle \boldsymbol\xi, \mathbf a_k\rangle|\big).$$

By Fourier inversion, the density is

$$\boxed{\ p_X(\mathbf x) = \frac{1}{(2\pi)^{D}} \int_{\mathbb{R}^{D}} e^{-i\langle \boldsymbol\xi, \mathbf x\rangle} \prod_{k=1}^{N_m} J_0\big(|\langle \boldsymbol\xi, \mathbf a_k\rangle|\big)\, d\boldsymbol\xi.\ }$$

This is the object to show is positive on the ball. Note it is built entirely from the channel directions $\mathbf a_k$ — i.e. from $H_1, H_2$.

---

## 4. Why it should be positive (local central limit theorem)

$X$ is a sum of $N_m$ independent, bounded, zero-mean terms, so it behaves like a Gaussian.

- **Mean:** $\mathbb{E}[X] = \mathbf 0$.
- **Covariance:** cross terms vanish ($\mathbb{E}[e^{i(\theta_k-\theta_l)}]=0$ for $k\ne l$), so

$$\mathbb{E}[X X^H] = \sum_{k=1}^{N_m} \mathbf a_k \mathbf a_k^H = A_{\mathrm{eff}} A_{\mathrm{eff}}^H \approx N_m\, I_p,$$

and the pseudo-covariance $\mathbb{E}[X X^T] = \sum_k \mathbf a_k \mathbf a_k^T\, \mathbb{E}[e^{2i\theta_k}] = 0$, so $X$ is a **proper** complex vector.

- **Local CLT:** for large $N_m$, $X \approx \mathcal{CN}(\mathbf 0,\, A_{\mathrm{eff}} A_{\mathrm{eff}}^H)$, whose density

$$p_{\mathrm{Gauss}}(\mathbf x) = \frac{1}{\pi^p \det(A_{\mathrm{eff}}A_{\mathrm{eff}}^H)} \exp\!\big(-\mathbf x^H (A_{\mathrm{eff}}A_{\mathrm{eff}}^H)^{-1} \mathbf x\big)$$

is **strictly positive everywhere.** A Gaussian has no holes. The spread is set by the covariance, $\mathbb{E}\lVert X\rVert^2 = \mathrm{tr}(A_{\mathrm{eff}}A_{\mathrm{eff}}^H) = \sum_k\lVert\mathbf a_k\rVert^2 \approx N_m p$, so the density is appreciable and positive over a region of radius $\sim \sqrt{N_m p}$ around $\mathbf 0$.

So the picture is: **the random walk $X$ of $N_m$ rotated vectors has a smooth, bump-shaped, strictly positive density near the origin — which is exactly "no holes."**

---

## 5. The one lemma that does the work

Everything reduces to making Step 4 rigorous and quantitative:

> **Lemma (density positivity).** There is $R = R(H_1,H_2,N_m) > 0$ such that
> $$p_X(\mathbf x) > 0 \quad \text{for all } \lVert \mathbf x\rVert \le R.$$

Proving it means controlling the inversion integral in §3:

1. **Integrability / tail decay.** Each $|J_0(r)| \le 1$, and $|J_0(r)| \le \sqrt{2/(\pi r)}$ for large $r$, so the product $\prod_k J_0(|\langle\boldsymbol\xi,\mathbf a_k\rangle|)$ decays as $|\boldsymbol\xi|$ grows (more factors away from their peak). One must show it is integrable over $\mathbb{R}^D$, so the density exists and is continuous.

2. **Gaussian main term + controlled correction.** Split the integral into a low-frequency part (where $\prod J_0 \approx$ the Gaussian characteristic function $e^{-\frac12 \boldsymbol\xi^H A_{\mathrm{eff}}A_{\mathrm{eff}}^H \boldsymbol\xi}$, giving the positive Gaussian density) and a high-frequency remainder. A quantitative local-CLT / Edgeworth–Berry–Esseen bound shows the remainder is smaller than the Gaussian value on $\mathcal{B}(\mathbf 0, R)$, so the total stays positive.

The radius $R$ is then determined by *how far from the origin the Gaussian term still dominates the correction* — a bound in terms of $A_{\mathrm{eff}}A_{\mathrm{eff}}^H$ (its smallest eigenvalue, $\gtrsim (1-\delta)N_m$) and the per-column norms $\max_k\lVert\mathbf a_k\rVert$.

---

## 6. Conclusion

Granting the Lemma with radius $R$:

$$\lVert \mathbf w\rVert = \lVert W\rVert_F \le R \quad\Longrightarrow\quad \mathbf w \in \mathcal{B}(\mathbf 0,R) \subseteq \mathcal{I} \quad\Longrightarrow\quad \exists\, \boldsymbol\phi^\star\in\mathbb{T}^{N_m}:\ A_{\mathrm{eff}}\boldsymbol\phi^\star = \mathbf w,\ \ \lVert W - H_{\mathrm{eq}}(\boldsymbol\phi^\star)\rVert_F = 0.$$

**What this route gives over open mapping:** it attacks "no holes" *directly*, using the finite-sum-of-rotated-vectors structure and the channel statistics through one clean object (the Bessel product), and it hands you $R$ as a function of $H_1, H_2, N_m$ via a local-CLT estimate.

**Honest notes.**
- *Existence, not construction:* this proves a valid $\boldsymbol\phi^\star$ exists; it does not produce it (same as the open-mapping route). A separate optimizer finds the phases.
- *The Lemma is the whole difficulty:* for large $N_m$ the Gaussian approximation makes positivity believable, but turning "believable" into "$>0$ with an explicit $R$" is the real theorem — a quantitative local central limit theorem for sums of random unimodular-phase vectors.

---

### One-line summary

Randomize the phases $\Rightarrow$ $\mathcal{I}$ is the support of $X=\sum_k \mathbf a_k e^{i\theta_k}$ $\Rightarrow$ "no holes" $=$ "density $>0$" $\Rightarrow$ density $=$ inverse Fourier transform of $\prod_k J_0(|\langle\boldsymbol\xi,\mathbf a_k\rangle|)$ $\Rightarrow$ positive near $\mathbf 0$ by a local CLT $\Rightarrow$ $\mathcal{B}(\mathbf 0,R)\subseteq\mathcal{I}$.
