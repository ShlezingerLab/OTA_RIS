# Gain / AGC Proof — error via alignment

*An alternative final step that **replaces** the norm budget $\lVert W\rVert_F \le R$ and the whole "no holes" difficulty. We add a scalar gain (AGC) at the decoder input. With the gain free, the residual depends only on the **angle** between the target and the nearest feasible direction — a hole-free, constructive quantity.*

Companion to **improved-proof-after-japan.md** (§1–5). This file provides a self-contained endgame in place of §6.

---

## 1. Setup and the AGC

As before,

$$A_{\mathrm{eff}}\boldsymbol\phi = \sum_{k=1}^{N_m} \phi_k \mathbf a_k, \qquad \mathbf a_k = \mathbf h_{1,k}\otimes\mathbf h_{2,k}\in\mathbb{C}^p, \qquad \mathbf w = \operatorname{vec} W.$$

Put a scalar gain $\alpha$ (automatic gain control) at the decoder input. The synthesized operator becomes $\alpha\, A_{\mathrm{eff}}\boldsymbol\phi$, and the goal is

$$\min_{\alpha}\ \min_{\boldsymbol\phi:\,|\phi_k|=1}\ \big\lVert \mathbf w - \alpha\, A_{\mathrm{eff}}\boldsymbol\phi \big\rVert \ \xrightarrow[N_m\to\infty]{}\ 0.$$

($\alpha$ carries magnitude; a global phase of $\boldsymbol\phi$ carries phase, so effectively $\alpha\in\mathbb{C}$.)

---

## 2. The gain reduces the residual to an angle

For a fixed $\boldsymbol\phi$, write $\mathbf v = A_{\mathrm{eff}}\boldsymbol\phi$. Minimizing over the complex gain is just projecting $\mathbf w$ onto the line $\mathbb{C}\mathbf v$:

$$\min_{\alpha\in\mathbb{C}} \lVert \mathbf w - \alpha\mathbf v\rVert = \lVert\mathbf w\rVert\,\bigl|\sin\angle(\mathbf w,\mathbf v)\bigr|, \qquad \alpha_\star = \frac{\langle \mathbf v,\mathbf w\rangle}{\lVert\mathbf v\rVert^2}.$$

Therefore

$$\boxed{\ \min_{\alpha}\min_{\boldsymbol\phi} \lVert \mathbf w - \alpha A_{\mathrm{eff}}\boldsymbol\phi\rVert = \lVert\mathbf w\rVert\cdot \min_{\boldsymbol\phi}\bigl|\sin\angle(\mathbf w,\, A_{\mathrm{eff}}\boldsymbol\phi)\bigr|.\ }$$

**This is the whole point.** The residual no longer depends on *magnitude* — only on how well a feasible **direction** can be aligned with $\mathbf w$. A hole in $\mathcal{I}$ is a missing *point*; matching a *direction* has a whole ray of chances, so holes are irrelevant. We no longer ask "is $\mathbf w\in\mathcal{I}$?"; we ask "is some $A_{\mathrm{eff}}\boldsymbol\phi$ nearly parallel to $\mathbf w$?" — and we answer it by an explicit construction. No norm budget, no interior ball, no Shapley–Folkman.

---

## 2b. Which statistics of $A_{\mathrm{eff}}$ we use

We work with the **expected (second-order) statistics** of $A_{\mathrm{eff}}$, not a deterministic matrix. Note first that the *mean* is useless:

$$\mathbb{E}[A_{\mathrm{eff}}] = \mathbf 0 \qquad(\text{each } \mathbf a_k = \mathbf h_{1,k}\otimes\mathbf h_{2,k} \text{ is zero-mean}).$$

The information lives in the second moment. I.i.d. unit-variance entries give isotropy:

$$\mathbb{E}[\mathbf a_k\mathbf a_k^H] = \mathbb{E}[\mathbf h_{1,k}\mathbf h_{1,k}^H]\otimes\mathbb{E}[\mathbf h_{2,k}\mathbf h_{2,k}^H] = I_{N_t}\otimes I_{N_r} = I_p, \qquad \boxed{\ \mathbb{E}[A_{\mathrm{eff}}A_{\mathrm{eff}}^H] = N_m\, I_p.\ }$$

Everything below is computed from this one fact. The parallel and perpendicular "energies" in §3 are **expectations over $H_1,H_2$**; because each is a sum of $N_m$ independent terms it **concentrates**, so the angle of the realized channel is close to the expected angle, and the decoder's channel-dependent $\boldsymbol\phi^\star$ achieves it.

---

## 3. An explicit near-aligned $\boldsymbol\phi^\star$

Let $\hat{\mathbf w} = \mathbf w/\lVert\mathbf w\rVert$. Choose the phases that align each term's $\hat{\mathbf w}$-component:

$$\phi_k^\star = \frac{\overline{\langle \hat{\mathbf w},\mathbf a_k\rangle}}{|\langle \hat{\mathbf w},\mathbf a_k\rangle|}, \qquad\text{so that }\ \phi_k^\star\langle\hat{\mathbf w},\mathbf a_k\rangle = |\langle\hat{\mathbf w},\mathbf a_k\rangle|\ge 0.$$

(This is exactly a cosine-similarity alignment.) Split $A_{\mathrm{eff}}\boldsymbol\phi^\star$ into components parallel and perpendicular to $\hat{\mathbf w}$.

**Parallel part (coherent — grows like $N_m$).** In expectation,

$$\langle \hat{\mathbf w},\, A_{\mathrm{eff}}\boldsymbol\phi^\star\rangle = \sum_{k=1}^{N_m} \phi_k^\star\langle\hat{\mathbf w},\mathbf a_k\rangle = \sum_{k=1}^{N_m} |\langle\hat{\mathbf w},\mathbf a_k\rangle| = h(\hat{\mathbf w}), \qquad \mathbb{E}\,h(\hat{\mathbf w}) = N_m\,\mathbb{E}|\langle\hat{\mathbf w},\mathbf a_k\rangle| = \tfrac{\sqrt\pi}{2} N_m \approx 0.886\, N_m.$$

(Aligned phases make these add coherently; $\mathbb{E}|\langle\hat{\mathbf w},\mathbf a_k\rangle| = \sqrt\pi/2$ since $\mathbb{E}|\langle\hat{\mathbf w},\mathbf a_k\rangle|^2 = \hat{\mathbf w}^H I_p \hat{\mathbf w} = 1$.)

**Perpendicular part (incoherent — grows like $\sqrt{N_m}$).** Write $\mathbf a_{k,\perp} = \mathbf a_k - \langle\hat{\mathbf w},\mathbf a_k\rangle\hat{\mathbf w}$. The phase $\phi_k^\star$ is fixed by the $\hat{\mathbf w}$-component of $\mathbf a_k$, (almost) independent of $\mathbf a_{k,\perp}$, so $\{\phi_k^\star\mathbf a_{k,\perp}\}$ have effectively random phases; the cross terms vanish in expectation and the diagonal survives:

$$\mathbb{E}\bigl\lVert A_{\mathrm{eff}}\boldsymbol\phi^\star\bigr\rVert_\perp^2 = \mathbb{E}\Bigl\lVert \sum_k \phi_k^\star \mathbf a_{k,\perp}\Bigr\rVert^2 = \sum_{k=1}^{N_m}\mathbb{E}\lVert\mathbf a_{k,\perp}\rVert^2 = N_m(p-1) \approx N_m\, p.$$

(From $\mathbb{E}[A_{\mathrm{eff}}A_{\mathrm{eff}}^H] = N_m I_p$: $\mathbb{E}\lVert\mathbf a_k\rVert^2 = p$, and $\mathbb{E}\lVert\mathbf a_{k,\perp}\rVert^2 = \mathbb{E}\lVert\mathbf a_k\rVert^2 - \mathbb{E}|\langle\hat{\mathbf w},\mathbf a_k\rangle|^2 = p-1$.)

---

## 4. The angle, and the error

Both energies concentrate, so the realized $\sin^2\theta$ is close to the ratio of expectations:

$$\mathbb{E}\,\sin^2\theta \approx \frac{\mathbb{E}\lVert\cdot\rVert_\perp^2}{\mathbb{E}\lVert\cdot\rVert_\perp^2 + \mathbb{E}\lVert\cdot\rVert_\parallel^2} \approx \frac{N_m p}{N_m p + (0.886 N_m)^2} = \frac{p}{p + 0.785\, N_m} \approx \frac{p}{0.785\, N_m} \quad (N_m \gg p).$$

Hence, with the aligned $\boldsymbol\phi^\star$ and the optimal gain $\alpha_\star$,

$$\boxed{\ \frac{\min_\alpha\min_{\boldsymbol\phi}\lVert \mathbf w - \alpha A_{\mathrm{eff}}\boldsymbol\phi\rVert}{\lVert\mathbf w\rVert} \ \le\ \sin\theta \ \approx\ 1.13\,\sqrt{\frac{N_rN_t}{N_m}} \ \xrightarrow[N_m\to\infty]{}\ 0.\ }$$

Taking expectations over $H_1,H_2$ leaves the same rate (the estimates above are the typical values and they concentrate), so

$$\min_\alpha\min_{\boldsymbol\phi}\ \mathbb{E}_{H_1,H_2}\lVert \mathbf w - \alpha A_{\mathrm{eff}}\boldsymbol\phi\rVert \ \lesssim\ \lVert\mathbf w\rVert\sqrt{\frac{N_rN_t}{N_m}},$$

which is below any $\varepsilon$ once $N_m \ge \big(1.13\,\lVert\mathbf w\rVert/\varepsilon\big)^2 N_rN_t$.

---

## 5. Why this is simpler than the hole-based route

| | norm-budget / interior ball | gain (AGC) alignment |
|---|---|---|
| needs $\mathbf w\in\mathcal{I}$ (hole-sensitive) | yes | **no** — only a near-parallel direction |
| needs $\lVert W\rVert_F \le R$ | yes | **no** — gain fixes magnitude |
| needs Shapley–Folkman / open mapping / density lemma | yes | **no** |
| constructive $\boldsymbol\phi$? | no (existence only) | **yes** — explicit alignment |
| result | exact (0), conditional on open gaps | approximate, rate $\sqrt{N_rN_t/N_m}$, fully explicit |

The gain turns an exact **point-hitting** problem (blocked by the non-convexity / holes of $\mathcal{I}$) into an approximate **direction-matching** problem, which a one-line phase choice already solves. Only two facts are used: the support function $h(\hat{\mathbf w})\approx 0.886 N_m$ (parallel, coherent) and the incoherent perpendicular sum $\approx N_m p$. Both are elementary.

---

## 6. Honest notes

- **Approximate, not exact.** This gives relative error $\sim\sqrt{N_rN_t/N_m}\to 0$, not zero error. For a "$<\varepsilon$ for every $\varepsilon$" / asymptotic statement that is exactly what is needed; for *exact* passive synthesis one still needs the magnitude handled (the hole-based route, or a sharper argument).
- **This is the gain ($\eta$) version.** A scalar AGC $\alpha$ is the gain $\alpha = 1/\eta$. It matches the chapter's "Step 2: reduce $N_m$ using gain." Removing the gain again (training $\lVert W\rVert_F=\tau$, "Step 3") reintroduces the magnitude constraint — that is where the holes could return, and where the companion files' machinery (or a refinement) is still relevant.
- **Average vs. per-realization.** With $\boldsymbol\phi,\alpha$ depending on the realized $H_1,H_2$ (the decoder knows the channel), the bound holds per realization up to concentration; the expectation statement is the average of that.

---

### One-line summary

Add a gain $\alpha$ $\Rightarrow$ residual $=\lVert\mathbf w\rVert\sin\angle(\mathbf w, A_{\mathrm{eff}}\boldsymbol\phi)$ $\Rightarrow$ align phases to $\hat{\mathbf w}$ $\Rightarrow$ parallel part $\approx 0.886 N_m$, perpendicular part $\approx\sqrt{N_m p}$ $\Rightarrow$ $\sin\theta\approx\sqrt{N_rN_t/N_m}\to 0$. No holes, no budget, explicit phases.
