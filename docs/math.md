# Mathematics — adaptive a posteriori FEM for the 2D heat equation

References: Verfürth, *A posteriori error estimates for finite element discretizations of the heat
equation*, Calcolo **40** (2003) 195–212; Eriksson & Johnson, *Adaptive finite element methods for
parabolic problems I*, SIAM J. Numer. Anal. **28** (1991). Quantum reformulation mirrors
arXiv:2504.01646 §III.

All symbols here match the code; `estimators/forms.py` is the single source of truth for the algebra.

---

## 1. Model problem

On Ω = (0,1)², t ∈ (0,T], with κ > 0 (piecewise constant; κ ≡ 1 in Phase 1):

    ∂ₜu − ∇·(κ∇u) = f      in Ω×(0,T]
    u = g                   on ∂Ω×(0,T]      (g from MMS, ≈ 0)
    u(·,0) = u₀             in Ω

## 2. Manufactured solution (method of manufactured solutions)

A localized Gaussian hot-spot whose centre `c(t)` drifts slowly inside the box, so adaptivity must
track it. Width σ is held fixed (the brief's "static σ" simplification); the centre moves:

    u(x,y,t) = exp( −ρ / (2σ²) ),     ρ(x,t) = |x − c(t)|² = (x−c_x)² + (y−c_y)²

Default path: c(t) = (½ + R cos ωt, ½ + R sin ωt), small R so u|_{∂Ω} ≈ exp(−d²/2σ²) is negligible
but **nonzero** — we therefore impose the *exact* trace g(t)=u(·,t)|_{∂Ω} as Dirichlet data (rigorous
MMS) rather than 0, avoiding a consistency-error floor. With σ=0.1, R=0.15 the boundary value is
~e⁻¹² ≈ 6e−6, i.e. effectively the homogeneous BC the brief asks for, but exact.

**Derived data** (κ constant). With ∇u = −(u/σ²)(x−c):

- Laplacian:  Δu = u·( ρ/σ⁴ − 2/σ² )
- Time deriv: ∂ₜu = (u/σ²)·[ (x−c_x)c_x′ + (y−c_y)c_y′ ]
- **Source:**  f = ∂ₜu − κΔu = u·{ [ (x−c_x)c_x′ + (y−c_y)c_y′ ]/σ² − κ( ρ/σ⁴ − 2/σ² ) }
- **Initial:** u₀ = exp( −|x − c(0)|² / (2σ²) )

A static-centre variant (c′ = 0 ⇒ ∂ₜu = 0, f = −κΔu) exists for sanity checks but does **not** exercise
temporal accuracy, so it is not used for rate verification.

## 3. Discretization

Vₕ ⊂ H¹(Ω): continuous **P1 Lagrange** on a triangulation 𝒯ₕ. Backward Euler on a (possibly
non-uniform) time grid 0 = t₀ < … < t_N = T, Δtₙ = tₙ − tₙ₋₁. Step n: find uₕⁿ ∈ Vₕ with

    ( (uₕⁿ − uₕⁿ⁻¹)/Δtₙ , v ) + a(uₕⁿ, v) = (fⁿ, v)   ∀ v ∈ Vₕ,   a(u,v) = ∫_Ω κ ∇u·∇v

In matrix form, with mass M, stiffness K, load Fⁿ:

    A uⁿ = bⁿ,   A = M/Δtₙ + K,   bⁿ = (M/Δtₙ) uⁿ⁻¹ + Fⁿ

**A is real, symmetric, SPD** `[Δ-PARABOLIC vs Maxwell]`. κ(A) ~ 1 + O(Δt/h²).

## 4. Error norm and a posteriori indicators

**Controlled norm** (state it explicitly): the L²(0,T;H¹) energy (semi)norm

    ‖v‖²_E := ∫₀ᵀ ‖∇v(·,t)‖²_{L²(Ω)} dt  ≈  Σₙ Δtₙ ‖∇v(·,tₙ)‖²_{L²(Ω)}   (right-rectangle in time)

(Poincaré makes the H¹₀ seminorm equivalent to the full H¹ norm; we may also monitor the
L∞(0,T;L²) part for the full parabolic estimate.) The estimator below bounds this norm up to constants.

**Spatial indicator** (P1 ⇒ interior Laplacian term vanishes; only data + flux-jump survive):

    η²_{S,K} = h_K² ‖ fⁿ − (uₕⁿ − uₕⁿ⁻¹)/Δtₙ ‖²_{L²(K)}                       (element / data residual)
             + ½ Σ_{e⊂∂K, e interior} h_e ‖ [[ κ ∂ₙuₕⁿ ]] ‖²_{L²(e)}          (normal-flux jump)

    η²_S = Σ_{K∈𝒯ₕ} η²_{S,K}

The jump `[[κ∂ₙuₕⁿ]]` is the difference of the two one-sided normal fluxes across an interior edge;
for P1 the element gradients are constant, so the jump is constant on e and ‖·‖²_{L²(e)} = h_e·(jump)².
The ½ avoids double-counting each interior edge across its two elements. `[Δ-PARABOLIC]` normal-flux
(H¹), **not** tangential-trace (H(curl)) jumps.

**Temporal indicator** (per step, summed):

    η²_{T,n} ∝ Δtₙ ‖ ∇(uₕⁿ − uₕⁿ⁻¹) ‖²_{L²(Ω)} = Δtₙ (uⁿ−uⁿ⁻¹)† K (uⁿ−uⁿ⁻¹),   η²_T = Σₙ η²_{T,n}

**Data oscillation** (added to the spatial estimate): osc²_K = h_K² ‖fⁿ − Π₀fⁿ‖²_{L²(K)}, Π₀ = element
mean.

**Reliability / efficiency (target, Phase 2):** c·η ≤ ‖u−uₕ‖_E ≤ C·(η + osc), constants mesh-independent;
the effectivity index η/‖u−uₕ‖_E should sit in a bounded band as h,Δt → 0.

## 5. Quantum reformulation (mirror arXiv:2504.01646 §III) — single source of algebra

A QLSA returns the solution as an amplitude-encoded state |uⁿ⟩ = uⁿ/‖uⁿ‖ plus a separately estimated
norm ‖uⁿ‖ (VQLS norm trick, or amplitude estimation for the non-variational solver). Every term of
η²_{S,K} is a **bilinear / linear / constant form in the coefficient vectors**, evaluated as
`(1/α)·Re⟨ψ|B̂|ψ′⟩` via a FABLE block-encoding of the local (sparse) matrix B̂ (subnormalized by α) and
a Hadamard test. Let rⁿ = fⁿ − (uⁿ−uⁿ⁻¹)/Δtₙ.

**Volume term** h_K²∫_K(rⁿ)² expands as

    ∫_K (rⁿ)² = ∫_K(fⁿ)²                                   (constant: data only)
              − (2/Δtₙ)·(F_K^n)†(uⁿ − uⁿ⁻¹)                (linear: load · solution)
              + (1/Δtₙ²)·(uⁿ−uⁿ⁻¹)† M_K (uⁿ−uⁿ⁻¹)         (quadratic)

and the quadratic splits into

    (uⁿ−uⁿ⁻¹)† M_K (uⁿ−uⁿ⁻¹) = uⁿ†M_K uⁿ − 2·uⁿ†M_K uⁿ⁻¹ + uⁿ⁻¹†M_K uⁿ⁻¹

**Edge term** ½ h_e ‖[[κ∂ₙuⁿ]]‖²_{L²(e)} = ½ h_e² (jump)². The jump is linear in uⁿ: jump = g_e·uⁿ
with g_e a sparse local vector (support = the ≤4 vertices of the two triangles sharing e). Hence the
edge term is a **rank-1 quadratic** uⁿ† G_e uⁿ, G_e = ½ h_e² g_e g_eᵀ.

So each indicator term is one of:

| Form | Expression | Quantum evaluation |
|---|---|---|
| quadratic, same state | uⁿ† B uⁿ | ‖uⁿ‖²·(1/α)Re⟨ψⁿ\|B̂\|ψⁿ⟩, B ∈ {M_K, K_K, G_e} |
| quadratic, cross states | (uⁿ⁻¹)† M_K uⁿ | ‖uⁿ⁻¹‖‖uⁿ‖·(1/α)Re⟨ψⁿ⁻¹\|M̂_K\|ψⁿ⟩ |
| linear | (F^n)† uⁿ | ‖Fⁿ‖‖uⁿ‖·Re⟨ψ_F\|ψⁿ⟩ (overlap / Hadamard test) |
| constant | ∫(fⁿ)², ‖Fⁿ‖ | classical (data only) |

The temporal indicator is purely Δtₙ(uⁿ−uⁿ⁻¹)†K(uⁿ−uⁿ⁻¹) — same three quadratics with B = K.

`[Δ-PARABOLIC]` The **cross-state** Hadamard tests (uⁿ⁻¹ against uⁿ) and the appearance of uⁿ⁻¹ in the
RHS are exactly the carry-over bottleneck of `PLAN.md §2`; Maxwell has no previous-step state.

Phases 4–5 implement this with FABLE; matrices are kept **sparse and local** (M_K, K_K, G_e act on a
handful of DoFs) so the block-encodings are shallow.
