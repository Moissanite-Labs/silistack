# Read-Observability Intertwiners, Bottleneck Holonomy, and Zero-Spillover Sparse Memory Buses for Frozen Language Models

**Ahraz Arifuddin** · Independent Research / Foundation-0 · December 2026

> *Companion LaTeX manuscript:* [`paper/main.tex`](./paper/main.tex) + [`paper/references.bib`](./paper/references.bib)  
> *Machine-checked Lean `4.36.0` formalisation:* [`lean/HBRIIntertwiner.lean`](./lean/HBRIIntertwiner.lean) (`353/353` zero-axiom `[]` theorems: `132` domain theorems + `221` constructive `HBRICore` lemmas, zero Mathlib, zero external packages)  
> *Exact-$\mathbb{Q}$ Python benchmark suite:* [`python/verify_hbri_exact_q.py`](./python/verify_hbri_exact_q.py) + [`python/test_hbri_exact_q.py`](./python/test_hbri_exact_q.py) (`25/25` fail-closed negative controls [`22` malformed-input/guard + `3` internal detector tamper checks], `10/10` unit tests, zero floats)

---

## Abstract

Linear alignment between frozen neural networks succeeds across remarkably distant model families not because independent training runs discover a shared isotropic Euclidean basis, but because downstream associative circuits read only a low-rank, anisotropically scaled, causally observable slice of the residual stream. The moment representations differ sharply in spectral conditioning, carry shared high-variance nuisance inside the recipient's readout kernel, or pass through lower-dimensional hubs, isotropic Procrustes maps, variance-ranked PCA, classical CCA, unsupervised iterative Procrustes, and neighbourhood-overlap depth selectors all fail for distinct algebraic reasons.

We unpack those mechanisms into a unified framework anchored in three formalised structural laws and live cross-family diagnostics:

1. **Live Three-Architecture Spectral Anisotropy & Causal Grafting (with Honest Negative Results):** Across `Qwen2.5-1.5B`, `Gemma-4-E2B`, and `Inkling-2-Mini`, whitened Procrustes closes `69.8%–99.4%` (`mean 90.2%`, from unrounded per-pair closures) of the cross-family Ridge regression gap and cuts live full-prefix causal grafting KL divergence by `17.8%–78.8%` across all six directed pairs (Holm-corrected $p = 0.0030$), while exposing two honest negative results: extreme spectral concentration in `Qwen2.5-1.5B` ($\kappa_{64} = 9.51 \times 10^5$, `92.02%` top-1 variance share) causes whitened alignment to fail strict separation against layer-permuted nulls on `4/6` pairs, and **zero** tested bridge-free similarity metrics — raw, whitened, unembedding-weighted, linear-pullback, or Fisher-pullback `mKNN` and `CKA` — clear our causal depth-prediction bar.
2. **Read-Observability Balanced Relational Intertwiner (`HBRI`):** Projecting recipient states onto the active image of the downstream MLP-Jacobian Gramian $\widehat{\Omega}_{\text{read},B}$ prior to canonical whitened alignment yields exact operator equivalence to classical CCA under full read support (certified in Lean `4.36.0` for an abstract read Gramian `OmegaB` via `IsReadProjectorOf`, with `0` vs `4` variance-PCA divergence on $\Omega = I_4, r = 2$), contrasted against **`120/120` vs `<= 2/120`** exact-$\mathbb{Q}$ recall separation (`mKNN` `2/120`, `PCA-3` `0/120`, `CCA-3` `0/120`) using frozen MLP-Jacobian Gramians whenever $\ker(\widehat{\Omega}_{\text{read},B})$ carries high-correlation nuisance — resolving gauge and read-null failure modes left open by *ROSETTA* (`arXiv:2610.12871v1`) and *By Their Own Making* (`alphaXiv:2611.shared-representations-scientific-discovery`).
3. **Constructive Bottleneck Holonomy & Zero-Spillover Sparse Memory:** In Pure-`Init` Lean `4.36.0` (`353/353` theorems with literal `[]` empty axiom dependencies and zero external libraries), we prove a constructive Gaussian-elimination bottleneck obstruction for every $d_{\text{hub}} < d_{\text{true}}$ alongside exact nonzero Grassmannian closed-cycle holonomy (`8/325 > 0`) across fixed subspaces, and prove universal zero-spillover non-interference (`0/21` vs `19/21` linear and `21/21` gated-MLP collateral changes) when mutable relational facts are externalised into a copy-on-write Compressed Sparse Row (`CSR`) store rather than patched into dense weights.

Classical whitening and Procrustes algebra (Tier 0) are separated explicitly from our mechanised theorems and empirical diagnostics (Tier 1) and from a conditional sparse memory-bus architecture that remains untested at production language-model scale (Tier 2).

---

## 1. Introduction & Positioning

When a single scaled orthogonal matrix transfers factual recall between two independently trained language models whose weights were never coupled during training, the temptation is to read the result as evidence of a shared Euclidean geometry (Cheng et al., 2026; Huh et al., 2024). A closer inspection points elsewhere. In *Plato's Key* (Cheng et al., 2026), a closed-form Procrustes map $\hat{z}_B = \mu_B + s_{\text{PK}} R (z_A - \mu_A)$ fitted on fewer than `5,000` shared facts reaches `41%` median cross-model swap accuracy (`34%–46%`, or `73%` of the `55%` self-swap ceiling) across `12` base models and unlocks `18%` (`267/1,463`) of recipient "dark memories" stored in frozen weights (Gekhman et al., 2025). Yet the exact same study records a sharper puzzle: selecting alignment layers by mutual $k$-nearest-neighbour overlap (`mKNN`) peaks in the first `5%` of network depth and collapses transfer to `4.5%`, whereas functional transfer peaks between `22%` and `38%` depth. If cross-model alignment were simply an isotropic geometric match, the layers with the cleanest neighbourhood overlap would transfer best. They do not, because geometric proximity in ambient activation coordinates is indifferent to whether a direction is read by the recipient's downstream associative circuits.

Four contemporary works sit directly around this mechanism, and examining them together exposes where linear alignment holds, where it breaks, and what replaces dense weight edits when knowledge must change:

1. **Historical alignment, multivariate reduction, & associative MLP circuits (Vasileva, 2026; Garcia et al., 2026):** Placing *Plato's Key* in the lineage from bilingual word-vector rotations (Mikolov et al., 2013; Schönemann, 1966; Conneau et al., 2018; Artetxe et al., 2018; Grave et al., 2019) through cross-network stitching and patching (Csiszárik et al., 2021; Ghandeharioun et al., 2024) clarifies that subspace equivalence ($O(d) \setminus S_d$) is weaker than circuit equivalence. Similarly, regularised/canonical-ridge CCA (Vinod, 1976) stabilises ill-conditioned covariance inverses through isotropic shrinkage while reduced-rank regression (Izenman, 1975) selects top-variance target directions, yet neither weights coordinates by downstream readout sensitivity — leaving both exposed when shared cross-model nuisance populates the recipient's readout kernel. Mechanistically, gated feed-forward layers act as associative kernel memories $\mathrm{MLP}(q) = B \phi(q)$ with $\phi(x) = (Ax)\odot(Gx)$ whose Voronoi basins shrink as $\sqrt{d/(F\log F)}$ (Garcia et al., 2026), explaining why least-squares shrinkage hurts recall and why a handful of norm-outlier tokens can distort an unwhitened scale factor $s_{\text{PK}}$.
2. **Local transmodal rotation bundles — *ROSETTA* (`arXiv:2610.12871v1`, Lee, 2026):** Outside language models, *ROSETTA* aligns frozen visual and LiDAR encoders training-free via local Soft-EM Procrustes on $\mathrm{SO}(K)$ ($K = 128$, `1.2 ms/query`, reaching `0.944 / 0.933 / 0.681` `R@1@25m` on KITTI-360, VIVID, and HeLiPR), observing low cross-covariance effective rank $r_{\mathrm{eff}}(\boldsymbol{M}) \in [1.5, 9.9]$ (Roy & Vetterli, 2007) and non-stationary angular velocity $\|\boldsymbol{\Omega}(t)\| \approx 13.1\text{ rad/frame}$. Two structural limits sit directly beneath *ROSETTA*'s proofs: its Theorem 1 claims that after top-$r$ singular triplets constrain $r(2K-r-1)/2$ degrees of freedom on the Stiefel manifold $V_r(\mathbb{R}^K)$, the remaining $(K-r)(K-r-1)/2$ parameters are "fixed by orthogonality alone," whereas $\boldsymbol{R}^\top\boldsymbol{R}=\boldsymbol{I}$ in fact leaves the entire null-space fibre $\mathrm{SO}(K-r)$ free and fixed only by an arbitrary SVD convention; and its Theorem 2 bounds retrieval drift solely under $\|\boldsymbol{z}_\perp\| \ll \|\boldsymbol{z}_\parallel\|$, leaving unweighted Procrustes defenceless whenever high-variance nuisance populates the readout kernel.
3. **Shared scientific representations & orthogonal weight expansion — *By Their Own Making* (`alphaXiv:2611.shared-representations-scientific-discovery` v3, Buehler, 2026):** Across `14` models (`7.5M–32.8B`) and atomistic simulators, Buehler (2026) proves cross-modal MDL synergy and an information-bottleneck gauge cancellation law (Proposition 1), shows unaligned CKA plateaus at `<= 0.180` while linear InfoNCE bridges reach `40.2% R@10`, and demonstrates that escaping the static-corpus nullspace wall $I(Z_0; U_\perp \mid U_\parallel) = 0$ requires active simulator queries coupled with `OrthogonalExpandingLoRALinear` ($A_t V_{\text{in,ref}} = 0$, $\operatorname{col}(B_t)\perp \operatorname{span}(B_{<t})$, preserving replay $R^2 = 0.929$). Two structural boundaries remain: unweighted cross-modal IB still locks onto shared cross-dialect nuisance lying inside the recipient's readout kernel; and input-null LoRA blocks forgetting only for new inputs orthogonal to $V_{\text{in,ref}}$, so revising a fact about an *existing* entity whose representation shares inner product with neighbouring entities still incurs dense spillover.
4. **Sparse entity-quotient graphs (*Ladybug / Icebug / Latentpedia*, Ladybug Team, 2026; Ladybug Memory, 2026) & mutable serving contracts (*RSInfer*, `arXiv:2612.05815v1`, Wu et al., 2026):** *Latentpedia* (`latentpedia.org/`) stores `~90M` Wikidata entities in community-ordered immutable Arrow/Parquet CSR arrays (*Icebug* at `ladybugmem.ai/icebug/`: `cit-Patents` `3.77M` nodes / `16.52M` edges built in `0.37 s`) and explicitly cites *Plato's Key* as a bridge into frozen LLM spaces. Independently, *RSInfer* splits inference engines into `50` manifest-declared microkernel units (`38` stateless logic + `12` pinned GPU state; `3.41 us/step` SHM IPC) under `live` (CPU per-step), `by-address` (GPU pointers in CUDA graphs), and `by-value` (frozen kernels) bindings, checking its two-phase commit protocol with bounded TLC TLA+ (`450` LoC, `4,743` states, `2` peers, `17` mutants). Together they clarify why mutable facts belong outside dense weights: an externalised copy-on-write CSR store updates on *RSInfer*'s `live` (`1.00 s`, zero drain) or fixed-address `state` rung rather than triggering `26.6 s` weight refits or CUDA-graph invalidation.

| Work | Core Mechanism | Where We Agree | Failure Mode / Gap Resolved Here |
| :--- | :--- | :--- | :--- |
| **Plato's Key** (Cheng et al., 2026) | Global $s_{\text{PK}} R$ swap (`41%` med., `18%` dark mem., `mKNN` `4.5%`) | Confirms `mKNN` fails causal layer choice and scale matters | Explains cross-family collapse via spectral anisotropy (§2), read-null nuisance (§3), and bottleneck holonomy (§4). |
| **Ladybug / Latentpedia** (Ladybug Team & Ladybug Memory, 2026) | Community-ordered immutable Arrow/Parquet CSR (`90M` entities) | Adopts copy-on-write CSR as zero-spillover factual store | Replaces unwhitened rotation (which breaks under heavy-tail Zipf skew) with Jacobian-weighted `HBRI` and proves `0`-spillover vs dense MLPs (§5). |
| **ROSETTA** (`2610.12871v1`, Lee, 2026) | Local Soft-EM $\mathrm{SO}(K)$ alignment via spatial prior & low $r_{\mathrm{eff}}(\boldsymbol{M})$ | Corroborates nonzero $\mathrm{SO}(K)$ curvature $\boldsymbol{\Omega}$ and low-rank cross-cov | Requires $\sigma \lesssim 35\text{ m}$ spatial prior; Thm. 1 leaves $\mathrm{SO}(K-r)$ null fibre free; Thm. 2 fails under $\|\boldsymbol{z}_\perp\|\gg\|\boldsymbol{z}_\parallel\|$; no algebraic $d_{\text{hub}} < d_{\text{true}}$ proof. |
| **By Their Own Making** (`2611` v3, Buehler, 2026) | Cross-modal IB + `OrthogonalExpandingLoRA` + simulator loops | Corroborates CKA `<= 0.18` vs linear bridge (`40.2%`) and nullspace wall | Prop. 1 IB fails under correlated read-null nuisance; input-null LoRA still spills when edited facts share entity keys ($\langle\phi_e,\phi_u\rangle\neq 0$); unmechanised proofs. |
| **RSInfer** (`2612.05815v1`, Wu et al., 2026) | Microkernel units, `live`/`by-addr`/`by-val` ladder, bounded TLA+ | Supplies exact serving contract for zero-drain live CSR state units | Parametric edits force weight refits (`26.6 s`) or graph rebuilds; bounded `2`-peer TLC safety vs our unbounded `353/353 []` Lean 4 proofs. |

---

## 2. Spectral Anisotropy, Whitened Procrustes, and Live Three-Architecture Diagnostics

### 2.1 Von Neumann Trace Ceiling & Whitened Factorisation (Tier 0 Prior-Art Algebra)

For centred hidden-state matrices $X \in \mathbb{R}^{N \times d_X}$ and $Y \in \mathbb{R}^{N \times d_Y}$ with singular value vectors $\sigma_X, \sigma_Y$, von Neumann's trace inequality (von Neumann, 1937) bounds every conformal isometry $s R$ ($s > 0$, $R \in O(d_X, d_Y)$) by:

$$R^2(sR) \;\le\; \cos^2(\sigma_X, \sigma_Y) \;=\; \frac{\left(\sum_k \sigma_{X,k}\sigma_{Y,k}\right)^2}{\|\sigma_X\|_2^2 \, \|\sigma_Y\|_2^2}, \qquad s_{\text{LS}} = \rho\,s_{\text{PK}} \le s_{\text{PK}} = \frac{\|Y\|_F}{\|X\|_F}.$$

Whenever one model concentrates variance into a single dominant axis while another distributes variance broadly, $\cos^2(\sigma_X, \sigma_Y)$ collapses regardless of shared semantics. Regularised linear Ridge admits the classical whitened factorisation $W_{\text{lin}}(\lambda_X) = \Sigma_Y^{1/2} (V \operatorname{diag}(\rho_1,\dots,\rho_r) U^\top) \Sigma_{X,\lambda_X}^{-1/2}$ ($\Sigma_{X,\lambda_X} = \Sigma_X + \lambda_X \bar{\sigma}_X^2 I$), whose polar factor yields **Whitened/ZCA Procrustes** (Tier 0 operator shared with CCA and `VecMap`; Hotelling, 1936; Artetxe et al., 2018):

$$W_{\text{white}} \;=\; s_w \, \Sigma_Y^{1/2} \, R_{\text{white}} \, \Sigma_{X,\lambda_X}^{-1/2}, \qquad R_{\text{white}} = \arg\max_{R \in O(d_X, d_Y)} \operatorname{tr}(R \tilde{X}^\top \tilde{Y}).$$

### 2.2 Live Three-Architecture Cross-Family Diagnostic (Tier 1 Empirical + Honest Negative Results)

We evaluated $sR$, $W_{\text{white}}$, $W_{\text{unit}}$ ($s_w=1$), and Ridge $W_{\text{lin}}$ across three frozen models with zero shared initialisation and unequal widths — `Qwen2.5-1.5B` ($H=1536, L=28$), `Gemma-4-E2B` ($H=1536, L=35$), and `Inkling-2-Mini` ($H=2304, L=48$ looped passes) — across all six directed pairs and `D = 24` sampled depths:

| Model (`H`, `L`) | Mean $\kappa_{64}$ | Median $\kappa_{95}$ | Max $\kappa_{95}$ | Mean PR | Mean Top-1 | Max Top-1 | Mean Top-5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` (`1536`, `28`) | `950,828.8` | `19,710.2` | `20,171.5` | `3.02` | `92.02%` | `99.98%` | `93.99%` |
| `Gemma-4-E2B` (`1536`, `35`) | `83.0` | `528.6` | `1,669.2` | `25.73` | `17.60%` | `49.34%` | `36.37%` |
| `Inkling-2-Mini` (`2304`, `48`) | `137.9` | `1,333.4` | `3,763.5` | `19.70` | `25.46%` | `52.38%` | `41.55%` |

| Direction | `sR` $R^2$ | `W_white` $R^2$ | `W_lin` $R^2$ | `LPW` null | NMSE Closure | vN Ceiling | Mean FP KL (`sR` / `W_white`) | KL Reduction (Holm $p$) | Best KL | Best Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Gemma4 -> Qwen` | `0.1180` | `0.9267` | `0.9316` | `0.9014` | `99.4%` | `0.2759` | `8.98 / 6.66` | **`+25.8%`** (`0.0030`) | `1.76` | `32.3%` |
| `Qwen -> Gemma4` | `0.0907` | `0.5044` | `0.5148` | `0.1255` | `97.6%` | `0.2759` | `4.38 / 0.93` | **`+78.8%`** (`0.0030`) | `0.11` | `90.6%` |
| `Inkling -> Qwen` | `0.2455` | `0.9337` | `0.9408` | `0.9037` | `99.0%` | `0.3593` | `8.71 / 5.47` | **`+37.2%`** (`0.0030`) | `2.05` | `28.1%` |
| `Qwen -> Inkling` | `0.2137` | `0.5047` | `0.5172` | `0.1665` | `95.9%` | `0.3593` | `0.41 / 0.20` | **`+51.2%`** (`0.0030`) | `0.02` | `95.8%` |
| `Inkling -> Gemma4` | `0.2259` | `0.4445` | `0.4996` | `0.3831` | `79.9%` | `0.9250` | `3.82 / 1.13` | **`+70.4%`** (`0.0030`) | `0.13` | `91.7%` |
| `Gemma4 -> Inkling` | `0.1956` | `0.4176` | `0.5136` | `0.3672` | `69.8%` | `0.9250` | `0.25 / 0.21` | **`+17.8%`** (`0.0030`) | `0.02` | `100.0%` |

- **Confirmed lift:** Whitened Procrustes closes `69.8%–99.4%` (`mean 90.2%`, from unrounded per-pair closures; `W_unit` `mean 92.7%`) of the Ridge NMSE gap and cuts live full-prefix causal grafting KL by **`+17.8%` to `+78.8%`** on all `6/6` directions (Holm $p = 0.0030$), lifting best Top-1 agreement to `90.6%–100.0%` into `Gemma-4-E2B` and `Inkling-2-Mini` (versus `28.1%–32.3%` into `Qwen2.5-1.5B`).
- **Honest falsification — Held-out transfer criterion 1 failed:** Although $W_{\text{white}}$ decisively beat `RandOrth` (`-0.6221` to `-0.1858`) and `RandWhite` (`-3.4296` to `-0.1378`), it failed strict separation (block-CI95 lower bound `> 0` and Holm $p < 0.01$) against a layer-permuted whitened null (`LPW`) on all `4/6` pairs involving `Qwen2.5-1.5B` (Holm $p = 0.0346\text{--}0.0728$) for two distinct reasons: on the two `Qwen`-recipient pairs (`Gemma4 -> Qwen`, `Inkling -> Qwen`), `Qwen`'s `92.02%` Top-1 concentration lets mismatched layers recover `0.9014–0.9037` $R^2$ after target re-colouring, leaving narrow point gaps (`+0.0253`, `+0.0301`) whose block-bootstrap 95% CIs straddle zero (`[-0.0064, +0.0653]`, `[-0.0001, +0.0682]`; Holm $p = 0.0728, 0.0346$); on the two `Qwen`-donor pairs (`Qwen -> Gemma4`, `Qwen -> Inkling`), point gaps over `LPW` are large (`+0.3789`, `+0.3382`) with positive block-CI lower bounds (`+0.0662`, `+0.0435`), yet wide cross-depth variance in the layer-permuted null inflates HAC standard errors (`SE = 0.2289`, `0.2167`), keeping one-sided HAC/Holm $p$ at `0.0586` and `0.0680` ($\ge 0.01$). Separately, `Inkling <-> Gemma4` (`79.9%`, `69.8%`) fell below a uniform `80%` closure floor.
- **Honest falsification — Held-out transfer criterion 3 failed:** Standard `mKNN_raw` failed across `6/6` pairs (mean $\rho_s = -0.092$ vs `sR` neg-KL, reaching `-0.521` on `Gemma4 -> Qwen`). Crucially, **zero** tested bridge-free alternatives — whitened `mKNN`/`CKA`, unembedding-weighted `CKA`/`mKNN`, linear-pullback `CKA`/`mKNN`, dual pullback `CKA`, and autograd Fisher-pullback `CKA`/`mKNN` — cleared our preregistered causal-predictor bar ($\rho_s \ge 0.45$, Holm + HAC significant; best candidate: `cka_readout_pullback` at mean $\rho_s = +0.381$ on $W_{\text{white}}$ neg-KL and $+0.409$ on Top-1, clearing lift CI on only `1/6` and `2/6` pairs).

---

## 3. Read-Observability Intertwiners (`HBRI`) vs. Unweighted Geometry

Write variance and downstream read sensitivity are distinct operators (Kalman, 1963; Moore, 1981). Given calibration activations $\tilde{Z}_A \in \mathbb{R}^{d_A \times N}, \tilde{Z}_B \in \mathbb{R}^{d_B \times N}$ and Recipient $B$'s frozen associative decoder $D_B(z) = B_B \phi_B(z)$, we compute the empirical MLP-Jacobian **read-observability Gramian** strictly from frozen recipient weights (zero oracle basis access):

$$\widehat{\Omega}_{\text{read},B} = \frac{1}{N} \sum_{n=1}^{N} J_B(z_n)^\top J_B(z_n), \qquad J_B(z) = \frac{\partial D_B(z)}{\partial z}.$$

Let $\widehat{\Pi}_{\text{read},B}$ be the orthogonal projector onto $\operatorname{Im}(\widehat{\Omega}_{\text{read},B})$, $Z_{B,\text{obs}} = \widehat{\Pi}_{\text{read},B}\tilde{Z}_B$ with active support $S_B = \operatorname{Im}(Z_{B,\text{obs}})$ ($\dim S_B = r_B \ge r$), and $C_{\text{obs}} = \frac{1}{N} Z_{B,\text{obs}} \tilde{Z}_A^\top$ with correlated donor support $S_A = \operatorname{Im}(C_{\text{obs}}^\top)$ ($\dim S_A = r_A \ge r$). With orthonormal bases $\widehat{P}_{B,\text{obs}}, \widehat{P}_{A,\text{fact}}$, active Gramian square roots $\widehat{\Sigma}_{B,\text{obs}}^{1/2}, \widehat{\Sigma}_{A,\text{fact}}^{1/2}$, and top-$r$ canonical singular vectors $(U_r, V_r)$ of $C_{\text{white}} = \frac{1}{N}(\widehat{\Sigma}_{B,\text{obs}}^{-1/2}\widehat{P}_{B,\text{obs}}^\top Z_{B,\text{obs}})(\widehat{\Sigma}_{A,\text{fact}}^{-1/2}\widehat{P}_{A,\text{fact}}^\top \tilde{Z}_A)^\top$:

$$T_{\text{HBRI}} \;=\; \widehat{P}_{B,\text{obs}}\,\widehat{\Sigma}_{B,\text{obs}}^{1/2}\,(U_r V_r^\top)\,\widehat{\Sigma}_{A,\text{fact}}^{-1/2}\,\widehat{P}_{A,\text{fact}}^\top.$$

### Mechanised Laws (`BalancedWhiteningAlignment`, `59/59 []` Lean `4.36.0` Theorems over Abstract `OmegaB`)

*(Scope note: `HBRIIntertwiner.lean` formalises an abstract read-observability Gramian `OmegaB : QMat` coupled to `PiReadB` via `IsReadProjectorOf`, without modelling MLPs or differentiation inside Lean; frozen MLP-Jacobian estimation `estimate_read_gramian_from_mlp_q` is verified in the exact-$\mathbb{Q}$ Python suite below.)*

- **Exact Plato's Key reduction (`T1_hbri_reduces_to_platos_key_isotropic`):** When $\ker(\widehat{\Omega}_{\text{read},B})\cap\operatorname{Im}(\tilde{Z}_B)=\{0\}$, $r_A=r_B=r$, and $\widehat{\Sigma}_{B,\text{obs}} = s^2 \widehat{\Sigma}_{A,\text{fact}}$, $T_{\text{HBRI}} = s_{\text{PK}} R_{\text{PK}}$ identically (`0` residual).
- **Exact Classical CCA equivalence boundary (`T1_hbri_eq_cca_full_read_support`, `T1_hbri_eq_cca_omega_eye`, `T1_parametric_2r_canonical_vs_varpca_separation`):** With Classical `CCA` defined independently of $\widehat{\Omega}_{\text{read},B}$, `T1_hbri_eq_cca_full_read_support` and `T1_hbri_eq_cca_omega_eye` prove $T_{\text{HBRI}} = T_{\text{CCA},r}$ identically (`||T_HBRI - T_CCA||_F^2 = 0`) whenever full read support holds ($\Pi_{\text{read},B} Z_B = Z_B$ and $\Pi_{\text{read},B} P_B = P_B$ under `IsReadProjectorOf`) for any shared active bases and canonical SVD factors `(P_A, P_B, Sigma*, V_r, rho^{-1})` (aligning unprojected donor support $S_A = \operatorname{Im}(C_{\text{obs}}^\top)$ with classical CCA additionally assumes active donor coordinates span correlated support rather than uncorrelated variance directions). End-to-end subspace selection via the computable score-ranking selector `topRBasis` is mechanised for diagonal $C_{\text{white}} = \operatorname{diag}(\rho)$ across all $r \ge 1$ in `T1_parametric_2r_canonical_vs_varpca_separation` and instantiated on the $4 \times 16$ Sylvester–Hadamard witness $H_{16}$ ($\Omega = I_4, r = 2$; `T1_omega_i4_r2_hadamard16_witness` and Python Suite `T1`), where canonical `HBRI` matches `CCA` (`0`) whereas variance-PCA truncation diverges by `2r` (`4` on $H_{16}$).
- **Strict read-null nuisance separation (`T1_read_null_nuisance_cca_collapse_vs_hbri_recovery`, `T1_omega_rank2_r2_hadamard16_separation_witness`):** Using the computable score-ranking selector `topRBasis` (zero hardcoded bases), whenever $\ker(\widehat{\Omega}_{\text{read},B})$ carries shared nuisance with $\rho_{\text{nuis}} > \rho_{\text{fact}}$ under rank-$r$ compression, `CCA` locks onto the read-null block ($\widehat{\Omega}_{\text{read},B} T_{\text{CCA}} = 0$) whereas `HBRI` preserves the observable block ($\widehat{\Omega}_{\text{read},B} T_{\text{HBRI}} = \widehat{\Omega}_{\text{read},B}$) and separates strictly by $\|T_{\text{HBRI}} - T_{\text{CCA}}\|_F^2 = 2r > 0$ (`4` on $H_{16}$ with rank-2 $\Omega_B \neq I_4$).
- **Gauge equivariance & donor outlier invariance (`T1_hbriOperator_gauge_equivariant`, `T1_donor_orthogonal_outlier_invariance`):** Covariant under left isometries and strictly invariant to arbitrarily large donor perturbations orthogonal to $S_A$.

### Exact-$\mathbb{Q}$ Empirical Separation (`120/120` vs `<= 2/120`)

| Suite / Regime | Estimator / Control | Exact Recall | Notes |
| :--- | :--- | ---: | :--- |
| `T1` Clean ($H_{16}$) | Plato's Key ($s_{\text{PK}} = 2$) / Least-squares ($s_{\text{LS}} = 98/625$) | `1` / `0` | Exact noiseless reduction residual `0` |
| `T1` `313/25` (`12.52x`) outlier spike | Plato's Key ($s_{\text{PK}} \to 50/313$) / **MLP-Jacobian `HBRI`** | `0` / **`1`** | Both proportional and anisotropic factual spectra `1` |
| `T2` 15-seed cross-width ($d_A \in \{6,8,10\} \to d_B = 8$, `120` swaps) | Zero-oracle `mKNN` (L1$\to$L2 OLS) | `2/120` (`1/60`) | Picks L1 `15/15` (`2/3 > 71/180`); `120/120` nonzero $\phi$ ($\min\|\phi\|^2 \approx 2.147$) |
| `T2` 15-seed (`120` swaps) | Variance-ranked `PCA-3` / Classical `CCA-3` | `0/120` / `0/120` | `0` silent $s_{\text{PK}}$ fallbacks; lock onto $\rho_{\text{nuis}} > \rho_{\text{fact}}$ |
| `T2` 15-seed (`120` swaps) | Misspecified template-head $\widehat{\Omega}$ | `0/120` (`0`) | Honest white-box readout requirement |
| `T2` 15-seed (`120` swaps) | Derangement nulls (rand / shuf `HBRI` / shuf OLS) | `1/20, 1/40, 2/15` | Chance controls |
| `T2` 15-seed (`120` swaps) | **MLP-Jacobian `HBRI-3`** | **`120/120` (`1`)** | Annihilates $\ker(\widehat{\Omega}_{\text{read},B})$ before SVD |
| `T3` Clean `18x` Zipf 1-hop | Naive PK / sym `VecMap` / (dewhitened `VecMap`, `CCA`, `HBRI`) | `0` / `0` / `1` | Unsup. `VecMap` `16/16` init & CSLS on deranged $Z_B$ |
| `T3` Rank-3 nuisance 1-hop | `CCA-3` / unsup. `VecMap-3` / **`HBRI-3`** | `0` / `0` / **`1`** | Unweighted methods collapse under read-null nuisance |

This directly resolves both *ROSETTA*'s Theorem 1/Theorem 2 boundary (collapsing the arbitrary $\mathrm{SO}(K-r)$ null fibre before SVD selection so $\|\boldsymbol{z}_\perp\| \gg \|\boldsymbol{z}_\parallel\|$ cannot hijack the map) and *By Their Own Making* Proposition 1's correlated-nuisance gap.

---

## 4. Constructive Bottleneck Rank Obstruction & Grassmannian Holonomy

In `BottleneckHolonomyObstruction` (`30/30 []` Lean `4.36.0` theorems), fraction-free constructive Gaussian elimination (`findIntKernel` / `findRatKernel`, zero `Classical.choice`) proves a universal obstruction:

- **Universal Bottleneck Obstruction (`T3_bottleneck_rank_deficiency_obstruction`, `T3_embedded_subspace_cycle_bottleneck_obstruction`):** For *every* $d_{\text{hub}} < d_{\text{true}}$ and *every* rational pair $T_{H\leftarrow B} \in \mathbb{Q}^{d_{\text{hub}}\times d_{\text{true}}}$, $T_{B\leftarrow H} \in \mathbb{Q}^{d_{\text{true}}\times d_{\text{hub}}}$, `findRatKernel` computes a nonzero $v \in \ker(T_{H\leftarrow B})$ satisfying $\|(T_{B\leftarrow H} T_{H\leftarrow B} - I) v\|_2^2 = \|v\|_2^2 > 0$. The same obstruction lifts to any faithful embedded subspace traversing a narrower hub around a cycle.
- **Hub Zero-Holonomy (`T3_isometric_subspace_roundtrip_zero_holonomy`, `T3_cycle_ABA_faithful_zero_holonomy`, `T3_arbitrary_cycle_zero_holonomy`):** When $r_{\text{hub}} \ge r_{\text{true}}$ and per-model maps preserve left-isometric subspace coordinates, `T3_isometric_subspace_roundtrip_zero_holonomy` proves zero roundtrip holonomy even across rectangular widths ($d_B < d_A$); conditional on per-leg fixed-coordinate preservation ($T_{H\leftarrow M}(T_{M\leftarrow H} h) = h$ and $T_{A\leftarrow H} h = z$), `T3_cycle_ABA_faithful_zero_holonomy` and `T3_arbitrary_cycle_zero_holonomy` extend zero holonomy to `A -> B -> A` and arbitrary finite cycles by cocycle induction.
- **Exact `6 -> 4 -> 6` Bottleneck & 3-Plane Grassmannian Loop (`T3_bottleneck_6_4_6_witness`, `T3_plane_chain_loop_telescopes`, `T3_grassmannian_3plane_loop_witness`, Suite `T4`):**
  - Across $d_A = 6 \to d_B = 4 \to d_C = 6$ with a 2D non-hub complement in $B$ ($\|T_{B\leftarrow H} T_{H\leftarrow B} - I_4\|_F^2 = 2 > 0$) and disjoint calibration splits (`0..7` vs `8..15`), pairwise polar Procrustes incurs holonomy **`8/145`** and held-out divergence **`3984/145`**. Hub-factored `HBRI` achieves **`0`** in-span held-out error when $r_{\text{hub}} = 2 \ge r_{\text{true}} = 2$, whereas $r_{\text{hub}} = 2 < r_{\text{true}} = 3$ forces operator defect **`1`** and held-out error **`54`**.
  - Around three distinct non-identical 2-planes (`EPlaneA`, `EPlaneB`, `EPlaneC`) in $\mathbb{Q}^3$, certified pairwise $\mathrm{SO}(2)$ polar factors (`IsCertified2DPolarFactor`: $R^\top R = I_2, \det R = 1$, $S = R^\top(E_Y^\top E_X)$ symmetric with $S_{00} > 0, \det S > 0$) telescope to:

$$R_{\text{loop}} = R_{AC} R_{CB} R_{BA} = \begin{pmatrix} 323/325 & 36/325 \\ -36/325 & 323/325 \end{pmatrix} \neq I_2,$$

yielding exact fitted closed-cycle holonomy **`8/325 > 0`** (projector loop defect **`1,081,517 / 3,570,125 > 0`**) — an algebraic, trajectory-independent counterpart to *ROSETTA*'s empirical $\mathrm{SO}(K)$ angular velocity $\boldsymbol{\Omega}(t)$ (`13.1 rad/frame`).

---

## 5. Sparse-Edit Non-Interference vs. Dense Parametric Spillover

In `CSRSparseEditSoundness` (`43/43 []` Lean `4.36.0` theorems), we prove a sharp separation between copy-on-write Compressed Sparse Row (`CSR`) updates and dense associative weight patches:

- **Universal CSR Non-Interference & 2-Hop Soundness (`T2_csrMatVec_eq_denseMatVec`, `T2_csrCompose2Hop_soundness`, `T2_csrGraphEdit_preserves_valid`, `T2_csrGraphEdit_target_update`, `T2_csrGraphEdit_1hop_zero_spillover`, `T2_csrGraphEdit_2hop_zero_spillover`):** Copy-on-write single-relation edits (`O(N + E_r + R)` sharing untouched relation arrays) preserve graph validity, update the target edge exactly, agree with dense `(A_{r_1} A_{r_2} x)` under Gustavson (1978) composition, and guarantee **exact zero spillover** for every `(u', r') != (u, r)` at 1-hop and every 2-hop query whose intermediate support avoids `(u, r)`.
- **Inevitable Dense Weight-Patch Spillover (`T2_dense_rank1_ridge_spillover_obstruction`, `T2_dense_basis_inevitable_spillover`):** For any associative decoder $B\phi(q)$ and rank-1/ridge update $\Delta B = \delta \phi_e^\top / (\|\phi_e\|_2^2 + \lambda)$ ($\delta \neq 0, \lambda \ge 0$), every unedited key $\phi_u$ experiences exact drift:

$$\|(B + \Delta B)\phi_u - B\phi_u\|_2^2 \;=\; \left(\frac{\langle \phi_e, \phi_u \rangle}{\|\phi_e\|_2^2 + \lambda}\right)^2 \|\delta\|_2^2 \;>\; 0 \qquad \text{whenever } \langle \phi_e, \phi_u \rangle \neq 0.$$

Whenever unedited keys span the key space, no nonzero dense update can avoid collateral drift.

- **Concrete Witnesses:**
  - On the 24-entity sphere $V_{24}$ ($x^2 + y^2 + z^2 = 49$, `T2_csr_0_of_21_vs_dense_spillover_witness`), CSR editing produces **`0/21`** collateral changes vs **`19/21`** linear-key and **`21/21`** quadratic gated-MLP collateral changes across the same `21` unedited $V_{24}$ entities (with exact $u=0$ target interpolation verified).
  - In Python Suite `T3` (44-node CSR graph $\leftrightarrow$ 40-entity frozen gated MLP under `18x` Zipf skew, branching `degree = 2` and multi-path `weight = 2` Gustavson SpMM `1` vs greedy `0`, dark-memory unlock `1/4 -> 1`), symmetric before/after full-logit queries on `orig_graph` vs `edited_graph` achieve `3/3` canonical, `3/3` acronym, and `3/3` affected 2-hop accuracy (edited mean logit $\Delta L_2^2 \approx 11050.25 > 0$, frozen weights untouched) with **`0/21`** flips across the `21` CSR-routed unedited entities (`5` unedited orgs + `8` cities + `8` dark-memory entities) and **`0/5`** flips across the `5` unedited 2-hop researchers (`0` drift), versus **`16/21`** flips for a dense $k=3$ patch evaluated on the `21` unedited $V_{24}$ test entities (`indices 3..23`).

This explains both *Ladybug Memory* / *Latentpedia*'s locality and why *By Their Own Making*'s `OrthogonalExpandingLoRALinear` ($A_t V_{\text{in,ref}} = 0$) protects disjoint unseen domains ($U_\perp$) yet cannot prevent spillover when revising facts on shared entity keys ($\langle\phi_e,\phi_u\rangle \neq 0$). Under *RSInfer*'s microkernel binding hierarchy (`arXiv:2612.05815v1`), an externalised copy-on-write CSR store sits on the `live` (`r1`, `1.00 s`, zero drain) or fixed-address `state` (`r4`) rung, keeping model weights (`26.6 s` refits) and captured CUDA decode graphs intact.

---

## 6. Honest Scope, Sharpness Walls, and Conditional Hypothesis

Because automated verification benchmarks routinely suffer from boundary decay and hidden oracle leakage (Vasileva, 2026, *Recursive Self-Inflation*), we state explicitly both the sharp walls witnessed inside our own suite and the boundaries beyond which our claims do not yet extend.

### Explicit Novelty Ledger

| Tier | Classification | Specific Items |
| :--- | :--- | :--- |
| **Tier 0** | Classical / Prior-Art Algebra | Orthogonal Procrustes, $s_{\text{LS}} = \rho s_{\text{PK}}$ shrinkage, von Neumann trace ceiling, whitened/ZCA Procrustes / CCA / regularised CCA (Vinod, 1976) / reduced-rank regression (Izenman, 1975) / `VecMap` polar factor, Kalman/Moore realization framing, linear-probe XOR bounds (`<= 1/2` on $\mathbb{Q}^2$, `<= 3/4` on $\mathbb{Q}^3$; Minsky & Papert, 1969). |
| **Tier 1** | Verified Mechanised & Empirical Results | Live 3-arch anisotropy & grafting diagnostics (`69.8%–99.4%` closure, `+17.8%..+78.8%` KL cut, Holm $p=0.0030$, with honest failures on criteria 1 and 3); `HBRI` `120/120` vs `<= 2/120` read-null separation; Pure-`Init` Lean `4.36.0` (`353/353 []`: `132` domain + `221` core, `0` Mathlib) constructive bottleneck holonomy (`findRatKernel`, `8/325`) & CSR `0/21` non-interference proofs; pure-stdlib exact-$\mathbb{Q}$ suite + `25/25` fail-closed negative controls (`22` malformed-input/guard + `3` internal detector tamper checks). |
| **Tier 2** | Conditional Architectural Hypothesis *(Untested at Production Scale)* | **Zero-Donor CSR $\to$ `HBRI` $\to$ 1-Slot Neutral Placeholder Memory Bus** served as a `live`/fixed-address state unit atop frozen weights and CUDA decode graphs. |

### Sharpness Walls & Limitations

- **Context-conflict ramp & linear XOR bounds (`T5`):** Neutral placeholder injection achieves `1`, while ramping conflicting prior strength `[0, 60, 120, 242, 260]` degrades recall monotonically across all `8` test entities: `["1", "1", "1/2", "1/4", "0"]` (mean `11/20`, terminal `0`). Universal linear-probe XOR bounds (`<= 1/2` homogeneous over $\mathbb{Q}^2$, `<= 3/4` affine over $\mathbb{Q}^3$; Minsky & Papert, 1969) apply strictly to linear probes, distinct from degree-2 gated MLPs.
- **Exact-$\mathbb{Q}$ spectral domain:** All exact-$\mathbb{Q}$ spectral routines operate strictly on rational-square distinct-spectrum PSD/SVD inputs and fail closed (`ERR_NON_SQUARE_Q`, `ERR_EIGENSPACE_DEGENERATE`) outside that domain with zero silent fallbacks; general floating-point LLM spectra require Tikhonov regularisation $(\widehat{\Sigma} + \lambda I)^{-1/2}$.
- **White-box readout requirement:** `HBRI` requires white-box weight or perturbation-Jacobian access to Recipient $B$; misspecified template-head $\widehat{\Omega}$ drops recall from `1` to `0`.
- **Synthetic witness scope:** In `T4`, held-out test vectors lie inside the 2D calibration span (`rank(cal | test) == 2`), making the `0` recovery residual an in-span algebraic consistency check (whereas `8/325` and `r_hub < r_true` defects `1`/`54` are structural obstructions). In `T3`, unedited collateral paths share no edges with edited nodes, whereas Lean's `T2_csrGraphEdit_*_zero_spillover` theorems hold universally across arbitrary graph topologies.
- **Pre-registered falsification gates for Tier 2 live small-LLM testing (`Qwen2.5-0.5B/1.5B`, `SmolLM2-360M`, `16`-relation disjoint-subject CounterFact):** Reject the Tier 2 sparse memory bus unless (1) rank-32 Jacobian `HBRI` beats `PCA-32`, `CCA-32`, and `VecMap-32` by `>= +5 pp` under shared template nuisance, (2) regularised `HBRI` CSR injection beats unwhitened CSR Procrustes by `>= +10 pp` on Zipf-tail entities while matching or beating `CCA`/`VecMap`, and (3) 2-hop `A_{r_2} A_{r_1}` CSR + 1-slot neutral placeholder injection beats implicit 2-hop prompt recall by `>= +20 pp` at matched KV budget.

---

## References

- Artetxe, M., Labaka, G., & Agirre, E. (2018). *A Robust Self-Learning Method for Fully Unsupervised Cross-Lingual Mappings of Word Embeddings*. ACL 2018.
- Buehler, M. J. (2026). *By Their Own Making: Shared Representations, Emergent Capabilities, and the Discovery Regime in Science*. `alphaXiv:2611.shared-representations-scientific-discovery` (v3).
- Cheng, V., Liu, J., Yau, M., & Ré, C. (2026). *Plato's Key*. Stanford Hazy Research (`hazyresearch.stanford.edu/blog/2026-11-25-platos-key`).
- Conneau, A., Lample, G., Ranzato, M., Denoyer, L., & Jégou, H. (2018). *Word Translation Without Parallel Data (MUSE)*. ICLR 2018.
- Csiszárik, A., Kőrösi-Szabó, P., Matszangosz, Á. K., Papp, G., & Varga, D. (2021). *Similarity and Matching of Neural Network Representations*. NeurIPS 2021.
- Garcia, R., Liu, J., Junkins, R., Eyuboglu, S., Rudra, A., & Ré, C. (2026). *MLPs are Hebbians: Constructing Efficient Fact-Storing MLPs for Transformers*. COLM 2026 (`arXiv:2607.10034`).
- Gekhman, Z., Ben David, E., Orgad, H., Ofek, E., Belinkov, Y., Szpektor, I., Herzig, J., & Reichart, R. (2025). *Inside-Out: Hidden Factual Knowledge in LLMs*. `arXiv:2503.15299`.
- Ghandeharioun, A., Caciularu, A., Pearce, A., Dixon, L., & Geva, M. (2024). *Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models*. ICML 2024.
- Grave, E., Joulin, A., & Berthet, Q. (2019). *Unsupervised Alignment of Embeddings with Wasserstein Procrustes*. AISTATS 2019 (`arXiv:1805.11222`).
- Gustavson, F. G. (1978). *Two Fast Algorithms for Sparse Matrices: Multiplication and Permuted Transposition*. ACM TOMS, 4(3), 250–269.
- Hotelling, H. (1936). *Relations Between Two Sets of Variates*. Biometrika, 28(3–4), 321–377.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). *The Platonic Representation Hypothesis*. ICML 2024 (`arXiv:2405.07987`).
- Izenman, A. J. (1975). *Reduced-Rank Regression for the Multivariate Linear Model*. Journal of Multivariate Analysis, 5(2), 248–264.
- Kalman, R. E. (1963). *Mathematical Description of Linear Dynamical Systems*. SIAM J. Control, 1(2), 152–192.
- Ladybug Memory (2026). *Latentpedia — Open Knowledge in Latent Space* (`latentpedia.org/`; Icebug Arrow CSR benchmarks at `ladybugmem.ai/icebug/`).
- Ladybug Team (2026). *Graph Based Continuous Learning* (`blog.ladybugmem.ai/post/ladybug-memory/`).
- Lee, A. J. (2026). *ROSETTA: Rotation Subspace Estimation for Training-free Transmodal Alignment*. `arXiv:2610.12871v1`.
- Mikolov, T., Le, Q. V., & Sutskever, I. (2013). *Exploiting Similarities among Languages for Machine Translation*. `arXiv:1309.4168`.
- Minsky, M., & Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.
- Moore, B. C. (1981). *Principal Component Analysis in Linear Systems: Controllability, Observability, and Model Reduction*. IEEE TAC, 26(1), 17–32.
- Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO 2007.
- Schönemann, P. H. (1966). *A Generalized Solution of the Orthogonal Procrustes Problem*. Psychometrika, 31(1), 1–10.
- Vasileva, M. I. (2026). *Old Keys, New Locks: Placing Plato's Key in the History of Representation Alignment* (`mariya.fyi/posts/platos-key`); *Recursive Self-Inflation* (`mariya.fyi/posts/recursive-self-inflation.html`).
- Vinod, H. D. (1976). *Canonical Ridge and Econometrics of Joint Production*. Journal of Econometrics, 4(2), 147–166.
- von Neumann, J. (1937). *Some Matrix-Inequalities and Metrization of Matric-Space*. Tomsk Univ. Review, 1, 286–300.
- Wu, T., Gao, W., Fan, R., Chang, C., Lu, H., Tao, Y., Yu, Y., & Wang, W. (2026). *RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement*. `arXiv:2612.05815v1`.
