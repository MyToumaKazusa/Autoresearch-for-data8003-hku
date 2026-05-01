# AutoResearch Agent for Improving Diffusion Sampling on CIFAR-10

**DATA8003 Assignment Report**

## 1. Baseline Description and FID

We use the NVIDIA EDM pretrained checkpoint (`baseline-cifar10-32x32-uncond-vp.pkl`) as the fixed diffusion model. The baseline sampler configurations follow the EDM default settings:

| Budget | Solver | Steps | NFE | Discretization | Schedule | Stochastic | FID |
|--------|--------|------:|----:|----------------|----------|:----------:|----:|
| NFE <= 20 | Euler | 20 | 20 | EDM | linear | No | 13.918 |
| NFE <= 50 | Heun | 25 | 49 | EDM | linear | No | 7.767 |

For NFE <= 20, the baseline uses the Euler solver with 20 steps (1 NFE per step). For NFE <= 50, the baseline uses the Heun solver with 25 steps (2 NFE per step, totaling 49 NFE). Both use the EDM discretization with a linear noise schedule and no stochastic noise injection.

## 2. Modifications Explored by the AutoResearch Agent

Our AutoResearch agent implements a simple propose-evaluate-update loop. In each iteration, the agent:

1. Reads the current best sampler configuration and all past trial results.
2. Proposes a new sampler configuration by perturbing one or more hyperparameters.
3. Runs generation (5,000 images) and evaluates FID against CIFAR-10 reference statistics.
4. Records the result and updates its internal state to guide the next proposal.

The agent explored the following dimensions of the sampling configuration space:

- **Solver type**: Euler (1 NFE/step) vs. Heun (2 NFE/step)
- **Number of steps**: Ranging from 9 to 25 depending on the budget
- **Discretization scheme**: EDM, VP, VE, iDDPM
- **Noise schedule**: linear, VP, VE
- **Signal scaling**: none, VP
- **Stochastic noise injection**: on/off, with noise scales from 0.01 to 0.1

A total of 20 search trials were conducted for each budget setting (NFE <= 20 and NFE <= 50), plus one baseline anchor trial each.

## 3. Which Modifications Helped and Which Did Not

### Modifications that helped

**Switching from Euler to Heun solver (NFE <= 20):** This was the single most impactful change. The Heun solver uses 2 NFE per step but achieves much higher accuracy per step. With 10 Heun steps (19 NFE), FID dropped from 13.918 to 9.014 — a 35% improvement. This demonstrates that under tight budgets, spending NFE on higher-order corrections is more efficient than taking more low-order steps.

**Adding small stochastic noise (both budgets):** Injecting a small amount of stochastic noise during sampling consistently improved FID:
- NFE <= 20: noise_scale=0.02 improved FID from 9.014 to **8.811** (best result)
- NFE <= 50: noise_scale=0.1 improved FID from 7.767 to **7.424** (best result)

The stochastic noise acts as a form of regularization during the denoising trajectory, helping correct accumulated discretization errors.

**Reducing steps slightly below maximum (NFE <= 50):** Using 24 Heun steps (47 NFE) instead of 25 (49 NFE) slightly improved FID, suggesting that the EDM time discretization at 24 steps provides a marginally better distribution of timesteps.

### Modifications that did not help

**VP and VE discretization/schedule:** Switching from EDM discretization to VP or VE caused catastrophic degradation. For example:
- VP schedule + VP discretization: FID = 353.9 (NFE <= 20, trial 11)
- VE schedule: FID = 400.1 (NFE <= 20, trial 12)
- iDDPM + VE schedule: FID = 439.2 (NFE <= 20, trial 14)

This is expected because the pretrained model was trained with the EDM framework. Using a mismatched discretization or schedule means the sampler visits noise levels the model was not optimized for.

**VP signal scaling:** Adding VP scaling degraded results (FID = 292.9 in trial 19 for NFE <= 20). The model expects unscaled inputs.

**Euler solver with fewer steps (NFE <= 20):** Euler with 17-18 steps performed worse than the 20-step baseline (FID 15.1-15.5), confirming that simply reducing Euler steps without switching to a higher-order method is counterproductive.

**Excessive noise scale:** While moderate stochastic noise helped, the optimal noise scale differed by budget. For NFE <= 20, noise_scale=0.05 (FID=8.872) was slightly worse than 0.02 (FID=8.811), indicating that the optimal noise level is budget-dependent.

## 4. Interpretation of Results

The experimental results reveal several key insights about diffusion sampling:

**Higher-order solvers dominate under tight NFE budgets.** The Heun solver (a second-order method) consistently outperformed Euler (first-order) when the NFE budget is fixed. For NFE <= 20, Heun with 10 steps (19 NFE) achieved FID 8.811, while Euler with 20 steps (20 NFE) only reached 13.918. This 37% improvement comes from the fact that each Heun step computes a more accurate update by evaluating the score function twice and averaging, which reduces local truncation error from O(h^2) to O(h^3).

**The EDM discretization is critical for EDM-trained models.** All trials that deviated from the EDM discretization or linear schedule produced dramatically worse results (FID > 75, often > 300). This confirms that the noise level distribution during sampling must match the training distribution. The EDM framework uses a specific sigma schedule optimized for the model, and alternative discretizations (VP, VE, iDDPM) place sampling points at suboptimal noise levels.

**Stochastic noise injection provides a small but consistent improvement.** Adding controlled stochasticity during sampling improved FID by 0.2-0.3 in both budget settings. This aligns with the theoretical understanding that stochastic samplers can correct for accumulated discretization errors by introducing controlled randomness that keeps the sampling trajectory closer to the true probability flow. The optimal noise scale is larger for higher NFE budgets (0.1 for NFE <= 50 vs. 0.02 for NFE <= 20), likely because more steps provide more opportunities to correct noise-induced deviations.

**Diminishing returns at higher NFE budgets.** The NFE <= 50 baseline (FID 7.767) was already close to optimal, leaving only 0.343 FID points of improvement. In contrast, the NFE <= 20 baseline had substantial room for improvement (5.106 FID points). This suggests that the EDM default configuration is already well-tuned for moderate budgets, and the main gains come from solver selection under tight constraints.

## 5. Final Results and Improvement Summary

| Budget | Baseline FID | Best FID | Improvement | Improvement (%) |
|--------|------------:|----------:|-----------:|----------------:|
| NFE <= 20 | 13.918 | 8.811 | 5.107 | 36.7% |
| NFE <= 50 | 7.767 | 7.424 | 0.343 | 4.4% |

**Best configuration for NFE <= 20:** Heun solver, 10 steps (19 NFE), EDM discretization, linear schedule, stochastic with noise_scale=0.02.

**Best configuration for NFE <= 50:** Heun solver, 24 steps (47 NFE), EDM discretization, linear schedule, stochastic with noise_scale=0.1.

The AutoResearch agent successfully improved FID over the baseline in both budget settings. The largest gain came from the NFE <= 20 case, where switching from Euler to Heun and adding light stochastic noise reduced FID by 36.7%. For NFE <= 50, the improvement was more modest (4.4%) since the baseline was already near-optimal. Across all 40 search trials, the agent identified that the combination of (1) Heun solver, (2) EDM discretization with linear schedule, and (3) moderate stochastic noise injection forms the optimal sampling strategy for this pretrained model.
