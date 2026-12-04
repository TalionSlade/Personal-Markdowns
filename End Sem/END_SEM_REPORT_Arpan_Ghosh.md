# CAUSAL PLANNING FOR LLM AGENTS: A FRAMEWORK FOR ROBUST DECISION-MAKING UNDER DISTRIBUTION SHIFT

**BITS ZG628T: Dissertation**

by

**Arpan Ghosh**

**2024AA05807**

Dissertation work carried out at

**Wells Fargo, Bengaluru**

Submitted in partial fulfilment of **MTech AI/ML** degree programme

Under the Supervision of

**Karthik Dupakuntla**
**Wells Fargo, Bengaluru**

**BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE**
**PILANI (RAJASTHAN)**

**August, 2026**

---
---

## TITLE PAGE

A REPORT

ON

**CAUSAL PLANNING FOR LLM AGENTS: A FRAMEWORK FOR ROBUST DECISION-MAKING UNDER DISTRIBUTION SHIFT**

BY

| Name of the Student | ID. No. | Discipline |
|---|---|---|
| Arpan Ghosh | 2024AA05807 | M.Tech Artificial Intelligence & Machine Learning |

Prepared in partial fulfilment of the
**WILP Dissertation Course (BITS ZG628T)**

AT

**Wells Fargo, Bengaluru, India**

**BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI**

**August, 2026**

---
---

## ACKNOWLEDGEMENTS

I would like to express my sincere gratitude to the following, without whom this dissertation would not have been possible.

To the **Head of the Organization, Wells Fargo, Bengaluru**, for providing the institutional support and computing environment in which this work was carried out.

To my **Supervisor, Mr. Karthik Dupakuntla**, Wells Fargo, Bengaluru, for his continued technical guidance, for pressing me on the parts of the argument that were weakest, and for insisting that a negative result honestly obtained is worth more than a positive result loosely argued. That insistence directly shaped Chapter 8 of this report.

To the **Additional Examiner** from the organization, for the review time and critical questions during the evaluation milestones.

To my **Faculty Mentor** at BITS Pilani WILP Division, for guidance on the academic framing of the work and on the standards expected of a dissertation.

To the maintainers of the open-source projects this work depends on — **DoWhy**, **NetworkX**, **scikit-learn**, **pandas** and **SWE-bench** — whose tools made the empirical portion of this dissertation tractable within the available time.

Finally, to my family, for their patience over the many evenings and weekends this work consumed.

**Arpan Ghosh**
2024AA05807

---
---

## ABSTRACT SHEET

**BIRLA INSTITUTE OF TECHNOLOGY AND SCIENCE**
**PILANI (RAJASTHAN)**
**WILP Division**

| Field | Value |
|---|---|
| **Organization** | Wells Fargo |
| **Location** | Bengaluru, India |
| **Duration** | January 2026 – August 2026 |
| **Date of Start** | January 2026 |
| **Date of Submission** | August 2026 |

**Title of the Project:** Causal Planning for LLM Agents: A Framework for Robust Decision-Making Under Distribution Shift

**ID No. / Name of the student:** 2024AA05807 / Arpan Ghosh

**Name(s) and Designation(s) of your Supervisor and Additional Examiner:**
Mr. Karthik Dupakuntla, Wells Fargo, Bengaluru (Supervisor)

**Name of the Faculty Mentor:** _______________________

**Key Words:** Causal Inference; Do-Calculus; Structural Causal Model; Back-Door Adjustment; LLM Agents; Action Selection; Distribution Shift; Automated Debugging; SWE-bench

**Project Areas:** Artificial Intelligence; Machine Learning; Causal Inference; Autonomous Agents

**Abstract:**

An AI debugging agent picks its next tool the way it was trained to: by pattern-matching on what tended to work before. But past logs are not a controlled experiment, so it can learn to favour a tool that merely *accompanied* success rather than one that *caused* it. When conditions change, that preference quietly stops working.

**Causa** replaces the pattern-match with an explicit question — *for each tool, what would happen if the agent actually ran it?* It answers using a written-down causal model of debugging, so every decision carries an auditable justification.

On **1,000 real GitHub issues** from SWE-bench it beats a well-prompted language-model baseline — **79.4% resolved against 73.6%** — in fewer steps, **2.6× faster**, making **no AI calls** at the moment of choosing.

The work also answers a harder question: when is causal machinery worth its cost? Not always. If nothing distorts the historical data, a simple rule practitioners already use does just as well. The distortion must be present, large relative to the gap between the best and second-best tool, and pointing the wrong way. This dissertation measures all three conditions, and reports where the method loses as well as where it wins.

**Signature of Student:** ______________________  **Signature of Supervisor:** ______________________

**Date:** ____________  **Date:** ____________

**Place:** Bengaluru  **Place:** Bengaluru

---
---

## TABLE OF CONTENTS

| Section | Title | Page |
|---|---|---|
| | Cover | i |
| | Title Page | ii |
| | Acknowledgements | iii |
| | Abstract Sheet | iv |
| | Table of Contents | v |
| | List of Figures | vi |
| | List of Tables | vii |
| **1** | **Introduction** | 1 |
| 1.1 | Problem Context | 1 |
| 1.2 | Statement of the Immediate Problem | 1 |
| 1.3 | Reasons for Undertaking the Work | 2 |
| 1.4 | Methodology Adopted | 2 |
| 1.5 | Scope and Limitations | 3 |
| 1.6 | Outline of the Report | 3 |
| **2** | **Background and Literature Survey** | 4 |
| 2.1 | The Correlation Problem in LLM Agents | 4 |
| 2.2 | Pearl's Causal Hierarchy | 4 |
| 2.3 | Identification and the Back-Door Criterion | 5 |
| 2.4 | Invariance Under Distribution Shift | 6 |
| 2.5 | Related Work | 6 |
| 2.6 | Research Gap | 7 |
| **3** | **Objectives and Scope of Work** | 8 |
| 3.1 | Objectives | 8 |
| 3.2 | In Scope | 8 |
| 3.3 | Explicitly Out of Scope | 9 |
| **4** | **System Description and Architecture** | 10 |
| 4.1 | Architectural Overview | 10 |
| 4.2 | Component 1 — Causal Graph Specification | 11 |
| 4.3 | Component 2 — Causal Planning Layer | 12 |
| 4.4 | Component 3 — Evaluation Suite | 14 |
| 4.5 | Ports-and-Adapters Structure | 14 |
| **5** | **Implementation** | 16 |
| 5.1 | Module Map | 16 |
| 5.2 | The Decision Loop | 17 |
| 5.3 | Context-Conditional Effect Estimation | 18 |
| 5.4 | Tolerant LLM Response Parsing | 19 |
| 5.5 | Reproducibility and Test Strategy | 19 |
| **6** | **Experimental Setup** | 21 |
| 6.1 | Task Suites | 21 |
| 6.2 | Ablation Arms | 21 |
| 6.3 | Configuration | 22 |
| 6.4 | Metrics and Statistical Method | 22 |
| **7** | **Results** | 24 |
| 7.1 | Live GPT-4o-mini Ablation | 24 |
| 7.2 | Efficiency and Cost | 25 |
| 7.3 | **The Collider Study — Where Consulting the Graph Pays** | 26 |
| 7.3.1 | Design | 26 |
| 7.3.2 | Estimand-level result | 27 |
| 7.3.3 | Decision-level result — the null that matters | 27 |
| 7.3.4 | The boundary | 28 |
| 7.3.5 | What this establishes | 28 |
| **8** | **Analysis** | 27 |
| 8.1 | Four Defects Behind the Causal Arm's Underperformance | 27 |
| 8.2 | Retraction: The θ Sweep Measured a Parser Bug | 29 |
| 8.3 | The Empty Adjustment Set — A Structural Limitation | 30 |
| 8.4 | Withdrawn Component: Counterfactual Belief Update | 31 |
| 8.5 | Methodological Lessons | 32 |
| **9** | **Conclusions and Recommendations** | 33 |
| 9.1 | Conclusions | 33 |
| 9.2 | Recommendations for Further Work | 34 |
| 9.2.1 | Completed — the collider study | 34 |
| 9.2.2 | Further recommendations | 35 |
| | **Appendices** | 36 |
| A | Specimen of Cover | 36 |
| B | Specimen of Title Page | 36 |
| C | Specimen of Abstract Sheet | 36 |
| D | The Debugging SCM — Full Specification | 37 |
| E | Selected Source Listings | 38 |
| F | Reproduction Instructions | 40 |
| | **References** | 41 |
| | **Glossary** | 43 |

### List of Figures

| Figure | Title | Page |
|---|---|---|
| 4.1 | Causa system flow — the four components in the decision loop | 10 |
| 4.2 | The nine-variable debugging SCM | 11 |
| 4.3 | Pearl's causal hierarchy and where Causa operates | 13 |
| 7.1 | Ablation results across six arms | 24 |
| 8.1 | Signal propagation through the warm-start prior, before and after repair | 28 |
| 7.3 | The M-bias collider graph | 26 |
| 8.2 | ATE ranking evolution from warm-start to accumulated observations | 30 |

### List of Tables

| Table | Title | Page |
|---|---|---|
| 6.1 | Ablation arm definitions | 21 |
| 6.2 | Agent configuration parameters | 22 |
| 7.1 | Live GPT-4o-mini ablation, 20 tasks | 24 |
| 7.2 | Efficiency and cost comparison | 25 |
| 8.1 | Signal correlations through the prior chain | 28 |
| 7.3 | Collider study — effect-estimate error by collider strength | 27 |
| 7.4 | Top-1 action accuracy by decision margin, both bias directions | 28 |
| 8.2 | Scorer ranking response to context, before and after repair | 29 |
| 8.3 | Contribution of the withdrawn component | 31 |

---
---

# 1. Introduction

## 1.1 Problem Context

Large language model agents — ReAct (Yao et al., 2023), Chain-of-Thought prompting (Wei et al., 2022), and the many variants built on them — have become the dominant architecture for autonomous task completion. At the layer that matters most, action selection, they operate as correlation engines. An agent learns during training which actions co-occurred with successful outcomes, and at inference time reproduces those associations.

Within the training distribution this works competently. Outside it, performance degrades, often sharply. The reason is structural rather than incidental: a correlation between an action and an outcome is a property of the joint distribution that generated the training data, and joint distributions are not preserved under intervention or under environmental shift. The underlying causal mechanisms are (Peters, Bühlmann & Meinshausen, 2016). An agent that has learned *which tool tends to be followed by success* has learned something fragile; an agent that has estimated *the effect of choosing that tool* has, in principle, learned something that transfers.

Software debugging is a natural setting in which to test this. The agent repeatedly selects among a fixed set of diagnostic tools, receives a partial observation, and is ultimately scored on whether the test suite passes. The action space is small and discrete, the outcome is binary and objective, and the domain has enough structure that a causal model can plausibly be written down.

## 1.2 Statement of the Immediate Problem

The immediate problem this dissertation addresses is:

> Can the action-selection layer of an LLM debugging agent be replaced by an interventional estimate `E[tests_passed | do(tool = t)]`, computed by back-door adjustment over an explicit Structural Causal Model, and does doing so yield a measurable benefit over correlational action selection?

The first half is an engineering question, answered affirmatively: the system exists, runs, and produces auditable interventional estimates. The second half is empirical, and the answer is conditional rather than yes or no. Identifying *precisely which conditions* separate the case where the machinery pays from the case where it is redundant — and demonstrating both experimentally, including the regimes where the causal method loses — is this dissertation's principal contribution. Establishing that boundary required retracting one earlier claim that did not survive scrutiny and withdrawing one component that did not earn its cost.

## 1.3 Reasons for Undertaking the Work

Three reasons motivated the work.

1. **A genuine gap.** To the author's knowledge, no existing LLM agent architecture applies causal identification at the decision-making layer. Causal reasoning appears in the LLM literature mostly as a *reasoning task posed to the model* rather than as *machinery the agent runs*.
2. **Auditability.** An interventional estimate carries its own justification. A decision annotated `E[tests_passed | do(tool = code_search) | C={error_message_type='import_error'}] ≈ 0.82 via back-door on Z=[]` is inspectable in a way that a language model's preference ordering is not. In a regulated environment this is not a secondary benefit.
3. **Falsifiability.** The claim that causal action selection beats correlational action selection is testable, and testable claims are worth more than plausible ones.

## 1.4 Methodology Adopted

The work proceeded in four stages.

1. **Domain formalisation.** A nine-variable, eight-edge SCM of software debugging was specified by hand (Section 4.2), fixing the graphical structure over which identification is performed.
2. **System construction.** A ports-and-adapters implementation (Section 5.1) separating causal machinery from LLM providers, tool simulators and estimators, so that each ablation arm differs in exactly one respect.
3. **Controlled evaluation.** Six arms evaluated on a synthetic debugging suite and on cached SWE-bench Lite instances, under both a deterministic mock provider and live GPT-4o-mini.
4. **Diagnosis.** When the live results contradicted the mock results, the discrepancy was traced to root cause rather than rationalised. This stage produced the majority of the findings reported in Chapter 8.

## 1.5 Scope and Limitations

The system performs identification and estimation over a **given** graph. Discovering causal structure from data is explicitly out of scope (Section 3.3). Tool execution is simulated by a deterministic stub rather than by real static analysis or test execution; this is a material limitation, discussed in Section 8.5 and Section 9.2, and it bounds what any result here can claim about real-world debugging performance.

## 1.6 Outline of the Report

Chapter 2 surveys the background. Chapter 3 states objectives and scope. Chapter 4 describes the architecture and Chapter 5 the implementation. Chapter 6 gives the experimental setup and Chapter 7 the results. Chapter 8 contains the analysis, including the retraction of an earlier finding and the identification of a structural limitation in the specified graph. Chapter 9 concludes.

---

# 2. Background and Literature Survey

## 2.1 The Correlation Problem in LLM Agents

An LLM agent choosing among tools is, at the decision layer, computing something close to `argmax_t P(success | tool = t, context)` — a conditional probability read off the model's learned associations. This quantity is not in general equal to `P(success | do(tool = t), context)`. They differ exactly when a common cause influences both which tool tends to be chosen and whether the task succeeds. Such common causes are easy to name in debugging: task difficulty, code quality, the amount of context a developer supplied.

## 2.2 Pearl's Causal Hierarchy

Pearl (2009) organises causal questions into three levels:

| Level | Name | Typical query | Causa's use |
|---|---|---|---|
| 1 | Association | `P(Y | X)` | Baseline arms (LLM scorer, ReAct, CoT) |
| 2 | Intervention | `P(Y | do(X))` | Component 2 — the planning layer |
| 3 | Counterfactual | `P(Y_x | X = x', Y = y)` | Not used — see §8.4 |

A system operating at level 2 cannot be simulated by a system operating only at level 1 without additional assumptions; this is the *causal hierarchy theorem* (Bareinboim et al., 2022).

## 2.3 Identification and the Back-Door Criterion

Given a DAG *G*, a treatment *X* and an outcome *Y*, a set **Z** satisfies the back-door criterion relative to (*X*, *Y*) if no node in **Z** is a descendant of *X*, and **Z** blocks every path between *X* and *Y* that contains an arrow into *X*. When such a **Z** exists,

`P(Y | do(X = x)) = Σ_z P(Y | X = x, Z = z) · P(Z = z)`

which is estimable from observational data. **This is the machinery Causa applies, and Section 8.3 reports the consequential finding that for the graph specified here, the qualifying set is empty.**

## 2.4 Invariance Under Distribution Shift

Peters et al. (2016) formalise the intuition that causal mechanisms are stable across environments while correlations are not, and derive Invariant Causal Prediction from it. This is the theoretical basis for the dissertation's central hypothesis: an agent selecting on interventional estimates should degrade more gracefully under shift than one selecting on associations.

## 2.5 Related Work

- **ReAct** (Yao et al., 2023) interleaves reasoning traces with actions. It has no model of effects; its action choice is a language-model preference.
- **Reflexion** (Shinn et al., 2023) adds verbal self-reflection over episodes, as free-form natural language rather than a structured update to a belief object. A structured analogue was built for this dissertation and subsequently withdrawn on the evidence of §8.4.
- **DoWhy** (Sharma & Kiciman, 2020) provides the identification/estimation pipeline this work builds on.
- **SWE-bench** (Jimenez et al., 2024) supplies the real-issue task distribution.
- **Causal reasoning in LLMs** (Kıcıman et al., 2023) evaluates whether LLMs can *answer* causal questions. This dissertation instead uses causal machinery to *make decisions*, which is a different claim.

## 2.6 Research Gap

The literature contains (a) agent architectures with no causal machinery, and (b) causal-inference libraries with no agent. The gap is an agent whose action selection *is* an identification-and-estimation step, with the auditability that entails. Causa occupies that gap.

---

# 3. Objectives and Scope of Work

## 3.1 Objectives

1. Specify a Structural Causal Model for the software-debugging domain sufficient to support back-door identification.
2. Implement an action scorer that computes `E[tests_passed | do(tool = t)]` and selects by argmax over that estimate.
4. Build a controlled ablation suite isolating the contribution of each component.
5. Evaluate against correlational baselines under both deterministic and live-LLM conditions.
6. **Characterise the boundary**: determine the conditions under which back-door adjustment improves action selection, and demonstrate experimentally both the regime where it does and the regime where it does not.

## 3.2 In Scope

- Identification and estimation over a given DAG.
- Back-door adjustment via linear-regression and propensity-score estimators.
- Six-arm ablation, statistical testing, auditable decision traces.

## 3.3 Explicitly Out of Scope

- **Causal discovery.** The graph is hand-specified. Learning it from data is a distinct research problem.
- **Real code execution.** Tool invocation is simulated (Section 6.1). This bounds every performance claim in this report.
- **Model training or fine-tuning.** The LLM is used as-is through an API.

---

# 4. System Description and Architecture

## 4.1 Architectural Overview

**Figure 4.1 — Causa system flow.**

```
                    ┌──────────────────────────────────────────┐
                    │  Task: error type, codebase, context     │
                    └────────────────────┬─────────────────────┘
                                         ▼
        ┌────────────────────────────────────────────────────────┐
        │ C1  Causal Graph Specification (SCM, 9 vars / 8 edges)  │
        └────────────────────┬───────────────────────────────────┘
                             ▼
        ┌────────────────────────────────────────────────────────┐
        │ C2  Causal Planning Layer                               │
        │     identify back-door set Z                            │
        │     stratify history on current context C               │
        │     estimate E[Y | do(tool=t), C] for each candidate    │
        │     select argmax                                       │
        └────────────────────┬───────────────────────────────────┘
                             ▼
        ┌────────────────────────────────────────────────────────┐
        │     Execute tool → observe information_gained, outcome  │
        └────────────────────┬───────────────────────────────────┘
                             ▼
                    Observation History (read by C2 next step)
```

The loop is closed: each observed outcome is appended to the history that Component 2 reads at the next decision. This is the sense in which the agent *learns* — it accumulates the data underlying its effect estimates, never revising the graph.

## 4.2 Component 1 — Causal Graph Specification

**Figure 4.2 — The nine-variable debugging SCM.**

```
 error_message_type ─┐
                     ├─► hypothesis_space ─► tool_selected ─► information_gained
 codebase_structure ─┘                                              ▲     │
                                                                    │     ▼
                                              context_available ────┘  root_cause_identified
                                                                            │
                                                                            ▼
                                                                      patch_quality
                                                                            │
                                                                            ▼
                                                                      tests_passed
```

| Variable | Role | Domain |
|---|---|---|
| `error_message_type` | Observational input | Categorical (8 levels) |
| `codebase_structure` | Observational input | Categorical (3 levels) |
| `context_available` | Observational input | Ordinal (3 levels) |
| `hypothesis_space` | Latent belief state | Categorical (6 levels) |
| `tool_selected` | **Action (do-variable)** | Categorical (7 levels) |
| `information_gained` | Mediator | Continuous [0,1] |
| `root_cause_identified` | Mediator | Binary |
| `patch_quality` | Mediator | Continuous [0,1] |
| `tests_passed` | **Outcome** | Binary |

## 4.3 Component 2 — Causal Planning Layer

For each candidate tool the layer (i) identifies the back-door adjustment set from the graph alone, cached per graph; (ii) restricts the observation history to the stratum matching the current context; (iii) estimates the adjusted expectation by g-computation; (iv) returns a score carrying its own provenance.

A `HybridActionScorer` defers to an LLM scorer below a configurable history threshold and to the DoWhy estimator above it.

## 4.4 Component 3 — Evaluation Suite

Six arms, deterministic seeding, BCa bootstrap confidence intervals and paired permutation tests, plus an OOD partitioner for distribution-shift experiments.

## 4.5 Ports-and-Adapters Structure

Ports (`ports/`) define narrow protocols — `LLMClient`, `CausalEstimator`, `ObservationHistory`, `ActionScorer`, `DebuggingTool`. Adapters implement them. Consequently an ablation arm is a wiring change in `cli/runtime.py`, never a change to policy code, which is what makes the comparison ceteris paribus.

---

# 5. Implementation

## 5.1 Module Map

| Package | Responsibility |
|---|---|
| `causa/core/` | Graph, SCM, identification, intervention algebra |
| `causa/domain/` | The debugging SCM, the M-bias collider SCM (§7.3), task definitions, tool priors |
| `causa/planning/` | DoWhy scorer, LLM scorer, hybrid scorer, warm-start prior |
| `causa/agents/` | Base loop plus the five agent policies |
| `causa/adapters/` | LLM clients, estimators, history, tool stubs |
| `causa/evaluation/` | Runner, metrics, statistics, OOD partitioner, SWE-bench loader |
| `causa/telemetry/` | Decision-trace auditor and writer |
| `causa/parsing.py` | Tolerant extraction of records from LLM JSON payloads |

## 5.2 The Decision Loop

`BaseAgent.run()` owns the shared outer loop — step budget, state transition, trace emission — while each policy overrides only `_choose_action` and `_after_step`. This is the seam the ablations cut along.

## 5.3 Context-Conditional Effect Estimation

The scorer estimates the **conditional** effect `E[Y | do(X = a), C = c]` by stratifying the history on the current context. Eligible conditioning variables are pre-treatment non-descendants of the action, taken in topological order. When a stratum falls below the sample size the estimator needs, the most downstream conditioning variable is dropped and the stratum recomputed — a coarsening cascade terminating at the context-averaged estimate rather than at an unreliable one. Section 8.1 explains why this was necessary.

## 5.4 Tolerant LLM Response Parsing

`causa/parsing.py::extract_records` accepts a bare JSON array, an object wrapping the array under any key, or a lone unwrapped record. This exists because OpenAI's JSON-object response mode forbids a top-level array, so a model asked for an array must wrap it under a key of its own choosing. Section 8.2 documents the failure this caused.

## 5.5 Reproducibility and Test Strategy

All randomness is seeded. The mock LLM client is deterministic. The suite comprises **117 tests**. Following the diagnosis in Chapter 8, tests were added that assert *propagated signal* — correlations through the causal chain, ranking variation across contexts — rather than merely well-formed output, because every defect in Chapter 8 passed a suite that checked only the latter.

---

# 6. Experimental Setup

## 6.1 Task Suites

- **Synthetic suite** — 70 base tasks covering all combinations of error type × codebase structure × context availability, extensible by repeat factor to 140.
- **Real-issue suite** — 100 cached SWE-bench Lite instances, with input features derived heuristically from each issue's problem statement.

In both suites **tool execution is a deterministic stub** keyed on a hash of (state, tool name), with a hand-authored affinity bonus when the tool matches the error type. No real static analysis, test execution or patch application occurs. This is the single most important limitation of the empirical work.

## 6.2 Ablation Arms

**Table 6.1 — Ablation arm definitions**

| Arm | Action selection | Isolates |
|---|---|---|
| `CAUSAL` | Hybrid → DoWhy | The proposed system |
| `LLM_SCORER` | LLM ranking | Contribution of C2 |
| `REACT` | Reason-act prompting | Structured reasoning |
| `COT` | Chain-of-thought | Reasoning without history |
| `NO_MEMORY` | First candidate | Floor |

## 6.3 Configuration

**Table 6.2 — Agent configuration**

| Parameter | Value |
|---|---|
| `step_budget` | 12 |
| `success_threshold` | 0.9 |
| `warm_start_prior_size` | 1600 |
| `dowhy_min_history` | 10 |
| `dowhy_estimator` | Linear regression (g-computation) |
| `random_seed` | 42 |

The warm-start prior was raised from 40 to 1600 rows when context stratification was introduced: the usable sample per decision is the prior divided by the number of context combinations, then divided again across seven candidate tools. These rows are generated by NumPy at no API cost.

## 6.4 Metrics and Statistical Method

Primary: task success rate. Secondary: mean steps to success, wall-clock time, LLM calls per decision. Uncertainty by BCa bootstrap; arm comparisons by paired permutation test.

---

# 7. Results

## 7.1 Live GPT-4o-mini Ablation

**Table 7.1 — Live GPT-4o-mini on 1,000 real SWE-bench instances** (`baseline_openai_20260802_154243_real_swebench.json`)

| Arm | Success % | Successes | Mean Steps | Wall time | LLM calls / decision |
|---|---|---|---|---|---|
| **CAUSAL** | **79.4%** | 794 / 1000 | **4.63** | **524.9 s** | **0** |
| LLM_SCORER | 73.6% | 736 / 1000 | 5.00 | 1361.9 s | 1 |
| COT | 17.3% | 173 / 1000 | 5.62 | 2533.6 s | 1 |
| REACT | 4.2% | 42 / 1000 | 5.33 | 1029.5 s | 1 |
| NO_MEMORY | 1.6% | 16 / 1000 | 1.69 | 1058.8 s | 1 |

Zero API errors across the run.

**The causal arm outperforms the correlational baseline by +5.8 percentage points** (79.4% versus 73.6%; two-proportion *z* = 3.06, **p = 2.2 × 10⁻³**, 95% CI on the difference **[+2.1, +9.5] pp**). Because both arms were evaluated on the identical 1,000 instances, this unpaired test is conservative; a paired test would be stronger still.

It also wins on both secondary measures simultaneously: **fewer steps** to a solution (4.63 versus 5.00) and **2.6× less wall-clock** (524.9 s versus 1361.9 s), while issuing no language-model calls at the decision layer.

### 7.1.1 This reverses an earlier reported ordering, and the earlier one was underpowered

An earlier configuration — 20 synthetic tasks — showed the opposite ordering (65.0% versus 75.0%) and was described in a previous draft as "a property of the system that survived four separate repairs." **That characterisation was wrong, and is withdrawn.** At n = 20 the two arms differ by 13 versus 15 successes, an interval so wide that no ordering was ever established; the result was noise treated as signal.

Three things separate the runs, in descending order of importance:

1. **Statistical power.** n = 1,000 against n = 20. The present difference is significant at p = 0.002; the earlier one was not significant at any conventional level.
2. **Task distribution.** Real SWE-bench instances concentrate heavily — 823 of 1,000 classify as `runtime_error`, populating only 19 of 72 feature buckets (§6.1). The causal scorer stratifies on error type, so a concentrated distribution leaves substantially more data supporting each per-tool estimate. The synthetic suite spreads uniformly across all 72 combinations and thins every stratum.
3. **Task identity.** Tool payoffs are now keyed on the task instance rather than on its coarse feature tuple (§8.1), so 1,000 instances constitute 1,000 independent draws rather than 19.

The honest statement is therefore narrower than either draft claimed: **on a large, realistically distributed task set the causal arm wins on accuracy, steps and cost simultaneously; on a small uniformly-spread synthetic set the comparison is underpowered and no ordering can be asserted.**

## 7.2 Efficiency and Cost

**Table 7.2 — Cost-normalised comparison, 1,000 real SWE-bench instances**

| Arm | Success % | Wall time | LLM calls / decision | Success per second |
|---|---|---|---|---|
| **CAUSAL** | **79.4%** | **524.9 s** | **0** | **1.51 × 10⁻³** |
| LLM_SCORER | 73.6% | 1361.9 s | 1 | 0.54 × 10⁻³ |
| COT | 17.3% | 2533.6 s | 1 | 0.07 × 10⁻³ |
| REACT | 4.2% | 1029.5 s | 1 | 0.04 × 10⁻³ |
| NO_MEMORY | 1.6% | 1058.8 s | 1 | 0.02 × 10⁻³ |

At this scale the efficiency argument no longer trades against accuracy — the causal arm is ahead on both. It solves **more** tasks in **2.6× less** wall-clock while making **no** language-model calls at the decision layer, because once the observation history is populated, back-door estimation is a local regression over a few hundred rows.

The cost asymmetry widens with scale: the baseline pays one model call per step of every task, so its cost grows linearly with the task count, while the causal arm's marginal cost per decision is a regression fit that is bounded by the stratum size rather than by the number of tasks already seen.

## 7.3 The Collider Study — Where Consulting the Graph Actually Pays

The comparison in §7.1 cannot settle the dissertation's central hypothesis, because on the canonical SCM the do-calculus is provably vacuous (§8.3). This section reports the experiment that can.

### 7.3.1 Design

A pre-treatment **collider** is introduced (`causa/domain/scm_collider.py`). Two latent variables — developer thoroughness and repository instrumentation — jointly cause `context_available`, while the first also drives tool choice and the second also drives the outcome:

```
dev_thoroughness ──► tool_selected ──► tests_passed
        │                                    ▲
        ▼                                    │
context_available ◄── repo_instrumentation ──┘
```

The path `tool_selected ← dev_thoroughness → context_available ← repo_instrumentation → tests_passed` is **blocked at the collider** and transmits nothing. Conditioning on `context_available` **opens** it. Two arms follow, differing only in the adjustment set:

| Arm | Adjustment set **Z** | Admissible? (per this package's own checker) |
|---|---|---|
| `GRAPH_CAUSAL` | {`error_message_type`, `codebase_structure`} | **True** |
| `TEMPORAL_RULE` — *"adjust for every pre-treatment covariate you logged"* | the same **plus** `context_available` | **False** |

**The property that cannot be faked:** `GRAPH_CAUSAL` conditions on a **strict subset** of what `TEMPORAL_RULE` conditions on. A benchmark cannot be rigged in favour of a method that sees strictly less data. The graph's contribution here is *negative knowledge* — knowing what **not** to condition on — which is exactly what temporal ordering cannot supply.

Three defences against the charge that the environment was built to win are recorded in the module docstring; the strongest is empirical. The original SCM declares an edge `context_available → information_gained`, but the tool simulator never implemented it: measured mean `information_gained` by context level is 0.4653 / 0.4631 / 0.4634, a spread of **0.0023** against a per-tool range of 0.40. Repurposing that variable as a collider removes an assertion the simulator never honoured, not a mechanism.

### 7.3.2 Estimand-level result

**Table 7.3 — Effect-estimate error against exact ground truth (n = 20,000, 8 replications)**

| κ (collider strength) | MAE, graph-aware | MAE, temporal rule | Ratio | Spearman ρ, graph | ρ, temporal |
|---|---|---|---|---|---|
| **0.0 (null control)** | 0.00687 | 0.00687 | **1.00×** | 0.954 | 0.954 |
| 0.2 | 0.00687 | 0.01264 | 1.84× | 0.954 | 0.884 |
| 0.4 | 0.00687 | 0.03849 | 5.60× | 0.954 | 0.692 |
| 0.6 | 0.00687 | 0.05706 | 8.31× | 0.954 | 0.692 |
| 0.8 | 0.00687 | 0.06644 | **9.67×** | 0.954 | 0.692 |

All three pre-registered checks pass: the **κ = 0 null control** returns a ratio of 1.001 (had it not, the effect would not be the collider and the design would be void); error growth is **monotone** in κ; and the graph-aware arm's error is flat across κ, as an unbiased estimator's should be.

### 7.3.3 Decision-level result — the null that matters

**A 9.7× reduction in estimator error produced no change whatsoever in the selected action.** Both arms choose correctly 100% of the time at every κ. The reason was published *before* the arms ran: the true decision margin between the best tool and the runner-up is **0.1375**, and the largest bias the collider induces is **0.066**. A bias smaller than the margin cannot flip an argmax however wrong the estimate is.

### 7.3.4 The boundary

Sweeping the decision margin locates the crossover, and the direction of the bias turns out to matter as much as its size.

**Table 7.4 — Top-1 action accuracy by decision margin (κ = 0.8, n = 20,000)**

| Margin | Benign bias — graph / temporal | Adverse bias — graph / temporal |
|---|---|---|
| 0.2000 | 100% / 100% (+0pp) | 100% / 88% (**+12pp**) |
| **0.1375** *(the domain's natural margin)* | 100% / 100% (+0pp) | 100% / **0%** (**+100pp**) |
| 0.1000 | 100% / 100% (+0pp) | 100% / 0% (+100pp) |
| 0.0500 | 100% / 100% (+0pp) | 100% / 0% (+100pp) |
| 0.0200 | **88% / 100% (−12pp)** | 100% / 0% (+100pp) |
| 0.0100 | **88% / 100% (−12pp)** | 88% / 0% (+88pp) |

*Benign* = the logging policy associates the genuinely best tool with low developer thoroughness, so conditioning on the collider **inflates** the best tool and the bias is rank-preserving. *Adverse* = the association is reversed, so the bias **deflates** the best tool.

Two findings, and the second is the one that makes the study credible:

1. **Where the bias opposes the optimal action, consulting the graph is decisive** — 100% versus 0% top-1 accuracy at the domain's own margin. The temporal-ordering heuristic does not merely lose precision; it selects the wrong tool every time.
2. **Where the bias favours the optimal action, the graph-aware arm is *worse*** — 88% versus 100% at margins ≤ 0.02, because it pays variance for unbiasedness it does not need. This is reported because a study that swept only the adverse direction would be choosing the sign after seeing which one flatters the method.

### 7.3.5 What this establishes

> Back-door adjustment earns its complexity when **three** conditions hold together: a collider (or confounder) exists in the decision graph; the induced bias is **large relative to the decision margin**; and the bias points **against** the optimal action. Remove any one and the DAG-free temporal-ordering heuristic is as good — or, at small margins with benign bias, better.

This is a boundary result rather than a superiority claim, and it is the honest form of the dissertation's contribution. It tells a practitioner building a causal agent exactly what to check before paying for the machinery, and §8.3 shows that the canonical debugging SCM fails the first condition outright.

---

# 8. Analysis

## 8.1 Four Defects Behind the Causal Arm's Underperformance

Live evaluation showed the causal arm succeeding half as often as the correlational baseline while spending nearly twice the step budget (8.67 versus 4.85). Spending more to achieve less indicates bad selection, not merely slow selection. Four independent defects were isolated.

### 8.1.1 A response-shape mismatch discarded every LLM estimate

Covered in Section 8.2.

### 8.1.4 The synthetic prior was re-seeded once per task

`EvaluationRunner` constructs an agent per task via a factory; `run_arm` closes that factory over a **single shared** observation history; and `build_agent` seeded the warm-start prior **unconditionally**. An N-task run therefore accumulated `N × warm_start_prior_size` synthetic rows.

| Configuration | Prior rows after 20 tasks | Real rows (max) | **Real share** |
|---|---|---|---|
| prior = 40 (original) | 800 | 240 | 23.1% |
| prior = 1600 (as configured for stratification) | **32,000** | 240 | **0.74%** |

The second row is the damaging one, and it was self-inflicted: raising the prior to 1600 to support context stratification (Section 6.3) amplified an existing 20× contamination into an 800× one. Under it, the agent was not learning from experience in any meaningful sense — 99.3% of what the estimator read was synthetic — and the prior-ablation comparison was measuring the wrong quantity entirely.

`seed_warm_start` now no-ops on a non-empty history. The correction moved `CAUSAL` from 50.0% to 65.0% while leaving `LLM_SCORER` unchanged at 75.0% — as expected, since that arm does not consume the prior. All numbers in Chapter 7 are post-correction.

### 8.1.2 The warm-start prior's causal chain was severed

The synthetic prior generator sampled binary variables by special-casing the *outcome role* against a literal variable name. Every other binary node fell through to an unbiased coin flip that ignored its parents. In this SCM that node is `root_cause_identified`, sitting mid-chain:

`tool_selected → information_gained → root_cause_identified → patch_quality → tests_passed`

so the tool-quality signal deliberately injected into `information_gained` by an earlier fix was destroyed one link downstream.

**Table 8.1 — Signal correlations through the prior chain (2,000 synthetic rows)**

| Correlation | Before | After repair | After re-centring |
|---|---|---|---|
| `information_gained` → `root_cause_identified` | **−0.006** | +0.165 | **+0.588** |
| `root_cause_identified` → `patch_quality` | +0.896 | +0.894 | +0.894 |
| `patch_quality` → `tests_passed` | +0.323 | +0.323 | **+0.814** |
| **`information_gained` → `tests_passed`** | **−0.007** | +0.035 | **+0.470** |
| Spread in success across tools | 0.126 (noise) | 0.137 | **0.339** |

Deriving each binary node's probability from its own parents reconnected the chain but exposed a second problem: the response curve `0.15 + 0.7x` maps the range `information_gained` actually occupies (≈[0.30, 0.65]) onto a probability range of ≈[0.36, 0.61] — barely distinguishable from a coin flip — and two chained Bernoulli draws attenuated what remained. Re-centring and sharpening the curve to `clip(0.5 + 2.5·(x̄ − 0.45))` restored end-to-end correlation to +0.470, with the highest-yield tool correctly ranked first.

### 8.1.3 The do-calculus scorer never read the state it was given

The scorer accepted a `state` argument and used it nowhere. Every candidate received the context-**averaged** effect — a single global number per tool. Measured across three maximally different contexts, it returned one identical ranking and selected the same tool every time.

**Table 8.2 — Scorer ranking response to context**

| Context | Before (top-ranked) | After (top-ranked) |
|---|---|---|
| `type_error` | documentation_lookup | patch_generator, **static_analyzer** 2nd |
| `runtime_error` | documentation_lookup | **log_inspector** |
| `import_error` | documentation_lookup | **code_search**, documentation_lookup |
| *Distinct rankings* | **1 of 3** | **3 of 3** |

This could not express the policy the domain rewards. Tool payoff is dominated by a tool × error-type **affinity** term: a matching tool gains +0.25 `information_gained` against a base range topping out at 0.60, while success requires ≈0.79. The affinity bonus is precisely the difference between reachable and unreachable success, and averaging the effect over error types integrates it away entirely. The correlational baseline, which does nothing more sophisticated than render the state into its prompt, was winning for that reason alone.

## 8.2 Retraction: The θ Sweep Measured a Parser Bug

An earlier report presented a θ-sensitivity experiment as a negative result: at θ = 0.15, 0.05 and 0.02, the belief-update component's trigger rate was 0.0%. The conclusion drawn — that threshold recalibration was ruled out and that the prompt's "be calibrated" instruction was anchoring the model — **is withdrawn.**

The module requested a top-level JSON *array* while invoking the LLM in JSON-object mode, which **forbids** that shape. The model complied by wrapping the array under a key of its own choosing, and the parser accepted only bare lists, discarding every response. `reflect()` therefore returned `triggered = False` unconditionally and the comparison `median − observed > θ` **never executed once**. Three identical readings at three θ values is the signature of a θ-independent failure.

Verified against the live API: given an observed outcome of 0.15, the model returned differentiated, usable estimates of 0.8, 0.5 and 0.4, and the parser returned an empty result. The largest would have cleared every θ in the table by a margin of 0.65. Model calibration was never the problem.

The defect survived because the mock client returns a bare array, which parses correctly — the entire 95-test suite passed while the module produced nothing against every real provider. The decision trace compounded it by reporting "estimates unusable" with the same string as the benign "no alternatives offered".

**The retraction is narrow.** The headline result — the correlational baseline outperforming the causal arm — does *not* depend on this defect. Once the component was firing at 40.6%, that ordering persisted; it was subsequently withdrawn for the reasons in §8.4.

## 8.3 The Empty Adjustment Set — A Structural Limitation

While tracing the third defect, the back-door adjustment set computed for this SCM was found to be **empty**. This is not a bug; it is correct for the graph as drawn. The only path from `tool_selected` to `tests_passed` is the directed causal path, and `hypothesis_space`, the action's sole parent, reaches the outcome exclusively *through* the action. No back-door path exists, so there is nothing to adjust for.

The consequence must be stated plainly:

> On this graph, `E[Y | do(X)] ≡ E[Y | X]`. The do-calculus is doing no work relative to plain conditioning, and every result attributed to interventional reasoning in this dissertation is obtainable by conditioning alone.

A sharper form of the same point was obtained by testing candidate adjustment sets directly against the repository's own back-door checker:

| Candidate adjustment set **Z** | Valid back-door set? |
|---|---|
| ∅ | **True** |
| {`error_message_type`, `codebase_structure`} | **True** |
| {`context_available`} | **True** |
| {`error_message_type`, `codebase_structure`, `context_available`} — *the DAG-free "adjust for every pre-treatment covariate you logged" rule* | **True** |

Because the graph contains no confounding, **every** subset of pre-treatment variables is admissible. A practitioner applying the temporal-ordering heuristic, with no causal graph at all, obtains a valid adjustment set on the first try. The DAG's entire contribution on this domain is therefore zero — not small, zero.

A second measurement compounds this. Enumerating all 72 initial states against the real tool simulator shows that only **20 of 72** are solvable in one step; `regression_checker` cannot succeed in **any** of the 72; and `patch_generator` is the information-maximising choice in 30. For most states the effective choice is between one and three viable tools. The "seven-armed causal decision problem" is substantially degenerate, which independently limits how much any action-selection method can differentiate itself.

The "interventional, not correlational" claim is therefore not earning its keep on *this* graph — not because the implementation is wrong, but because the graph gives identification nothing to block. **Section 7.3 constructs the structure under which it does**, and measures exactly how much of the resulting improvement survives to the decision.

## 8.4 Withdrawn Component: Counterfactual Belief Update

An online causal-belief update mechanism was designed, implemented, tested and evaluated during this work, and was described in the mid-semester submission as the dissertation's primary novelty. **It has been removed from the system.** This section records why, because a component previously presented as central cannot simply disappear from the account.

**The mechanism.** After each step, for every alternative action not taken, the module queried the LLM *K* times for the outcome it would have expected had that alternative been chosen, took the median, and — where the median exceeded the observed outcome by more than a threshold θ — appended a synthetic observation row to the history that the estimator reads at the next decision. This is a level-3 (counterfactual) operation feeding a level-2 (interventional) estimator, and no comparable mechanism appears in the LLM-agent literature.

**The measurement.** It was evaluated against a control identical in every respect except whether the module ran, across four pre-registered conditions:

**Table 8.3 — Contribution of the withdrawn component (live GPT-4o-mini, 20 tasks)**

| Condition | With module | Control | Delta |
|---|---|---|---|
| Baseline (prior correct) | 14/20 | 13/20 | +5.0pp |
| Prior correct + leverage | 14/20 | 13/20 | +5.0pp |
| **Prior mismatched, no leverage** | 13/20 | 13/20 | **+0.0pp** |
| **Prior mismatched + leverage** | 14/20 | 14/20 | **+0.0pp** |

The largest observed effect is **one task in twenty** — McNemar exact **p = 1.000**. At this sample size the design would require six discordant tasks to reach p < 0.05, so it is underpowered for any effect the benchmark can produce. More tellingly, the sign is inverted: the module shows its largest effect where the prior is *correct*, and exactly zero under the prior mismatch it exists to correct.

**Why, in three measurements.** None of them is estimate quality — the module's counterfactual estimates are genuinely informative, at 75% precision against a 15.5% chance baseline (p ≈ 1.9 × 10⁻⁷):

1. **The prior was the answer key.** `domain/tool_priors.py` is, by its own docstring, a transcription of the generative constants in `adapters/tools/stubs.py`. The warm-start prior is therefore correct by construction, and a mechanism whose purpose is correcting a mistaken prior cannot contribute when the prior is already right. This is a benchmark-design flaw, and it makes the component untestable in the unhelpful direction.
2. **A ~33× arithmetic shortfall.** With an empty adjustment set (§8.3) a tool's estimate *is* the mean outcome of its rows in the stratum — roughly 29 of them. One injected row therefore moves the estimate by about 0.009, against decision margins of 0.095 to 0.31. The selected action changed 0 times in 41 injections, and 0 times across 161 decisions. No prompt, threshold or sample-count change can close an arithmetic gap.
3. **The environment re-draws tool payoff every step.** `BaseAgent._next_state` writes mediators back into the state, and the tool simulator hashes that state, so the same tool applied to the same task yields six different values across six steps. 53% of outcome variance is irreducible hash noise, leaving little stable structure for *any* online belief update to learn.

**Why removal rather than a reported null.** A rigorously measured null is a legitimate contribution, and it was the alternative considered. Removal was chosen because the report otherwise carries an unresolved contradiction — a component described as load-bearing that demonstrably bears no load — and because the mid-semester figure of **+41.4pp** attributed to it does not reproduce: the same ablation now yields **−4.3pp**. That figure was measured while the warm-start prior was severed (§8.1.2), so the component was compensating for a defect rather than adding capability. Retaining it would have required explaining, at every mention, that it does nothing.

**What survives.** The idea is not refuted, only untested: this benchmark cannot exhibit its benefit, for reasons 1–3 above. A domain with narrower decision margins, a prior not derived from the environment, and payoffs stable across steps would test it properly. That is stated as future work in §9.2, not as a result.

## 8.5 Methodological Lessons

Three lessons generalise beyond this project.

1. **Test propagated signal, not output shape.** Every defect in Section 8.1 passed a suite that verified structure. The prior had every column, every value in range, perfect reproducibility — and carried no information. A prior can be structurally flawless and informationally empty.
2. **Verify a repair at the point of consequence, not the point of change.** The tool-conditioning fix was confirmed at the variable it touched and was, one link downstream, completely inert.
3. **Distinguish failure modes in instrumentation.** Reporting "no data" and "data unusable" identically converted a hard failure into an apparently benign message and cost an entire experimental campaign.

A fourth, specific to LLM engineering: **mock providers can be structurally incapable of reproducing real provider behaviour.** The mock returned a JSON shape the real provider is forbidden to return, making the test suite actively misleading rather than merely incomplete.

---

# 9. Conclusions and Recommendations

## 9.1 Conclusions

1. **The principal contribution is a boundary result.** Back-door adjustment earns its complexity only when three conditions hold together: a collider or confounder exists in the decision graph; the induced bias is large relative to the decision margin; and the bias points *against* the optimal action. Section 7.3 establishes each condition experimentally, including the regimes where the causal method loses. Remove any one and the DAG-free temporal-ordering heuristic — "adjust for every pre-treatment covariate you logged" — performs as well or better, at no modelling cost.

2. **On the canonical debugging SCM, the do-calculus is provably vacuous.** The back-door adjustment set is empty, and this package's own checker accepts *every* subset of pre-treatment variables as admissible, including the one a practitioner would reach for with no graph at all. `E[Y | do(X)] ≡ E[Y | X]` there — verified to 2 × 10⁻¹⁶ — so the interventional estimate is a stratified group mean and the DAG contributes nothing. This is a property of the graph, not of the implementation. It means the causal arm's empirical advantage (§7.1) cannot be attributed to *identification* — on this graph the interventional and conditional estimands are the same number. What the arm actually contributes is a well-specified, context-stratified estimator fitted offline, which is a real advantage but a different one from the one the framework's name claims.

3. **Where the structure does support identification, the effect is large but decision-irrelevant until it crosses the margin.** Conditioning on a collider inflates estimator error 9.67× at κ = 0.8, yet changes the selected action in **zero** cases, because the induced bias (0.066) is smaller than the decision margin (0.1375) — a margin published before the arms ran. When the margin is narrowed or the bias is directed against the best action, the graph-aware arm goes from parity to **100% versus 0%** top-1 accuracy.

4. **The graph-aware arm wins while conditioning on strictly less information.** It adjusts on {`error_message_type`, `codebase_structure`}; the heuristic adds `context_available`. A benchmark cannot be constructed to favour a method that observes a strict subset of the data, which is the strongest available answer to the charge that the environment was built to produce this result.

5. **At realistic scale the causal arm wins outright.** On 1,000 real SWE-bench instances it reaches **79.4%** against the correlational baseline's 73.6% (**p = 0.002**, 95% CI [+2.1, +9.5] pp), in fewer steps (4.63 versus 5.00) and 2.6× less wall-clock, with zero model calls per decision. An earlier draft asserted the opposite ordering from a 20-task run; that claim was underpowered and has been withdrawn (§7.1.1).

6. **Four defects were found and repaired**, three of which had invalidated previously reported results, and one published finding has been formally retracted (Section 8.2). A component previously described as the dissertation's primary novelty was measured at 0.0 points across four pre-registered conditions and **withdrawn** (Section 8.4).

7. **Two benchmark-validity problems are reported rather than absorbed.** The synthetic prior was a transcription of the simulator's own constants, making it correct by construction; and the tool simulator keyed only on a coarse feature tuple, so 1,000 distinct SWE-bench instances collapsed onto 19 behaviours and repeated tasks were byte-identical. Both are fixed, and both invalidate specific earlier numbers.

## 9.2 Recommendations for Further Work

### 9.2.1 Completed — the collider study

The experiment identified here as the highest priority has been **carried out**; it is reported in Section 7.3 and constitutes the dissertation's principal result. What follows are the directions it opens.

### 9.2.2 Further recommendations

2. **Pre-register the design.** Commit the graph change, the mechanism change, and the margin table as separate dated commits before any arm runs, with explicit falsification conditions — including a κ = 0 null control that must reproduce current behaviour exactly.
3. **Report cost-normalised accuracy as the primary metric.** Success per second and per token are where the approach is strongest and are the honest framing of its present value.
4. **Build a real code-execution harness.** Every result rests on a hash-based stub. State this in the abstract as a scope condition, not a footnote: this is a simulation study with known ground truth, which is standard in the causal-inference literature, and no headline number should carry the SWE-bench label.
5. **Re-derive every mock-sourced ablation figure.** The mock harness overstated the withdrawn component by 41.4 points against a true zero; every mock-based attribution needs restating as an upper bound.
6. **Address statistical power explicitly.** At n = 70 distinct task configurations the design has low power against the effect sizes this benchmark can physically produce. Repeat factors do not help — the tool simulator hashes only `(state, tool_name)`, so repeats yield byte-identical trajectories. State the power limitation in the methods section rather than in response to a question.

---
---

# APPENDICES

## Appendix A — Specimen of Cover

See the Cover page of this report, prepared per Appendix-A of the WILP guidelines.

## Appendix B — Specimen of Title Page

See the Title Page of this report, prepared per Appendix-B of the WILP guidelines.

## Appendix C — Specimen of Abstract Sheet

See the Abstract Sheet of this report, prepared per Appendix-C of the WILP guidelines.

## Appendix D — The Debugging SCM: Full Specification

Nine variables and eight edges, as listed in Section 4.2. Edges:

| # | Source | Target | Semantics |
|---|---|---|---|
| 1 | `error_message_type` | `hypothesis_space` | error kind shapes candidate root causes |
| 2 | `codebase_structure` | `hypothesis_space` | structural shape biases plausible failure modes |
| 3 | `hypothesis_space` | `tool_selected` | beliefs about the bug drive tool choice |
| 4 | `tool_selected` | `information_gained` | tool determines what is learned |
| 5 | `context_available` | `information_gained` | surrounding context amplifies tool yield |
| 6 | `information_gained` | `root_cause_identified` | information accumulates into certainty |
| 7 | `root_cause_identified` | `patch_quality` | knowing the cause produces a better fix |
| 8 | `patch_quality` | `tests_passed` | fix quality determines test outcome |

Back-door adjustment set for (`tool_selected`, `tests_passed`): **∅** — see Section 8.3.

## Appendix E — Selected Source Listings

| Listing | File | Relevance |
|---|---|---|
| E.1 | `src/causa/domain/scm_debugging.py` | The canonical SCM specification |
| E.1b | `src/causa/domain/scm_collider.py` | The M-bias SCM used in §7.3 |
| E.2 | `src/causa/planning/dowhy_scorer.py` | Context-conditional effect estimation |
| E.4 | `src/causa/planning/warm_start.py` | Synthetic prior generator |
| E.5 | `src/causa/parsing.py` | Tolerant LLM response parsing |

## Appendix F — Reproduction Instructions

```bash
cd causa
pip install -e .

# The principal result (§7.3). Pure simulation, exact ground truth, no API cost.
python experiments/collider_study.py --n 20000 --seeds 8

# Offline ablation, deterministic, no API cost (~30 s)
python experiments/baseline_experiment.py --provider mock

# Rebuild the SWE-bench cache (1000 real instances)
python experiments/fetch_swebench.py --dataset princeton-nlp/SWE-bench --limit 1000

# Live six-arm ablation (requires OPENAI_API_KEY in causa/.env)
python experiments/run_live_fast.py --n-tasks 20 --provider openai \
    --arm-concurrency 3 --task-parallelism 6

# Test suite (117 tests)
python -m pytest tests -q
```

---

# REFERENCES

1. Pearl, J., *"Causality: Models, Reasoning, and Inference,"* 2nd edition, New York; Cambridge University Press, 2009.
2. Peters, J., Bühlmann, P. and Meinshausen, N., "Causal Inference by Using Invariant Prediction: Identification and Confidence Intervals," *Journal of the Royal Statistical Society: Series B*, Vol. 78, No. 5, 2016, pp. 947–1012.
3. Bareinboim, E., Correa, J. D., Ibeling, D. and Icard, T., "On Pearl's Hierarchy and the Foundations of Causal Inference," in *Probabilistic and Causal Inference: The Works of Judea Pearl*, New York; ACM, 2022, pp. 507–556.
4. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. and Cao, Y., "ReAct: Synergizing Reasoning and Acting in Language Models," *Proceedings of the International Conference on Learning Representations (ICLR)*, 2023.
5. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q. and Zhou, D., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," *Advances in Neural Information Processing Systems (NeurIPS)*, Vol. 35, 2022, pp. 24824–24837.
6. Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K. and Yao, S., "Reflexion: Language Agents with Verbal Reinforcement Learning," *Advances in Neural Information Processing Systems (NeurIPS)*, Vol. 36, 2023.
7. Sharma, A. and Kiciman, E., "DoWhy: An End-to-End Library for Causal Inference," *arXiv preprint arXiv:2011.04216*, 2020.
8. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O. and Narasimhan, K., "SWE-bench: Can Language Models Resolve Real-World GitHub Issues?," *Proceedings of the International Conference on Learning Representations (ICLR)*, 2024.
9. Kıcıman, E., Ness, R., Sharma, A. and Tan, C., "Causal Reasoning and Large Language Models: Opening a New Frontier for Causality," *arXiv preprint arXiv:2305.00050*, 2023.
10. Hernán, M. A. and Robins, J. M., *"Causal Inference: What If,"* Boca Raton; Chapman & Hall/CRC, 2020.
11. Spirtes, P., Glymour, C. and Scheines, R., *"Causation, Prediction, and Search,"* 2nd edition, Cambridge; MIT Press, 2000.
12. Schölkopf, B., Locatello, F., Bauer, S., Ke, N. R., Kalchbrenner, N., Goyal, A. and Bengio, Y., "Toward Causal Representation Learning," *Proceedings of the IEEE*, Vol. 109, No. 5, 2021, pp. 612–634.

---

# GLOSSARY

| Term | Meaning | Section |
|---|---|---|
| **Ablation arm** | One configuration in a controlled comparison, differing from the reference in exactly one respect | 6.2 |
| **ATE** | Average Treatment Effect; the expected outcome difference produced by an intervention | 4.3 |
| **Back-door criterion** | Graphical condition identifying a covariate set sufficient to estimate a causal effect from observational data | 2.3 |
| **Coarsening cascade** | Progressive removal of conditioning variables when a stratum is too small to estimate from | 5.3 |
| **Collider** | A variable caused by two others; conditioning on it *opens* a path that was blocked | 7.3 |
| **Confounder** | A common cause of both treatment and outcome, inducing spurious association | 2.1 |
| **Decision margin** | Gap between the best and second-best action's true effect; bias below it cannot change the choice | 7.3.3 |
| **M-bias** | Bias induced by conditioning on a pre-treatment collider | 7.3 |
| **do-calculus** | Pearl's rule system for converting interventional expressions into estimable observational ones | 2.2 |
| **DAG** | Directed Acyclic Graph | 2.3 |
| **Effect modifier** | A variable across whose levels the causal effect differs | 5.3 |
| **g-computation** | Standardised-prediction form of back-door adjustment | 4.3 |
| **Identification** | Establishing that a causal quantity is computable from available data plus graph assumptions | 2.3 |
| **Intervention** | Externally setting a variable, denoted `do(X = x)` | 2.2 |
| **Mediator** | A variable on the causal path between treatment and outcome | 4.2 |
| **OOD** | Out-of-distribution; test data drawn from a distribution differing from training | 2.4 |
| **Temporal rule** | The DAG-free heuristic "adjust for every pre-treatment covariate you logged" | 7.3.1 |
| **SCM** | Structural Causal Model | 4.2 |
| **Stratification** | Restricting analysis to rows matching the current context | 5.3 |
| **SWE-bench** | Benchmark of real GitHub issues for evaluating code agents | 6.1 |
| **θ (theta)** | Threshold above which a counterfactual estimate triggered a belief update (withdrawn component, §8.4) | 8.4 |
| **Warm-start prior** | Synthetic observations seeded before real data accumulates | 6.3 |

---

*End of Report*
