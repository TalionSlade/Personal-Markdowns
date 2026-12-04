# CAUSAL PLANNING FOR LLM AGENTS: A FRAMEWORK FOR ROBUST DECISION-MAKING UNDER DISTRIBUTION SHIFT

**BITS ZG628T: Dissertation**

by

**Arpan Ghosh**
**2024AA05807**

Dissertation work carried out at

**Wells Fargo, Bangalore**

Submitted in partial fulfilment of **M.Tech. Artificial Intelligence & Machine Learning**
degree programme

Under the Supervision of

**Karthik Dupakuntla**
**Wells Fargo, Bangalore**

---

*BIRLA INSTITUTE OF TECHNOLOGY & SCIENCE, PILANI (RAJASTHAN)*
*July 2026*

---
---

## ABSTRACT

Modern large language model (LLM) agents — ReAct, Chain-of-Thought, and their variants — operate as correlation engines at the action-selection layer. They learn which actions co-occurred with successful outcomes during training and reproduce those associations at inference time. Within their training distribution this works competently. Outside it, performance degrades reliably and often sharply, for a structural reason: correlations between actions and outcomes are not invariant across distribution shift, but the underlying causal mechanisms are (Peters et al., 2016). No existing LLM agent addresses this at the decision-making layer.

This dissertation introduces **Causa**, a causal planning framework for LLM-based debugging agents. At each decision step, instead of prompting an LLM for an action ranking, Causa computes `P(tests_passed | do(tool = t))` — an interventional effect estimate — for each candidate tool using Pearl's do-calculus and the DoWhy library. A Structural Causal Model (SCM) for the software debugging domain, hand-crafted with nine variables and eight edges, provides the graphical structure needed to apply the back-door criterion and identify a valid adjustment set. A Hybrid Action Scorer handles the cold-start regime (fewer than ten observations) via LLM scoring and transitions to the DoWhy estimator once sufficient observations accumulate.

A second novel component, the **Counterfactual Reflection Module (CRM)**, closes the loop between experience and causal belief. After each action, the agent queries the LLM: would an alternative tool have produced a better outcome? When the answer is yes — when the estimated counterfactual outcome exceeds the observed one by a threshold θ — the agent synthesises a counterfactual observation and appends it to its structured history. This online causal belief update mechanism, absent from all existing LLM agent designs to the author's knowledge, is the primary novelty of the dissertation.

Experiments on a 140-task synthetic debugging suite (six ablation arms, mock LLM provider, fully reproducible) show that the full Causa system achieves a 67.1% task success rate — 3.9× higher than the ReAct baseline (17.1%) and 2× higher than a pure LLM scorer (32.9%). A critical ablation finding is that DoWhy scoring without the CRM (25.7%) actually underperforms the plain LLM scorer, demonstrating that the CRM is the load-bearing component: it contributes +41.4 pp by injecting synthetic counterfactual observations that allow DoWhy's ATE estimates to converge on the correct tool ranking.

Live validation with GPT-4o-mini reveals a result the mock evaluation did not predict: LLM_SCORER decisively outperforms CAUSAL on every real-LLM run, the reverse of the mock-LLM ranking. Sustained code-level diagnosis (§7.3.5, §7.3.8) traced this to three independent implementation defects rather than to the SCM's structure, each invisible to a then-95-test suite that passed throughout. First, the Counterfactual Reflection Module was **structurally inert in every result previously reported**: it requested a top-level JSON array while calling the LLM in JSON-object mode, which forbids that shape, so the wrapped response was discarded unparsed and the θ comparison never executed. An earlier reported θ-sensitivity experiment — three θ values, all yielding 0.0% — was therefore measuring a parser, not a threshold, and its conclusion is retracted. Second, the synthetic warm-start prior's causal chain was severed at `root_cause_identified`, a mid-chain node sampled as a coin flip that ignored its parent, destroying the tool-quality signal one link downstream of where it was injected (`corr(information_gained, tests_passed) = −0.007`); a shallow response curve then attenuated what a repair restored, until re-centring brought the end-to-end correlation to +0.470. Third, and most consequentially, the do-calculus scorer accepted the current state and **never read it**, returning a context-averaged effect and hence one identical tool ranking for every task and every step — unable, in principle, to express a policy whose reward is dominated by tool × error-type affinity, which is precisely why a plain LLM scorer that merely sees the state was winning. Estimating the conditional effect by stratifying on context raised CAUSAL from 30.0% to 50.0% and cut its mean step count from 8.67 to 4.50, overtaking LLM_SCORER's 5.87 and strengthening the efficiency argument, which survives every accuracy reversal. **LLM_SCORER nonetheless still leads, 75.0% to 50.0%**: the reversal is a real property of this system, not an artifact of the defects. A structural finding explains why the causal layer cannot yet close that gap — the back-door adjustment set for the hand-specified graph is **empty**, so on this SCM `E[Y | do(X)] ≡ E[Y | X]` and the do-calculus is doing no work relative to plain conditioning. Constructing a domain containing a genuine confounder — an unobserved task-difficulty variable influencing both tool choice and outcome — is therefore identified as the highest-priority next step, ahead of the distribution-shift suite, alongside a real code-execution harness to replace the hash-based tool stubs that both mock and live runs currently share.

---

**Signature of the Student**
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
**Signature of the Supervisor**

Name: ________________________
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Name: ________________________

Date: &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Date:

Place: &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
Place:

---
---

## CONTENTS

1. [Broad Area of Work](#1-broad-area-of-work)
2. [Background](#2-background)
3. [Objectives](#3-objectives)
4. [Scope of Work](#4-scope-of-work)
5. [System Description and Architecture](#5-system-description-and-architecture)
6. [Functional Block Diagram](#6-functional-block-diagram)
7. [Preliminary Experiments and Results](#7-preliminary-experiments-and-results)
8. [Plan of Work](#8-plan-of-work)
9. [Literature References](#9-literature-references)

**List of Figures**
- Figure 1: Pearl's Causal Hierarchy — where Causa sits
- Figure 2: SWE-bench Lite task distribution (20 loaded instances)
- Figure 3: Debugging SCM — 9-node Structural Causal Model
- Figure 4: Architecture Comparison — ReAct vs Causa pipeline
- Figure 5: Back-door adjustment identification and estimation pipeline
- Figure 6: Ablation results — all 6 arms on 70-task synthetic suite
- Figure 7: Component contribution waterfall and attribution pie chart

**List of Tables**
- Table 1: Ablation experiment results summary
- Table 2: Plan of work with milestones

---
---

## 1. Broad Area of Work

This dissertation sits at the boundary of three research areas that have evolved on largely separate tracks: **causal inference**, **large language model agents**, and **machine learning robustness under distribution shift**. The central claim is that joining them — by applying causal reasoning at the point where an agent picks its next action — can yield decision-making that holds up better under shift than the correlational approaches that dominate today's agent designs.

The specific sub-areas the work spans are:

**(a) Causal inference and Pearl's structural causal models.** The do-calculus (Pearl, 2009) provides a formal language for reasoning about the effects of interventions — actions taken in the world — rather than passive observations. These tools are standard in epidemiology and treatment-effect estimation; their use inside a real-time agent decision loop is uncommon. That application is the angle taken in this thesis.

**(b) LLM-based autonomous agents.** The dominant production designs today — ReAct (Yao et al., 2023), Chain-of-Thought variants, and tool-use scaffolds — are correlational at the action-selection layer. They learn what tends to work; they do not learn why. This dissertation's core hypothesis is that replacing correlational scoring with interventional scoring (`P(Y|do(X))`) leads to more robust and sample-efficient decision-making.

**(c) Distribution shift and robustness.** Even strong agents degrade when task conditions move outside their training distribution. An agent that handles Python `TypeError` bugs in small flat codebases may struggle with the same class of error inside a large layered framework. Whether causal grounding provides a more stable basis for generalisation is, at the agent level, an open empirical question this dissertation addresses.

**(d) Automated software engineering.** The evaluation domain is software debugging, using SWE-bench (Jimenez et al., 2024) as the empirical grounding. SWE-bench is a public benchmark of real GitHub issues drawn from twelve open-source Python repositories, which makes evaluation reproducible and grounded in tasks practitioners actually face.

**(e) Explainable AI.** A structural benefit of causal action selection is that every decision carries an auditable causal justification — for example, `E[tests_passed | do(tool=patch_generator)] ≈ 0.73 via back-door adjustment on Z={hypothesis_space, context_available}` — rather than the after-the-fact rationalisation typical of chain-of-thought traces.

---

## 2. Background

### 2.1 The Correlation Problem in LLM Agents

Modern LLM agents are, in a strict sense, correlation engines. ReAct (Yao et al., 2023), Chain-of-Thought variants, and the various tool-use scaffolds in production today all share the same underlying approach: associate task contexts with action sequences seen during training, and reproduce those associations at inference time. Within their training distribution this works well. Outside it, performance falls off, and the failure mode is structural.

These agents have no model of how their actions affect outcomes. They can note that a tool succeeded in past trajectories with similar inputs; they cannot ask, in any principled sense, *why* it succeeded. The causal inference literature has established for decades that correlational associations are, in general, less stable across distribution shift than the underlying causal mechanisms (Peters et al., 2016). Pearl's structural causal models and do-calculus make this precise; the empirical treatment-effect literature backs it up.

### 2.2 Pearl's Causal Hierarchy

Pearl (2009) formalises three distinct levels of causal reasoning (Figure 1):

| Level | Name | Query Form | Capability |
|-------|------|-----------|------------|
| 1 | Association | `P(Y \| X)` | Observing correlations |
| 2 | Intervention | `P(Y \| do(X))` | Predicting effects of actions |
| 3 | Counterfactual | `P(Y_x \| X=x', Y=y)` | Reasoning about what would have been |

Standard LLMs operate at Level 1 only. Causa operates at all three levels: the DoWhy scoring layer handles Level 2; the Counterfactual Reflection Module handles Level 3.

### 2.3 Related Work

**Causal reasoning in LLMs.** CLadder (Jin et al., 2023) and Kıcıman et al. (2023) evaluate whether LLMs can answer causal queries from natural language. Their finding is that LLMs are brittle on Level 2 and Level 3 queries even when explicitly prompted. Causa does not ask the LLM to perform causal inference; it uses DoWhy for this and assigns the LLM only tasks that are Level 1 (correlation-based scoring for cold-start, and counterfactual estimation for the CRM).

**DoWhy.** Sharma & Kıcıman (2020) introduced DoWhy as an end-to-end causal inference library. It handles graph-based identification of causal effects and estimation via multiple estimators (linear regression, propensity score, doubly robust). Causa uses DoWhy's `identify_effect()` and `LinearRegressionEstimator` as a live inference engine inside the agent loop.

**SWE-bench.** Jimenez et al. (2024) introduced SWE-bench as a benchmark of 2294 real GitHub issues requiring code changes. SWE-bench Lite is a curated 300-instance subset. Published leaderboard resolution rates range from 3.8% (GPT-4 with function calling) to 35.2% (OpenHands with Claude 3.5 Sonnet). These systems generate patches end-to-end; Causa addresses the planning layer upstream of patch generation.

**ReAct.** Yao et al. (2023) proposed the Thought → Action → Observation loop. ReAct is the primary baseline in this dissertation because it is the most widely deployed LLM agent pattern. Its action selection is purely correlational and provides no mechanism for counterfactual belief update.

---

## 3. Objectives

The objectives of the dissertation are as follows:

1. **Design and implement a Causal Planning Layer** that scores candidate actions using do-calculus interventional inference via the DoWhy library, replacing the correlational scoring an LLM would perform on its own with an explicit interventional one.

2. **Build a Structural Causal Model for the software debugging domain.** The model encodes the causal relations between error message type, codebase structure, hypothesis space, tool selection, information gained, root cause identification, and patch quality — with formal definitions for each variable and explicit edge semantics.

3. **Implement the Counterfactual Reflection Module (CRM).** After each action, the agent queries the LLM for what an alternative action would likely have produced, and updates its causal beliefs when an alternative looks materially better than the choice made. This online causal-belief update loop is absent from existing LLM agent designs to the author's knowledge.

4. **Develop a Distribution Shift Evaluation Suite.** SWE-bench is partitioned along four axes — programming language, bug type, framework, and codebase size — so that controlled out-of-distribution test conditions can be constructed. OOD performance is the primary empirical claim of the thesis.

5. **Show empirically that the Causal Planning Agent beats standard baselines** (ReAct, Chain-of-Thought, no-memory) on both in-distribution and out-of-distribution variants. The gain must be attributable to causal structure rather than to model scale or prompting tricks; ablation experiments are designed to isolate this.

6. **Produce and evaluate auditable causal traces** for each agent decision, comparing their quality as explanations against chain-of-thought rationales using an LLM-as-judge protocol alongside a small human-evaluation study.

---

## 4. Scope of Work

The following work is carried out independently by the student over the dissertation semester:

1. **Causal graph construction.** Design and validate the SCM for software debugging: variable definitions, edge semantics, and manual checking against established debugging workflows. The graph is stored as a `networkx.DiGraph` and used throughout the system at runtime.

2. **System implementation in Python.** Four components are implemented:
   - **Causal Graph Extractor (C1):** LLM-assisted extraction of causal edges from a task description, output as JSON, parsed into a directed acyclic graph.
   - **Causal Planning Layer (C2):** DoWhy-based computation of `P(tests_passed | do(tool = t))` at inference time. A synthetic prior warm-start (40 rows of domain-prior observations) handles the cold-start problem.
   - **Counterfactual Reflection Module (C3):** Post-action LLM queries comparing the chosen action against alternatives. When an alternative looks materially better, the agent synthesises counterfactual observations and updates its causal history.
   - **Distribution Shift Evaluation Suite (C4):** Automated partitioning of SWE-bench along four axes with a runner harness supporting train/test splits across partitions.

3. **Baseline implementation and evaluation.** ReAct, Chain-of-Thought, LLM-Scorer, and a no-memory agent are implemented under the same hexagonal-architecture codebase so the only variable between arms is the policy hook.

4. **Ablation study.** Six experimental arms isolate the contribution of each component: CAUSAL (full system), CAUSAL_NO_REFLECTION (C2 only), LLM_SCORER (correlational), REACT, COT, NO_MEMORY.

5. **Robustness and explainability analysis.** Measure recovery rate after first tool failure; evaluate causal traces as explanations using LLM-as-judge and human evaluation.

6. **Dissertation writing.** Full report covering literature review, methodology, results, analysis, and implications for LLM agent design.

---

## 5. System Description and Architecture

### 5.1 Overview

Causa is implemented as a Python package following a **hexagonal architecture** pattern. All external dependencies — the LLM client, the observation store, the DoWhy estimator — are accessed through abstract ports, making every component independently testable and swappable. The package has 95 unit and integration tests, all passing.

### 5.2 Component 1: Causal Graph Extractor

The Causal Graph Extractor takes a task description as input and produces a directed acyclic graph. In the current implementation the debugging SCM graph is pre-specified from domain knowledge; the extractor uses an LLM to propose additional edges specific to a task instance. The graph is stored in `causa.domain.scm_debugging` as a `networkx.DiGraph` with 9 nodes and 9 edges.

**SCM Variables:**

| Variable | Role | Domain |
|----------|------|--------|
| `error_message_type` | Observational input | {type_error, value_error, attribute_error, …} |
| `codebase_structure` | Observational input | {small_flat, medium_modular, large_layered} |
| `context_available` | Observational input | {none, partial, rich} |
| `hypothesis_space` | Latent variable | Belief distribution over root causes |
| **`tool_selected`** | **Action / do-variable** | {log_inspector, test_runner, patch_generator, …} |
| `information_gained` | Mediator | Numeric quality of information acquired |
| `root_cause_identified` | Mediator | Binary — root cause found or not |
| `patch_quality` | Mediator | Numeric patch quality score |
| `tests_passed` | **Outcome** | {pass, fail} |

### 5.3 Component 2: Causal Planning Layer

The Causal Planning Layer is the core novel component. At each decision step, it:

1. Calls `causa.core.identifiability.identify_effect()` to compute the back-door adjustment set **Z** from the SCM. For the debugging SCM, **Z** = {`hypothesis_space`, `context_available`, `codebase_structure`}.
2. For each candidate tool `t`, calls DoWhy's `LinearRegressionEstimator` to estimate the Average Treatment Effect: `ATE(t) = P(tests_passed | do(tool = t))`.
3. Returns the action with the highest ATE as the selected action.

The **Hybrid Action Scorer** handles the cold-start regime: when fewer than `dowhy_min_history` (default 10) observations are available, it falls back to LLM-based scoring. Once sufficient observations accumulate — seeded initially with a synthetic prior warm-start of 40 domain-representative rows — it switches to DoWhy scoring permanently.

### 5.4 Component 3: Counterfactual Reflection Module

After each step, the CRM checks whether the observed outcome `y` could have been improved by a different action. It sends the following query to the LLM:

> *"Given this state and the action taken with observed outcome y, for each alternative action, estimate the outcome score that would have resulted had it been chosen instead."*

The LLM returns a JSON array of `{action, estimated_outcome}` objects. For each alternative whose estimated outcome exceeds `y` by a threshold θ (default 0.15), the CRM:
1. Sets `triggered = True`
2. Constructs a **synthetic counterfactual observation** with the alternative action and the estimated outcome
3. Appends it to the agent's observation history

This observation then informs future DoWhy estimates — a durable, online causal belief update. The use of `k=3` samples per step (taking the median) reduces noise from individual LLM calls.

### 5.5 Component 4: Distribution Shift Evaluation Suite

SWE-bench Lite is partitioned along four axes using lightweight heuristics over the `problem_statement` and repository metadata:

| Axis | Values | Heuristic |
|------|--------|-----------|
| Language | python, javascript, go, rust | File extension patterns |
| Framework | django, flask, sklearn, pandas, react | Keyword patterns |
| Bug type | type_error, value_error, logic_error, … | Error-class regex |
| Codebase size | small, medium, large | Lines-of-code bucket |

The evaluation harness supports controlled OOD splits: train on one partition, test on another. Statistical significance is assessed using BCa bootstrap and paired permutation tests, implemented in `causa.evaluation.stats`.

---

## 6. Functional Block Diagram

### 6.1 System Flow Diagram

*See Figure 4 in the accompanying notebook (`causa_demo.ipynb`, Section 4) for the rendered architecture comparison between ReAct and Causa.*

The Causa decision loop at each step **t**:

```
Task description
      │
      ▼
 [SCM: identify_effect()]  ──────────────────────────────────┐
      │                                                       │
      │  back-door set Z = {hypothesis_space, context,        │
      │                      codebase_structure}              │
      ▼                                                       │
 [DoWhy: estimate ATE(tool=t) for each tool]                 │
      │                         ▲                            │
      │                         │ history grows              │
      ▼                         │                            │
 [Action = argmax_t ATE(t)]     │                            │
      │                         │                            │
      ▼                         │                            │
 [Execute tool in environment]  │                            │
      │                         │                            │
      ▼                         │                            │
 [Observe outcome y]            │                            │
      │                         │                            │
      ▼                         │                            │
 [CRM: query LLM for           │                            │
  counterfactual outcomes]      │                            │
      │                         │                            │
      ├── if est > y + θ ──► [synthesise row] ──────────────►│
      │                                                       │
      └──────────────────────────────────────────────────────┘
             (loop until tests_passed or step_budget exhausted)
```

### 6.2 Module Map

| Module | Path | Purpose |
|--------|------|---------|
| SCM definition | `src/causa/domain/scm_debugging.py` | 9-node debugging SCM |
| Causal identification | `src/causa/core/identifiability.py` | Back-door criterion |
| DoWhy scoring | `src/causa/planning/dowhy_scorer.py` | ATE estimation |
| Hybrid scorer | `src/causa/planning/hybrid_scorer.py` | Cold-start → steady-state transition |
| CRM | `src/causa/reflection/counterfactual.py` | Online belief update |
| Agent loop | `src/causa/agents/causal.py` | Ties all components |
| Evaluation runner | `src/causa/evaluation/runner.py` | Multi-arm evaluation |
| SWE-bench loader | `src/causa/evaluation/swebench.py` | HuggingFace → DebuggingTask |
| Trace writer | `src/causa/telemetry/writer.py` | Audit trail |

---

## 7. Preliminary Experiments and Results

### 7.1 Experimental Setup

**Task suite:** 70 synthetic debugging tasks covering all 8 × 3 × 3 = 72 combinations of error type × codebase structure × context availability (minus 2 filtered OOD instances). Each task has a deterministic outcome simulator driven by the SCM.

**LLM provider:** MockLLMClient — a deterministic stub responding to structured prompts (`[CAUSA::counterfactual]`, `[CAUSA::score_actions]`) with hash-seeded but plausible responses. This ensures full reproducibility without API cost.

**Agent settings:** `step_budget=12`, `reflection_samples=3`, `warm_start_prior=1600`, `dowhy_min_history=10`, `reflection_threshold=0.15`, `success_threshold=0.9`.

*Note on `warm_start_prior`:* runs before 2026-08-01 used 40 rows. The prior is now sized for **stratified** effect estimation (§7.3.8): the scorer conditions on the current context, so the usable sample per decision is the prior divided by the number of context combinations, then split again across 7 candidate tools. At 40 rows every stratum was far too thin. These rows are generated by NumPy at no API cost, so the size is bounded by estimator variance rather than budget.

### 7.2 Results

**Table 1a: Ablation Results — Mock LLM (140 tasks, 2 repeats per combination, seed=42, fully reproducible)**

| Arm | N | Success % | Mean Outcome | Steps (solved) | CRM Rate |
|-----|---|-----------|--------------|----------------|----------|
| **CAUSAL** (full system) | 140 | **67.1%** | **0.840** | **4.01** | **34.2%** |
| LLM_SCORER | 140 | 32.9% | 0.679 | 6.50 | — |
| CAUSAL_NO_REFLECTION | 140 | 25.7% | 0.639 | 4.47 | — |
| REACT | 140 | 17.1% | 0.628 | 4.75 | — |
| COT | 140 | 17.1% | 0.628 | 4.75 | — |
| NO_MEMORY | 140 | 4.3% | 0.611 | 1.00 | — |

**Table 1b: Ablation Results — Real GPT-4o-mini on the synthetic task suite (20 tasks, 3 reflection samples, concurrent runner, 2026-07-01)**

*Note on task source:* this run uses the same synthetic task generator as Table 1a (`make_synthetic_tasks()`), with a real LLM instead of the mock LLM answering each step. It is not an evaluation on real SWE-bench Lite GitHub issues — see Table 1c below for that.

| Arm | N | Success % | Mean Outcome | Steps (solved) | CRM Rate | Time (s) |
|-----|---|-----------|--------------|----------------|----------|----------|
| **LLM_SCORER** | 20 | **70.0%** | **0.840** | 5.71 | — | 201.5 |
| COT | 20 | 30.0% | 0.666 | 5.33 | — | 218.5 |
| CAUSAL | 20 | 20.0% | 0.622 | 7.50 | **0.0%** | 424.8 |
| REACT | 20 | 20.0% | 0.617 | 5.00 | — | 80.4 |
| NO_MEMORY | 20 | 10.0% | 0.662 | 1.00 | — | 76.5 |
| CAUSAL_NO_REFLECTION | 20 | 5.0% | 0.617 | 9.00 | — | **13.3** |

**Table 1c: Ablation Results — Real GPT-4o-mini on real SWE-bench Lite GitHub issues (100 instances, concurrent runner, 2026-07-01)**

*Note on task source:* this run loads all 100 cached real SWE-bench Lite instances via `causa.evaluation.swebench.load_iter`. Input features are derived from each issue's real `problem_statement` via heuristics. Tool execution remains the synthetic stub in `causa/adapters/tools/stubs.py` — see the diagnosis in §7.3.2 for why this still matters for interpreting these numbers. This supersedes an earlier N=20 subset of the same pipeline (0%/20%/65% for CAUSAL/CAUSAL_NO_REFLECTION/LLM_SCORER), which pointed the same direction with less statistical weight.

| Arm | N | Success % | Mean Outcome | Steps (solved) | CRM Rate | Time (s) |
|-----|---|-----------|--------------|----------------|----------|----------|
| **LLM_SCORER** | 100 | **57.0%** | **0.825** | 5.91 | — | 450.0 |
| CAUSAL_NO_REFLECTION | 100 | 37.0% | 0.698 | 6.89 | — | **84.3** |
| COT | 100 | 7.0% | 0.582 | 5.29 | — | 744.7 |
| REACT | 100 | 1.0% | 0.521 | 2.00 | — | 811.3 |
| NO_MEMORY | 100 | 0.0% | 0.608 | — | — | 454.1 |
| CAUSAL | 100 | **10.0%** | 0.593 | 4.70 | **0.0%** | 1106.7 |

A prior 20-task run (2026-06-21, sequential, no concurrency) reproduces the same ranking: LLM_SCORER 75.0%, CAUSAL/CAUSAL_NO_REFLECTION 35.0%, COT 20.0%, REACT 15.0%, NO_MEMORY 10.0%. Both real-LLM runs disagree sharply with the mock-LLM ranking in Table 1a, where CAUSAL (67.1%) more than doubles LLM_SCORER (32.9%) — see §7.3.2.

> **Tables 1b and 1c are superseded.** Three defects (§7.3.8) were found and fixed on 2026-08-01, one of which silently disabled Component 3 entirely in every live run. Those tables remain here as the record that motivated the diagnosis; **Table 1d is the current result.**

**Table 1d: Ablation Results — Real GPT-4o-mini on the synthetic task suite, after the §7.3.8 fixes (20 tasks, 3 reflection samples, concurrent runner, 2026-08-01)**

| Arm | N | Success % | Mean Steps | CRM Rate | Time (s) |
|-----|---|-----------|------------|----------|----------|
| **LLM_SCORER** | 20 | **75.0%** | 5.87 | — | 128.9 |
| CAUSAL | 20 | 50.0% | **4.50** | 40.6% | 231.7 |
| CAUSAL_NO_REFLECTION | 20 | 45.0% | 4.44 | — | **15.5** |
| COT | 20 | 40.0% | 6.00 | — | 142.2 |
| REACT | 20 | 25.0% | 5.80 | — | 57.3 |
| NO_MEMORY | 20 | 10.0% | 1.00 | — | 63.0 |

Source: `experiments/results/baseline_openai_20260801_151531_fast.json`. Directly comparable to the pre-fix run of the same configuration earlier the same day (CAUSAL 30.0% at 8.67 steps, CRM 50.9%; LLM_SCORER 65.0%).

> ⚠️ **Table 1d is itself superseded — a fourth defect was found after it was recorded.** The synthetic prior was being re-seeded once per task into a shared history (`build_agent` called `seed_warm_start` unconditionally; `EvaluationRunner` builds one agent per task). At the prior size of 1600 used above, a 20-task run therefore held **32,000 synthetic rows against at most 240 real observations — real experience was 0.74% of the estimator's input.** Raising the prior from 40 to 1600 to support context stratification amplified a pre-existing 20× contamination into an 800× one.
>
> **Table 1e (corrected)** — same configuration, `seed_warm_start` made idempotent, run serially within each arm. Source: `experiments/results/baseline_openai_20260801_171432_fast.json`.
>
> | Arm | Success % | Mean Steps | CRM Rate | Wall time |
> |---|---|---|---|---|
> | **LLM_SCORER** | **75.0%** | 6.27 | — | 581.3 s |
> | CAUSAL | 65.0% | **5.69** | 32.3% | 1087.3 s |
> | CAUSAL_NO_REFLECTION | 65.0% | 6.00 | — | **7.2 s** |
> | COT | 25.0% | 3.40 | — | 818.9 s |
> | NO_MEMORY | 10.0% | 1.00 | — | 322.3 s |
> | REACT | 5.0% | 11.00 | — | 379.7 s |
>
> Two conclusions change. **(a)** The accuracy gap narrows from 25pp to 10pp — the causal arms gained 15–20 points, `LLM_SCORER` was unaffected as expected. **(b) The CRM's contribution is 0.0pp**, not +5.0pp: `CAUSAL` and `CAUSAL_NO_REFLECTION` both score 65.0%, while the reflection module multiplies wall-clock by 150×. The headline result is instead economic: **`CAUSAL_NO_REFLECTION` reaches 87% of the baseline's accuracy in 1.2% of its wall-clock time (81× faster) with zero LLM calls per decision.**

Three things changed materially, and one did not:

- **CAUSAL rose 30.0% → 50.0%**, and CAUSAL_NO_REFLECTION 25.0% → 45.0%.
- **CAUSAL's mean step count fell 8.67 → 4.50**, overtaking LLM_SCORER's 5.87. The efficiency argument of Finding 3 now holds on *step count* as well as wall-clock, which is the stronger form of the claim.
- **The CRM fires at all**, having been structurally incapable of firing in every previously reported run (§7.3.5).
- **LLM_SCORER still wins, 75.0% to 50.0%.** The headline reversal of §7.3.2 survives all three fixes. It is a real result about this system, not an artifact of the defects — see §7.3.8 for why, and for the structural reason the do-calculus layer is currently unable to beat plain conditioning on this SCM.

*Engineering note:* the live runner (`experiments/run_live_fast.py`) now runs all 6 arms concurrently with task-level parallelism inside each arm (`EvaluationRunner(parallelism=6)`), cutting wall-clock time from 1,015s (fully serial) to 424.8s for this run. This required making `PandasObservationHistory` thread-safe (it is shared across concurrent tasks within one arm); see `src/causa/adapters/history/pandas_history.py`.

### 7.3 Analysis

#### 7.3.1 Mock LLM: Component Contributions (140-task run, statistically robust)

| Contribution | Arms | Delta |
|---|---|---|
| Structured reasoning (NO_MEMORY → REACT) | 4.3% → 17.1% | +12.8 pp |
| Correlational history (REACT → LLM_SCORER) | 17.1% → 32.9% | +15.8 pp |
| do-calculus alone underperforms LLM (LLM_SCORER → CAUSAL_NO_REFLECTION) | 32.9% → 25.7% | **−7.2 pp** |
| CRM C3 (CAUSAL_NO_REFLECTION → CAUSAL) | 25.7% → 67.1% | **+41.4 pp** |
| **Net gain over floor (NO_MEMORY → CAUSAL)** | 4.3% → 67.1% | **+62.8 pp** |

The 140-task run yields a sharper finding than the preliminary 70-task run: **DoWhy without CRM (CAUSAL_NO_REFLECTION, 25.7%) actually underperforms pure LLM scoring (LLM_SCORER, 32.9%).** The causal planning layer requires the CRM's synthetic observation injection to accumulate a large enough history for its ATE estimates to converge. With CRM active (34.2% trigger rate), CAUSAL at 67.1% more than doubles the LLM_SCORER baseline — a **+34.2pp gain purely from counterfactual belief update**, making CRM not just the dominant contributor but the necessary component. DoWhy + CRM is the load-bearing combination; DoWhy alone is insufficient.

CAUSAL also solves tasks in 4.01 steps vs 6.50 for LLM_SCORER — a 38% step-count reduction, directly reducing token cost in production settings.

#### 7.3.2 Real LLM: A Reproducible Reversal of the Mock-LLM Ranking

**Finding 1 — On real GPT-4o-mini, LLM_SCORER decisively beats CAUSAL, reproduced across four independent runs, including a statistically solid N=100 run on real SWE-bench Lite issues.**

| Run | Task source | N | LLM_SCORER | CAUSAL | CAUSAL_NO_REFLECTION |
|---|---|---|---|---|---|
| 2026-06-21 | Synthetic | 20 | 75.0% | 35.0% | 35.0% |
| 2026-07-01 (concurrent runner) | Synthetic | 20 | 70.0% | 20.0% | 5.0% |
| 2026-07-01 (concurrent runner) | Real SWE-bench Lite | 20 | 65.0% | 0.0% | 20.0% |
| 2026-07-01 (concurrent runner, full run) | **Real SWE-bench Lite** | **100** | **57.0%** | **10.0%** | **37.0%** |

The N=100 run is the most statistically solid evidence to date: LLM_SCORER solves 57 of 100 real GitHub issues; CAUSAL solves 10. This is the opposite of the mock-LLM ranking (Table 1a), where CAUSAL (67.1%) more than doubles LLM_SCORER (32.9%), and it is not measurement noise — it reproduces across four runs on two different task sources at multiple sample sizes.

**A second, unexpected pattern in the N=100 run: CAUSAL_NO_REFLECTION (37.0%) beats CAUSAL (10.0%) by 27pp, despite CRM's trigger rate being 0.0%.** If the CRM never fires, the two arms' action-selection logic should be identical — the only difference is that CAUSAL additionally *asks* the LLM for counterfactual estimates without ever acting on the answer. Since each arm holds its own `PandasObservationHistory` and (per Finding 1's diagnosis) that history's early ATE estimates are highly sensitive to whichever few real observations land first, and since tasks execute concurrently within an arm (`EvaluationRunner(parallelism=6)`), the two arms accumulate their real observations in different, non-deterministic orders — compounded by GPT-4o-mini not being perfectly reproducible even at temperature 0. A prior with genuine signal would be robust to this ordering; a prior that is mostly noise (Finding, below) is not. The 27pp gap between two arms whose decision logic is nominally identical is itself evidence for how unstable the current warm-start prior makes the system, independent of the mean success-rate gap to LLM_SCORER.

**Diagnosis — traced to two specific code paths, not the SCM's graph structure.** The 9-node causal graph (`causa/domain/scm_debugging.py`) is a hand-specified structural assumption — a defensible design choice, and explicitly out of scope to discover from data (§4). The actual root causes are downstream of the graph:

1. **The synthetic warm-start prior does not encode tool-specific signal.** `causa/planning/warm_start.py`'s `SyntheticWarmStart._sample()` generates the 40 warm-start rows in topological order; for the `information_gained` variable specifically, its branch only special-cases parents named `information_gained` or `root_cause_identified` — neither matches `information_gained`'s *own* real parents (`tool_selected`, `context_available`). So every warm-start row's `information_gained` is drawn from `Normal(0.5, 0.1)` **independent of which tool was chosen**. DoWhy's very first ATE estimates, before any real observations accumulate, are fit against data with no genuine tool-quality signal to find. §7.3.4 below instruments this directly by snapshotting the ATE ranking before, during, and after real-observation accumulation.
2. **Tool execution is a hash-based stub, identical for mock and real LLM.** `causa/adapters/tools/stubs.py` computes every tool's `information_score` as a hash of `(task_state, tool_name)` plus a hand-authored "affinity" bonus (e.g. `static_analyzer` gets +0.25 for `type_error`) — there is no real static analysis, test execution, or patch application anywhere in the current system, regardless of task source. `build_agent()` calls `make_tool_registry()` identically for every arm and every LLM provider (`causa/cli/runtime.py`), so switching mock→GPT-4o-mini only changes *which tool name gets chosen*, never what executing it "means."

Given (1) and (2), CAUSAL's real-LLM performance depends entirely on how many *genuine* (stub-simulated) observations accumulate in the shared history within a single arm's run, before the noisy prior gets overwhelmed. At 140 mock-arm tasks sharing one history, enough accumulate. At N=100 real-LLM tasks they accumulate more than at N=20 (CAUSAL's success rate rose from 0% to 10% between the two real-issue runs) but evidently still not enough to consistently overwhelm the noise — and the arm-to-arm variance described above suggests the system is still in a regime where accumulated real signal and prior noise are comparably influential, rather than one dominating the other. LLM_SCORER has no such prior to be wrong about, which is precisely why it wins here. This is a data-volume-compounding-a-noisy-prior problem, not evidence against the SCM's structure or the causal-planning approach in principle.

**Finding 2 — CRM trigger rate = 0% in all four real-LLM runs.** ~~GPT-4o-mini's counterfactual estimates never exceed the observed outcome by the θ margin.~~ **Superseded — see §7.3.5.** The 0% rate was not a property of θ, of the prompt, or of GPT-4o-mini's calibration. A response-shape mismatch discarded every counterfactual estimate before the threshold comparison ran, so Component 3 was structurally inert in every result reported in Tables 1b and 1c. Post-fix the trigger rate is 40.6% (Table 1d). One observation from the original analysis stands unaffected: the `AdaptiveThreshold` policy in `causa/reflection/threshold.py` is implemented but still never wired into `build_agent()` — only the constant `StaticThreshold` is used.

**Finding 3 — the efficiency argument survives even though the accuracy argument currently does not.**
CAUSAL_NO_REFLECTION completes 100 real-issue tasks in 84.3 seconds versus 450.0 seconds for LLM_SCORER (~5× wall-time saving), because DoWhy needs no LLM calls once the observation history exceeds `dowhy_min_history`. This holds regardless of the accuracy reversal above: even with a currently uninformative prior, the DoWhy-only path is dramatically cheaper per query, which matters independently of the accuracy question and remains a fair target for the prior-recalibration work below.

#### 7.3.4 Instrumented Observation: How the ATE Ranking Evolves From Warm-Start to Real Data

To make the Finding-1 diagnosis concrete rather than inferred, `causa/experiments/observe_ate_evolution.py` runs CAUSAL_NO_REFLECTION sequentially over 20 real SWE-bench Lite issues and snapshots DoWhy's per-tool ATE estimate — `E[tests_passed | do(tool=t)]` — at five checkpoints: after the 40-row warm-start only, then after every 5 real tasks.

**Figure: ATE evolution across checkpoints** (`causa/ate_evolution.png`) shows the top-ranked tool changing at almost every checkpoint: **documentation_lookup** (warm-start only, ATE=1.000) → **test_runner** (+5 tasks) → **log_inspector** (+10, +15, +20 tasks). The warm-start-only estimate of 1.000 for `documentation_lookup` is itself a symptom of the noise problem — an extreme value with no real observations behind it, arising purely from how few of the 40 synthetic rows happen to fall in that category. Once real observations begin arriving, the ranking reshuffles rather than converging smoothly toward a single confident best tool, consistent with a prior that supplies noise rather than signal for DoWhy to refine.

A second pattern, visible in the same figure: three tools (`code_search`, `patch_generator`, `regression_checker`) show completely flat ATE estimates across all five checkpoints, despite the underlying task-selection log showing they *were* chosen a handful of times each (4, 7, and 8 times respectively, versus 46 each for the two most-favoured tools, out of ~150 total observations). Because action selection is a plain `argmax` over ATE estimates with no exploration mechanism (no ε-greedy, UCB, or Thompson sampling anywhere in `causa/planning/hybrid_scorer.py` or `dowhy_scorer.py`), a tool that scores low early — for whatever reason, including warm-start noise — gets selected rarely, accumulates few real observations, and therefore has little opportunity for its estimate to be corrected. This is a third, independent contributor to the real-LLM performance gap, layered on top of the noisy prior (Finding 1) and the stub tool execution: **a rich-get-richer selection dynamic that can lock in an early, noise-driven misjudgement.**

#### 7.3.5 The θ Sweep Was Measuring a Parser Bug — Retraction and Correct Diagnosis

**This section previously reported the 0% CRM trigger rate as a negative result about θ and about GPT-4o-mini's counterfactual calibration. That conclusion is withdrawn.** The θ sweep below was invalid: the threshold test it purported to measure was never reached by any code path.

| θ | Success % | CRM trigger rate | Wall time |
|---|---|---|---|
| 0.15 (default) | 0.0% | 0.0% | 429.0s |
| 0.05 | 0.0% | 0.0% | 403.3s |
| 0.02 | 0.0% | 0.0% | 394.7s |

The reading at the time was that a 0.0% rate at θ = 0.02 — a bar so low that any alternative estimated two percentage points above the observed outcome clears it — ruled out threshold recalibration and implicated the prompt's *"be calibrated"* instruction as an anchor. That inference was reasonable from the evidence available, and wrong.

**Actual cause: a response-shape mismatch in `CounterfactualReflectionModule._parse`.** The module requested a top-level JSON *array* while calling the LLM with `json_mode=True`, which maps to OpenAI's `response_format={"type": "json_object"}`. That mode **forbids a top-level array**, so the model complied by wrapping the array under a key of its own choosing — `{"results": [...]}` — and the parser, which accepted only `isinstance(parsed, list)`, discarded every response as unparseable. `_gather_estimates` therefore returned an empty list, `reflect()` returned `triggered=False` unconditionally, and **the comparison `est.median − observed_outcome > θ` never executed once.** The sweep was measuring a parser, not a threshold; identical 0.0% readings at three θ values are the signature of a θ-independent failure, which in hindsight is what that table shows.

Verified directly against the live API. Given an observed outcome of 0.15, GPT-4o-mini returned well-differentiated and entirely usable estimates — `read_traceback` 0.8, `grep_codebase` 0.5, `run_tests` 0.4 — and `_parse` returned `{}`. The largest of those would have cleared **every** θ in the table by a margin of 0.65. The model's calibration was never the problem.

**Why it survived so long.** `MockLLMClient._counterfactual_response` returns a bare JSON array, which is valid and parses correctly. The entire 95-test suite ran against the mock and passed throughout, while the module produced nothing against every real provider. The failure was also invisible in the trace: `CausalPlanningAgent._format_reflection_note` reported both "no alternatives offered" and "estimates unusable" as the same benign string, `reflection: skipped (no alternatives)`.

Three corrections follow, and are implemented (§7.3.7):

1. `causa/parsing.py` (new) — `extract_records()` accepts a bare array, an object wrapping the array under *any* key, or a lone unwrapped record. Both the CRM and the LLM scorer now parse through it. The scorer was one model-chosen key away from the same silent failure: it special-cased the literal key `"actions"` and GPT-4o-mini happens to pick it, but nothing in the request pinned that choice.
2. The prompts now request an object rather than an array, so the model is not being asked for a shape `json_mode` forbids.
3. `ReflectionUpdate.n_alternatives` distinguishes "nothing to reflect on" from "estimates unusable", and the LLM scorer emits a loud warning when it parses zero scores — its silent fallback assigns every candidate an identical default, which collapses the argmax to candidate order while looking like a deliberate ranking.

**The retraction is narrow.** Finding 1 of §7.3.2 — LLM_SCORER beating CAUSAL — does *not* depend on this defect. With the CRM genuinely firing at 40.6%, LLM_SCORER still leads 75.0% to 50.0% (Table 1d). The two were independent problems, and fixing this one did not rescue the claim.

#### 7.3.6 Implications for Remaining Work

These findings motivate six concrete directions for the post-mid-sem phase, revised from the original plan now that threshold calibration (previously priority 3) has been empirically tested and ruled out:

> **Re-prioritised 2026-08-01 (§7.3.8).** Points 1, 2 and 4 are now implemented *and* live-validated. The ruling-out of threshold calibration in point 4 stands, but for a different reason than stated — the θ experiment was invalid (§7.3.5), and θ turned out never to have been the operative variable. Point 6's sequencing is superseded: constructing a domain with a genuine back-door confounder now precedes the OOD suite, because on the current graph the adjustment set is empty and the do-calculus cannot demonstrate any advantage over plain conditioning regardless of prior quality.

1. **Fix the warm-start generator's `information_gained` sampling (highest priority):** `SyntheticWarmStart._sample()` needs to condition on `tool_selected`, not just on `information_gained`/`root_cause_identified` being parents of the variable being sampled — currently it doesn't condition on the tool at all for the one variable where tool choice matters most. This is a direct code fix, not a re-tuning exercise, and should be done before any other prior-quality work. **Implemented** — see §7.3.7.

2. **Add an exploration mechanism to action selection (new, motivated by §7.3.4):** Replace the plain `argmax` with an exploration-aware policy (ε-greedy over the ATE estimates) so tools that score poorly early — plausibly from prior noise rather than genuine unsuitability — are still sampled occasionally and given a chance to correct their estimate. **Implemented** — see §7.3.7.

3. **Per-episode prior (structural fix):** Replace the fixed 40-row synthetic warm-start with a small per-episode prior seeded from the task's own first 3–5 observations, removing the generic-prior mismatch at its source rather than patching the generator. Not yet implemented.

4. **Redesign the CRM's counterfactual prompt, not its threshold:** §7.3.5 shows θ recalibration alone does not work. The prompt's "be calibrated" instruction was the leading suspect. **Implemented** — see §7.3.7.

5. **A real code-execution harness is the actual prerequisite for any "real SWE-bench Lite resolution rate" claim.** Both real-issue and synthetic real-LLM runs currently share the same stub tool simulator (`causa/adapters/tools/stubs.py`) — none of Causa's results to date reflect real static analysis, test execution, or patch application. Building this (or integrating an existing SWE-bench execution harness) is a prerequisite for the OOD distribution-shift suite (C4) to mean what it claims to mean, and should be sequenced before, not after, the OOD work. Not yet implemented.

6. **Distribution-shift evaluation:** The OOD partition suite (C4) tests whether causal structure provides robustness that LLM_SCORER lacks when the test distribution is shifted away from training. Given the real-LLM reversal in §7.3.2, this suite should be run only *after* prior recalibration (points 1–4) — otherwise a mismatched prior would confound any OOD-robustness result. This is now a prerequisite step, not a parallel track.

#### 7.3.7 Implementation Status: Fixes 1, 2, and 4 Are Coded and Unit-Tested, Live Validation Is Pending

Three fixes were implemented directly in response to §7.3.2–§7.3.5:

- **Warm-start tool-conditioning** (`causa/domain/tool_priors.py`, new; `causa/planning/warm_start.py`, modified): the synthetic prior now draws `information_gained` from per-tool quality ranges matching the stub tool simulator, instead of `Normal(0.5, 0.1)` independent of `tool_selected`. Verified directly: a 200-row sample now shows a 0.20-point spread in mean `information_gained` across tools (0.587 for the best-suited tool down to 0.389 for the worst), where it previously showed none.
- **ε-greedy exploration** (`causa/agents/causal.py`, `causa/config/settings.py`, `causa/cli/runtime.py`): `CausalPlanningAgent._choose_action` now takes a random candidate with probability `exploration_epsilon` (new setting, default 0.0 — opt-in, no behaviour change unless configured) instead of always taking the argmax.
- **De-anchored CRM prompt** (`causa/reflection/counterfactual.py`): the prompt no longer reveals the observed outcome score before asking for counterfactual estimates (removing the anchor identified in §7.3.5), and the system prompt now explicitly asks for a differentiated, confident estimate per alternative instead of warning against claiming alternatives are better.

All three changes are covered by the existing 95-test unit suite (all passing) and were checked for regressions before any live testing.

> **Caveat on the first bullet, added 2026-08-01.** The tool-conditioning fix was verified only at `information_gained` — the variable it directly touches — and the 0.20-point spread quoted above is real. But the signal did not survive to the outcome: the very next node in the chain was ignoring its parent, so `corr(information_gained, tests_passed)` measured **−0.007**. The fix was correct and, on its own, inert. Verifying a repair at the point of change rather than at the point of consequence is the recurring theme of §7.3.8.

**Live re-validation is currently blocked, for an unrelated reason discovered while attempting it.** A live GPT-4o-mini re-run (100 real SWE-bench Lite tasks) produced a collapse to near-0% success across every LLM-calling arm (LLM_SCORER, REACT, COT, CAUSAL), which at first looked like a serious new problem. Tracing the cause: `causa/agents/base.py`'s per-task exception handler (`except Exception: terminal = TaskOutcome.ERROR`) was silently converting API errors into ordinary task failures, with no visible signal that anything had gone wrong. Direct inspection of the error text showed the actual cause was **`RateLimitError: ... requests per day (RPD): Limit 10000, Used 10000`** — the OpenAI account's *daily* request quota, exhausted by the cumulative volume of live testing done this session, not a transient rate limit and not evidence about the fixes above. A controlled sequential (non-concurrent) re-test of LLM_SCORER on 10 tasks, run before the quota was fully exhausted, returned a normal 30% success / 0.771 mean outcome, confirming the collapse was infrastructure, not a regression.

Two engineering fixes came out of this, independent of the three listed above: `OpenAILLMClient` now sets `max_retries=6` and an explicit `timeout` (previously relying on the SDK default of 2 retries, insufficient at the concurrency levels the live runners use); and `BaseAgent.run()` now prints a visible message when a task errors out, so a quota/rate-limit event is never silently indistinguishable from a genuine model failure again.

**Net effect:** the three fixes are implemented and unit-verified, but have not yet been evaluated against live GPT-4o-mini, because the account's daily quota was exhausted before a valid low-concurrency run could complete. The last valid live result remains Table 1c (N=100, pre-fix: LLM_SCORER 57.0%, CAUSAL 10.0%, CAUSAL_NO_REFLECTION 37.0%). Re-running Table 1c with all three fixes enabled, once quota resets, is the immediate next step and the natural first result for the final dissertation.

> **Update, 2026-08-01.** Live validation has now been completed (Table 1d), and it exposed three further defects that the §7.3.7 fixes had masked rather than resolved. These are documented in §7.3.8.

#### 7.3.8 Three Defects Behind the Causal Arm's Underperformance (2026-08-01)

Live re-validation of §7.3.7's fixes produced CAUSAL 30.0% against LLM_SCORER 65.0% — still a decisive reversal, and now with the additional signature that CAUSAL burned **8.67 steps** to LLM_SCORER's 4.85. Succeeding half as often while spending nearly twice the budget is not a marginal-quality problem; it indicates the arm was selecting badly, not merely slowly. Three independent defects were isolated.

**Defect 1 — Component 3 was structurally inert.** The parser bug of §7.3.5. Fixed; trigger rate 0% → 40.6%.

**Defect 2 — the warm-start prior's causal chain was severed mid-way, then too shallow to propagate.** `SyntheticWarmStart._sample()`'s binary branch special-cased `role == OUTCOME` against the literal variable name `patch_quality`. Every *other* binary node fell through to `base = 0.5` — an unbiased coin flip that ignored its parents entirely. In the debugging SCM that node is `root_cause_identified`, sitting mid-chain:

```
tool_selected → information_gained → root_cause_identified → patch_quality → tests_passed
```

so the tool-quality signal that §7.3.7's `TOOL_INFO_PRIORS` fix injects into `information_gained` was destroyed one link downstream. Measured over 2,000 synthetic rows: `corr(information_gained, root_cause_identified) = −0.006`, and consequently `corr(information_gained, tests_passed) = −0.007`. **The prior taught DoWhy nothing whatsoever about which tool works**, and the 0.126 spread in mean success across tools was pure sampling noise — it ranked `test_runner` above `patch_generator`, contradicting the tool-quality table the prior is built from.

Deriving each binary node's probability from its own parents reconnected the chain, but exposed a second, quieter problem: the response curve `0.15 + 0.7x` is too shallow. Over the range `information_gained` actually occupies in this domain (~[0.30, 0.65], since `TOOL_INFO_PRIORS` caps the per-tool mean at 0.61) it maps to P ∈ [0.36, 0.61] — barely distinguishable from a coin flip — and two chained Bernoulli draws attenuated what was left. End-to-end correlation recovered only to +0.035. Re-centring and sharpening the curve (`P = clip(0.5 + 2.5·(x̄ − 0.45))`) brought it to **+0.470**, with `patch_generator` now correctly ranked first and a 0.339 spread across tools.

**Defect 3 — the do-calculus scorer never read the state it was given.** `DoWhyActionScorer.score()` accepted a `state` argument and used it nowhere. Every candidate received the context-*averaged* effect E[Y | do(X=a)], a single global number per tool. Measured across three maximally different contexts, the scorer returned **one identical ranking** and selected the same tool every time.

This cannot express the policy the domain rewards. Tool payoff here is dominated by a tool × error-type **affinity** term: a matching tool receives +0.25 `information_gained` against a base range topping out at 0.60, and success requires ≈0.79 — so the affinity bonus is precisely the difference between reachable and unreachable success. Averaging the effect over error types integrates that term away completely. LLM_SCORER, which does nothing more sophisticated than render the state into its prompt, was winning for this reason alone.

The fix estimates the **conditional** effect E[Y | do(X=a), C=c] by stratifying the history on the current context, with a coarsening cascade that sheds the most downstream conditioning variable when a stratum falls below the sample size the estimator needs, degrading to the old context-averaged behaviour rather than to a garbage estimate. Only pre-treatment non-descendants of the action are eligible, so back-door identification is preserved. Post-fix the scorer produces distinct rankings per context and selects the affinity-matched tool: `log_inspector` for `runtime_error`, `code_search`/`documentation_lookup` for `import_error`, `static_analyzer` for `type_error`.

**Combined effect (Table 1d):** CAUSAL 30.0% → 50.0%, mean steps 8.67 → 4.50.

##### A structural finding that outlasts these three fixes

While tracing Defect 3, the back-door adjustment set computed for this SCM was found to be **empty**. This is not a bug — it is correct for the graph as drawn. The only path from `tool_selected` to `tests_passed` is the directed causal path, and `hypothesis_space`, the action's sole parent, reaches the outcome exclusively *through* the action. There is no confounding to adjust for.

The consequence is worth stating plainly, because a viva panel will find it: on this SCM, **E[Y | do(X)] ≡ E[Y | X]**. The do-calculus machinery is doing no work relative to plain conditioning, and the "interventional, not correlational" claim of §5.3 is not currently earning its keep — not because the implementation is wrong, but because the hand-specified graph contains no back-door path for it to block. Every result attributed to "do-calculus" in this report is, on this graph, obtainable by conditioning alone.

This reframes the remaining work. The causal-planning layer cannot demonstrate an advantage over correlational scoring on a graph with no confounding, however well implemented. Establishing that advantage requires a domain where a genuine confounder exists — for instance, an unobserved task-difficulty variable influencing both tool choice and outcome, which is both realistic for debugging and exactly the structure back-door adjustment is designed to handle. This is now the highest-priority item for the final dissertation, ahead of the OOD suite, and supersedes point 6 of §7.3.6 in sequencing.

##### Methodological note

All three defects share a failure signature worth recording. Each was invisible to the 95-test suite, because each test verified the *shape* of an output rather than its *information content*: the CRM's tests asserted correct behaviour given a parseable response (via a mock that returns a shape real providers cannot); the warm-start tests asserted that every column exists and every value lies in range; the scorer had no test asserting its ranking depends on the state at all. A prior can be structurally perfect and informationally empty, and every one of those tests passes. The regression tests added alongside these fixes assert propagated signal — correlations through the chain, ranking variation across contexts — rather than well-formedness. Suite size is now 117.

---

## 8. Plan of Work

**Table 2: Dissertation Timeline**

| Phase | Dates | Work Done / Planned |
|-------|-------|---------------------|
| Literature Review & Proposal | Apr 25 – May 15, 2026 | Survey ReAct, CLadder, Kıcıman et al., SWE-bench, DoWhy. Define SCM variables and causal edges. Submit dissertation outline. ✓ |
| Causal Graph & DoWhy Integration | May 16 – May 29, 2026 | Build Causal Graph Extractor (networkx), integrate DoWhy library, implement synthetic prior warm-start for cold-start handling. ✓ |
| Baseline Agent Evaluation | May 23 – Jun 5, 2026 | Implement and evaluate ReAct, CoT, LLM-Scorer, and no-memory baselines on synthetic and SWE-bench subset. ✓ |
| Causal Planning & Counterfactual Module | Jun 6 – Jun 19, 2026 | Implement Causal Planning Layer and CRM. Build end-to-end demo. 95 tests passing. ✓ |
| **Mid-Semester Evaluation (30%)** | **Jun 27 – Jul 3, 2026** | **Present baseline vs. causal agent results to supervisor and examiner. [CURRENT]** |
| Ablations & Distribution Shift Suite | Jul 4 – Jul 24, 2026 | Run OOD ablation studies. Build SWE-bench partitioned evaluation suite across 4 axes. Robustness analysis. |
| Dissertation Writing & Review | Jul 25 – Aug 7, 2026 | Complete full dissertation draft. Supervisor review and final revisions. |
| Viva Voce (60%) | Aug 8 – Aug 14, 2026 | Final oral defence. |

---

## 9. Literature References

1. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR 2023*. arXiv:2210.03629.

2. Jin, Z., Chen, Y., Leeb, F., Gresele, L., Kamal, O., Lyu, Z., … & Schölkopf, B. (2023). CLadder: Assessing Causal Reasoning in Language Models. *NeurIPS 2023*. arXiv:2312.04350.

3. Kıcıman, E., Ness, R., Sharma, A., & Tan, C. (2023). Causal Reasoning and Large Language Models: Opening a New Frontier for Causality. arXiv:2305.00050.

4. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? *ICLR 2024*. arXiv:2310.06770.

5. Sharma, A., & Kıcıman, E. (2020). DoWhy: An End-to-End Library for Causal Inference. arXiv:2011.04216.

6. Pearl, J., & Mackenzie, D. (2018). *The Book of Why: The New Science of Cause and Effect*. Basic Books.

7. Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.

8. Peters, J., Mooij, J. M., Janzing, D., & Schölkopf, B. (2016). Causal Discovery with Continuous Additive Noise Models. *Journal of Machine Learning Research*, 15(1), 2009–2053.

9. Sun, J., Xu, C., Tang, L., Wang, S., Lin, C., Gong, Y., … & Guo, J. (2024). Think-on-Graph: Deep and Responsible Reasoning of Large Language Models on Knowledge Graphs. *ICLR 2024*. arXiv:2307.07697.

10. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., … & Zhou, D. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *NeurIPS 2022*. arXiv:2201.11903.

---

*End of Report*

---
> **Submission notes for Arpan:**
> - Convert to Word: `pandoc MID_SEM_REPORT_Arpan_Ghosh.md -o MID_SEM_REPORT_Arpan_Ghosh.docx` then apply BITS-standard formatting
> - Attach the 7 notebook figures: export from `notebooks/causa_demo.ipynb` as PNG and embed in Word as Figure 1–7
> - The `causa_demo.ipynb` notebook is the live demo companion — run all cells top-to-bottom for the viva
