# PhiLearn

### A Systematic Investigation of Φ-Reward Learnability in Large Language Models

## Overview

PhiLearn investigates whether IIT-inspired Φ rewards can be learned and
optimized in Large Language Models (LLMs) through reinforcement
learning.

The project examines why Φ-reward optimization may fail to improve
consistently and whether maximizing Φ leads to improvements in the
underlying properties it is intended to capture.

We investigate five complementary dimensions of learnability:

## Research Dimensions

1.  **Predictive Learnability:** Can response-level representations
    predict Φ rewards on unseen prompts?

2.  **Optimization Learnability:** Can policy optimization (GRPO)
    increase the expected Φ reward?

3.  **Generalizable Learnability:** Do Φ improvements transfer to unseen
    prompts and domains?

4.  **Joint Learnability:** Can Φ be increased while preserving or
    improving task accuracy?

5.  **Property Learnability:** Does increasing the Φ proxy reward
    improve the IIT-inspired properties it is intended to capture?

## Experimental Framework

We use reinforcement learning with Group Relative Policy Optimization
(GRPO) to investigate Φ-reward optimization.

Key experimental comparisons include:

-   Base models
-   Accuracy-only training
-   Φ-only training
-   Joint Φ and accuracy training

Intrinsic Information Reward ((I\_{`\mathrm{int}`{=tex}})) is used as a
positive control to compare the learnability of different IIT-inspired
rewards.

## Behavioral Analysis

We additionally investigate behavioral changes associated with Φ-only
optimization, including:

-   Overgeneration
-   Semantic Degeneration
-   Post-Solution Degeneration
-   Unnecessary Repetition
-   Termination Failure
-   Goal Drift
-   Logical Contradiction

These analyses help identify potential reward--property misalignment and
unintended behavioral consequences of reward optimization.

## Evaluation Metrics

Depending on the experiment, we employ:

-   AUROC
-   Spearman Correlation
-   (R\^2)
-   Pairwise Ranking Accuracy
-   Reward Improvement ((`\Delta`{=tex}`\Phi`{=tex}))
-   Task Accuracy
-   KL Divergence
-   Empirical Pareto Frontier

## Research Objective

The ultimate goal of PhiLearn is to establish an empirical assessment
framework for understanding the predictability, optimizability,
generalizability, and validity of IIT-inspired rewards in LLMs.

**Important:** Increasing a numerical Φ reward does not necessarily
demonstrate improvement in the underlying IIT-inspired properties or
establish the presence of consciousness.

## Keywords

`LLMs` · `Integrated Information Theory` · `Φ Reward` · `GRPO` ·
`Reinforcement Learning` · `Reward Learnability` ·
`Predictive Learnability` · `Reward Hacking`
