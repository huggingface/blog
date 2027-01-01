---
title: "BH-Language-AI Research Map: 15 Open Studies on Bosnian LLMs, Agents, and Evaluation"
thumbnail: /blog/assets/bh-language-ai-research-map/thumbnail.png
authors:
- user: admiragic
---

# BH-Language-AI Research Map: 15 Open Studies on Bosnian LLMs, Agents, and Evaluation

BH-Language-AI is an open initiative by Kolektiv d.o.o. (Jelah) and Gamatrade d.o.o. (Usora) focused on Bosnian language technology: models, datasets, agents, and reproducible evaluation.

This post maps 15 published research works (latest versions PUB-042 to PUB-056, 29 Zenodo DOI records across BS/EN editions). The goal is practical: show what worked, what failed, and what to measure when building small language models and agents for a low-resource language.

- Research overview: https://bh-language-ai.pages.dev/istrazivanja
- Repository: https://katunlab.pages.dev/bs/repository
- Hugging Face org: https://huggingface.co/BH-Language-AI

## 1) Small language, small budget

**Dialect scale: dialect-dense vs joint SFT** (PUB-052, KATUN-2026-009)  
EN DOI: https://doi.org/10.5281/zenodo.25089514  
Compares dialect-dense and joint SFT for dialect learning in small models: when dense dialect training pays off, and when joint training is enough.

**Reproducible low-budget training for a small language** (PUB-056, KATUN-2026-013)  
BS DOI: https://doi.org/10.5281/zenodo.25088480 | EN DOI: https://doi.org/10.5281/zenodo.25089538  
A step-by-step recipe for reproducible low-budget training so others can repeat the process and obtain the same result.

## 2) Where LoRA breaks

**Why LoRA does not install grammar: a 9B negative result** (PUB-053, KATUN-2026-010)  
BS DOI: https://doi.org/10.5281/zenodo.25088472 | EN DOI: https://doi.org/10.5281/zenodo.25089520  
Negative result: LoRA adaptation on a 9B model does not install grammatical knowledge; cheap adaptation does not replace proper grammar training.

**Whack-a-mole ceiling: behavior cannot be installed** (PUB-054, KATUN-2026-011)  
BS DOI: https://doi.org/10.5281/zenodo.25088476 | EN DOI: https://doi.org/10.5281/zenodo.25089523  
Model behavior cannot be reliably installed by fine-tuning: fixing one issue causes another to pop up.

## 3) Runtime beats weights

**Runtime beats weights: rewrite + agent loop** (PUB-055, KATUN-2026-012)  
BS DOI: https://doi.org/10.5281/zenodo.25088478 | EN DOI: https://doi.org/10.5281/zenodo.25089531  
Query rewriting plus an agent loop outperformed fine-tuning weights for reliable tool calling. The runtime layer can deliver better results than additional training.

## 4) Small-agent tradeoffs

**Scale optimum for agent tool calling in small language models** (PUB-042, KATUN-2026-024)  
BS DOI: https://doi.org/10.5281/zenodo.25088488 | EN DOI: https://doi.org/10.5281/zenodo.25089544  
Finds the practical size optimum for reliable tool calling: too small fails, too large is expensive.

**The reasoning tax: agent behavior degradation under think profile** (PUB-043, KATUN-2026-025)  
BS DOI: https://doi.org/10.5281/zenodo.25088492 | EN DOI: https://doi.org/10.5281/zenodo.25089548  
Explicit reasoning (think profile) can degrade agent behavior; the study measures the performance tax.

**Catastrophic forgetting in tool SFT and replay mitigation** (PUB-044, KATUN-2026-026)  
BS DOI: https://doi.org/10.5281/zenodo.25088500 | EN DOI: https://doi.org/10.5281/zenodo.25089556  
Tool SFT can erase prior knowledge; replay mitigates the loss, with measured before/after effects.

## 5) Production quality

**Quality preservation under Q8 quantization for agent models** (PUB-045, KATUN-2026-027)  
BS DOI: https://doi.org/10.5281/zenodo.25088509 | EN DOI: https://doi.org/10.5281/zenodo.25089561  
Measures quality loss when moving agent models to Q8 for cheaper execution.

**Policy Engine as a verification layer in agent architecture** (PUB-046, KATUN-2026-028)  
BS DOI: https://doi.org/10.5281/zenodo.25088517 | EN DOI: https://doi.org/10.5281/zenodo.25089564  
A verification layer between agent and tools checks every action before execution: safety in the system, not in the model.

## 6) Training and evaluation discipline

**Training phase order: SFT→DPO vs DPO→SFT** (PUB-047, KATUN-2026-029)  
BS DOI: https://doi.org/10.5281/zenodo.25088519 | EN DOI: https://doi.org/10.5281/zenodo.25089571  
Direct comparison of training phase order.

**Agent evaluation metrology: one call vs loop** (PUB-048, KATUN-2026-030)  
BS DOI: https://doi.org/10.5281/zenodo.25088527 | EN DOI: https://doi.org/10.5281/zenodo.25089574  
How to measure agents correctly: single call vs full agent loop.

**Stopping criteria for iterative fine-tuning** (PUB-051, KATUN-2026-033)  
BS DOI: https://doi.org/10.5281/zenodo.25088536 | EN DOI: https://doi.org/10.5281/zenodo.25089600  
When to stop iterative fine-tuning before extra iterations start degrading the model.

## 7) Data and behavior safety

**License and provenance management in Dataset Factory** (PUB-049, KATUN-2026-031)  
BS DOI: https://doi.org/10.5281/zenodo.25088531 | EN DOI: https://doi.org/10.5281/zenodo.25089583  
A system for dataset license and provenance: every dataset knows where it came from and under which terms it can be used.

**Refusal spillover: calibrating refusal behavior** (PUB-050, KATUN-2026-032)  
BS DOI: https://doi.org/10.5281/zenodo.25088533 | EN DOI: https://doi.org/10.5281/zenodo.25089589  
Refusal can spill over into legitimate queries; calibration protects without suppressing useful answers.

## Why this matters for low-resource languages

Bosnian and other small languages need more than a base model. They need reproducible training, honest negative results, agent runtime controls, evaluation that matches real agent loops, and clean data provenance. These 15 studies are a public map of that work.

For exact metrics, tables, and citations, use the linked Zenodo records.
