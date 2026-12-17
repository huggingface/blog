---
title: "Mapping the AI Evaluation Ecosystem: Expertise, Access and Openness"
thumbnail: /blog/assets/mapping-evaluation-ecosystem/thumbnail.png
authors:
- user: evijit
  org: hfpolicy
- user: irenesolaiman
  org: hfpolicy
---

# Mapping the AI Evaluation Ecosystem: Expertise, Access and Openness

Third-party evaluation provides external scrutiny of AI systems and plays an important role in assessing their safety and security before and after deployment. The growing availability of open-weight models, public benchmarks and open-source evaluation tools has enabled a broader community of researchers to assess model capabilities, investigate potential harms and develop safeguards tailored to different deployment contexts.

Drawing on our work with the [EvalEval Coalition](https://evalevalai.com/), an open community of evaluation researchers and practitioners, and discussions at recent evaluator convenings, we examine how access to frontier models is distributed across the evaluation ecosystem, the range of risks assessed and the role of open evaluation infrastructure in broadening participation and facilitating public scrutiny.

**We introduce the Third-Party AI Evaluator Rolodex, an interactive directory of 72 organizations involved in AI evaluation, alongside guidance on openness and disclosure to support a stronger evaluation ecosystem.** The Rolodex brings together information on organizational expertise, previous evaluation engagements, publicly documented commitments and the availability of benchmarks and evaluation tools.

Of the 72 organizations reviewed, 31 had documented pre-release or embedded access, including six with embedded access through arrangements with Anthropic or OpenAI. Organizations headquartered in the US and UK accounted for 25 of the 31. Access also varied considerably across areas of expertise, with organizations specializing in safeguards and monitoring more frequently receiving access than those focused on consumer safety, societal harms, fairness or regional and linguistic contexts.

We will continue to expand this resource as new models, evaluation partnerships and research findings are announced.

## The Rolodex

The Rolodex includes organizations that conduct, commission or support evaluations of open-weight and closed-weight frontier models. We identified organizations through publicly documented evaluations, model and system cards, research publications and announcements of evaluation partnerships.

**Third-party evaluations** are assessments conducted by organizations external to the model developer. These include evaluations of publicly available models and assessments conducted before release. A subset of third-party evaluators participate in **embedded evaluations**, where researchers gain access to developers’ internal systems, documentation and personnel. Pre-release and embedded evaluations may overlap.

Readers can explore the Rolodex by **area of expertise, geographic location, institutional affiliation, availability of public benchmarks and evaluation tools, and documented relationships with model developers**. Open model developers and AI Safety and Security Institutes can use the directory to identify potential evaluation partners, examine their previous work and discover resources relevant to their assessments.

[Explore the full interactive Rolodex ↗](https://huggingface.co/spaces/hfpolicy/ai-evaluator-rolodex)

<iframe src="https://hfpolicy-ai-evaluator-rolodex.static.hf.space" width="100%" height="1590" frameborder="0" title="Third-party AI Evaluator Rolodex"></iframe>

## Timeline of Third-Party Evaluations

Recent evaluations span model families across open and closed weights. While some are conducted pre-release, open weights have enabled international testing post-release as well.

Figure 1 traces these developments from November 2024 to December 2026.

<iframe src="https://evijit-blog-assets.static.hf.space/december-rolodex-blog/timeline.html?v=1f7803b4" width="100%" height="717" frameborder="0" title="Timeline of third-party AI evaluations"></iframe>

***Figure 1.*** *Selected developments in third-party AI evaluation, November 2024–December 2026. The timeline covers evaluation arrangements, security incidents, emerging standards and policy proposals.*

## Distribution of access and expertise

The range of risks examined before deployment depends in part on which organizations have access to unreleased models and internal systems. Assessing how a system performs across languages or affects particular communities, for example, requires expertise in the contexts in which it will be used.

Drawing on developer system cards, evaluator reports and public announcements, we mapped 72 organizations involved in third-party AI evaluation. The [Rolodex of third-party evaluators](https://huggingface.co/spaces/hfpolicy/ai-evaluator-rolodex) documents their areas of expertise, institutional affiliations, locations, public evaluation resources and relationships with developers.

Of the 72 organizations, 40 had a publicly documented arrangement with at least one developer. Twenty-eight had tested a model before release and six had participated in embedded evaluations. Three organizations (METR, Apollo Research and Faculty) had done both, bringing the total with either form of access to 31. The other nine had research partnerships, advisory roles or other arrangements with developers.

### Access across developers and jurisdictions

While embedded evaluation arrangements remain concentrated among developers of closed-weight frontier models, the growing availability of open-weight frontier models has expanded opportunities for third-party evaluation. Access to model weights, public benchmarks and open-source evaluation frameworks enables researchers to conduct assessments independently of formal agreements with developers, adapt evaluation methodologies to local contexts and examine the effects of subsequent model modifications.

<iframe src="https://evijit-blog-assets.static.hf.space/december-rolodex-blog/developer_links.html?v=de4397bd" width="100%" height="1197" frameborder="0" title="Developer and evaluator relationships by region"></iframe>

***Figure 2.*** *Relationships between 16 developers and 42 evaluators, grouped by region. Each pair appears once. Dashed circles mark 11 illustrative examples of evaluations for which we found no developer agreement. Source: developer and evaluator disclosures compiled in the Rolodex, 2024–2026.*

**All six organizations with documented embedded access worked with Anthropic, OpenAI or both.** Pre-release evaluation arrangements were more widespread, particularly for assessments of general model capabilities. [Epoch AI](https://epochai.substack.com/p/gpt-54-set-a-new-record-on-frontiermath), [Artificial Analysis](https://artificialanalysis.ai/articles/openai-gpt5-5-is-the-new-leading-AI-model/) and the [ARC Prize Foundation](https://arcprize.org/blog/oai-o3-pub-breakthrough), for example, have evaluated unreleased models from OpenAI, while METR’s [Frontier Risk Report](https://metr.org/blog/2026-05-19-frontier-risk-report/) draws on internal models from four developers.

We observed differences in cross-border participation across the US and Chinese AI ecosystems. None of the eight US developers in Figure 2 publicly identified an evaluation partner headquartered in China, while Chinese developers reported engaging both domestic and international evaluators. Tencent credits Fangcun AI, ALICE and Singapore’s Neo Research, while Belgium-based [Aikido Security](https://www.aikido.dev/blog/ai-model-benchmarks-aug-21-2026) conducted a pre-release assessment of Z.ai’s GLM-5.3. Differences in disclosure practices, however, limit direct comparisons. An [October 2026 analysis](https://www.devdiscourse.com/article/international/3989783-china-ai-developers-publish-safety-tests-for-just-36-of-model-releases-report-finds) of nine leading Chinese developers found model-specific safety results for only 3.6% of their releases.

**Open weights facilitate cross-border evaluation even where direct institutional collaboration is limited.** Researchers and government institutes can assess models developed in other jurisdictions against locally relevant safety requirements using their own evaluation infrastructure. Recent examples include the US and UK institutes’ [joint assessment of Kimi K3](https://www.nist.gov/news-events/news/2026/07/uk-aisi-caisi-preliminary-assessment-kimi-k3s-cyber-capabilities), Vals AI’s [assessment of MiniMax M4](https://www.vals.ai/blogs/minimax-m4-safety-and-alignment) and SaferAI’s [evaluation of GLM-5.2](https://www.safer-ai.org/research/glm-5-2-evaluation-report).

### Coverage of risks and areas of expertise

<iframe src="https://evijit-blog-assets.static.hf.space/december-rolodex-blog/coverage.html?v=6926a0a4" width="100%" height="1422" frameborder="0" title="Access to frontier models by area of expertise"></iframe>

***Figure 3.*** *The 72 organizations by primary area of expertise and documented relationship with a developer. Each organization appears once, including those that conduct assessments across several domains. Source: the Rolodex, 11 December 2026.*

**Fifteen of the 19 organizations specializing in red-teaming and safeguards or control and monitoring had documented pre-release or embedded access. Only one of the 16 specializing in child and consumer safety, societal harms and fairness, or language and regional context had either form of access.** Pattrn AI assessed Gemini 4 Argon for harmful manipulation before release.

Other specialists contributed through different arrangements. Thorn [conducts child safety assessments for OpenAI](https://info.thorn.org/red-teaming-for-ai-companies), MLCommons is [expanding its AILuminate benchmark](https://mlcommons.org/2026/03/airr-multilingual-apac) with Microsoft and Google DeepMind, and the Collective Intelligence Project and Karya have conducted [community-based evaluations in India](https://blog.cip.org/p/from-global-dialogues-to-democratic). Figure 3 measures the participation of specialist organizations. Individual assessments may cover additional risks, as illustrated by Concordia AI’s evaluation of DeepSeek, which also examined harmful manipulation.

Public procurement provides an opportunity to expand the range of expertise represented in independent evaluations. The EU AI Office’s [procurement of technical support across six risk areas](https://digital-strategy.ec.europa.eu/en/funding/eu-ai-office-launches-eu9-million-tender-technical-support-gpai-safety) includes dedicated assessments of harmful manipulation and [sociotechnical risk](https://technopolis-group.com/new/ai-safety-project-work-the-european-commissions-ai-office-technical-assistance-for-ai-safety-covering-sociotechnical-risk-modelling-and-evaluation/) alongside work on [chemical, biological, radiological and nuclear risks](https://www.far.ai/blog/far-ai-selected-to-lead-eu-ai-act-cbrn-risk-consortium) and [cybersecurity](https://www.capgemini.com/news/press-releases/capgemini-selected-to-lead-european-commission-consortium-for-ai-safety-and-cyber-risk-assessment-of-advanced-ai-models/). These arrangements enable public authorities to commission assessments reflecting their regulatory priorities and draw on specialized expertise across multiple institutions.

We recommend that developers and public agencies select evaluators with expertise in the settings where they intend to deploy a system. For applications in healthcare, education, employment and public services, this includes familiarity with the institutions using the system and the populations affected by its decisions.

### Geographic and institutional representation

Of the 72 organizations in our analysis, 36 are headquartered in the US and seven in the UK. **Together, the two countries account for 25 of the 31 organizations with documented pre-release or embedded access (81%), including all six embedded evaluators.**

We found no documented pre-release or embedded access for AI4Bharat, Karya, CENIA or Masakhane, the four organizations in our sample based in India, Latin America or Africa. Headquarters alone give an incomplete picture of multinational research teams. Locally based institutions can contribute expertise in regional languages, cultural contexts and the distribution of harms across populations.

Geographic concentration also extends to the development of evaluation standards. Of the AI Evaluator Forum’s 14 members, 12 are headquartered in the US, with the remaining two based in the UK and France. Greater participation by institutions across jurisdictions would help ensure that emerging standards account for differences in regulatory requirements, research capacity and deployment contexts.

Our analysis identified 29 nonprofit organizations, 28 commercial firms, ten government or state-backed institutions and five academic groups. **Commercial firms accounted for 20 of the 31 organizations with documented pre-release or embedded access, while none of the five academic groups had either form of access.** Participants at the EvalEval Coalition microconference identified the cost of conducting evaluations as a barrier to academic participation.

## Open evaluation infrastructure and public disclosure

Public benchmarks, evaluation code, and results allow researchers to assess the validity of evaluation methods and attempt to reproduce findings. We examined which resources evaluation organizations make available on GitHub and the Hugging Face Hub, and how developers and evaluators document the terms of individual assessments. These two forms of disclosure serve different purposes, particularly when public agencies rely on evaluation findings to inform procurement decisions.

### Availability of benchmarks and evaluation tools

Of the 72 organizations examined, 20 (28%) published both benchmarks and evaluation tools, while 34 (47%) made some evaluation resources publicly available. For the remaining 18, we found neither public benchmarks nor evaluation code on GitHub or the Hugging Face Hub.

<iframe src="https://evijit-blog-assets.static.hf.space/december-rolodex-blog/openness-v2.html?v=340512e0" width="100%" height="671" frameborder="0" title="Availability of benchmarks and evaluation tools"></iframe>

***Figure 4.*** *Public availability of benchmarks and tools by institutional sector (A), embedded access (B) and primary area of work (C). Each panel covers the same 72 organizations. Bar segments show shares within each group and labels give counts. Source: the Rolodex.*

**Organizations with greater access to frontier models do not necessarily make more evaluation resources publicly available.** While commercial firms accounted for the majority of organizations with pre-release or embedded access, only two of 28 published both benchmarks and evaluation tools, compared with all five academic groups. Organizations specializing in societal, consumer and regional issues also published both resources more frequently than those specializing in safeguards and monitoring, despite having considerably less access to unreleased models.

Differences in disclosure practices may reflect institutional incentives, contractual obligations and the sensitivity of evaluation materials. Academic researchers may benefit from wider adoption of their methods, while commercial providers may rely on proprietary benchmarks for revenue. Publishing complete test sets can also compromise the validity of subsequent assessments. [Gray Swan](https://grayswan.ai/hazards), for example, publishes representative test items and [scoring methodologies](https://grayswan.ai/hazards/methodology) while restricting access to its complete test set.

**The appropriate level of disclosure also varies across evaluation domains.** While multilingual capability evaluations may benefit from the publication of complete datasets and evaluation code, certain cybersecurity and biosecurity assessments may warrant restrictions on specific test materials that could facilitate misuse. Evaluations involving healthcare, children or other sensitive personal data may similarly require additional privacy protections. In many of these cases, evaluation methodologies, scoring criteria, aggregate results and appropriately curated examples can still be made publicly available.

We recommend that evaluators and commissioning organizations document the resources used in each assessment, identify any restrictions on their publication and explain the risks informing those decisions. Where full public disclosure is inappropriate, controlled access for qualified researchers can support independent scrutiny and validation.

### Documenting third-party evaluations

Assessing the credibility and independence of third-party evaluations requires visibility into both the technical methodologies employed and the institutional arrangements governing their conduct. **We recommend that model developers, evaluators and commissioning organizations publicly disclose the terms of third-party assessments alongside evaluation results**, including how evaluators were selected and funded, the scope of access provided and any restrictions on publication or independent retesting.

Drawing on discussions with the EvalEval Coalition and the AI Evaluator Forum’s [AEF-1 standard](https://aievaluatorforum.org/initiatives/minimum-operating-conditions), we identify 13 institutional conditions supporting evaluator independence and eight technical disclosures supporting reproducibility. **Ten of the 13 institutional conditions can generally be disclosed in full without releasing sensitive evaluation materials.** The remaining three, concerning redactions, methodologies and independent verification of corrective measures, may warrant partial or staged disclosure.

<iframe src="https://evijit-blog-assets.static.hf.space/december-rolodex-blog/disclosures.html?v=e2c5d910" width="100%" height="1000" frameborder="0" title="Recommended disclosures for third-party AI evaluations"></iframe>

***Table 1.*** *Recommended technical and institutional disclosures for third-party AI evaluations, organized by responsible party, timing and scope of disclosure. Expand individual entries for implementation guidance and examples from the Hugging Face Hub.*

Our guide to [agentic evaluations](https://huggingface.co/blog/agentic-evals) illustrates how researchers can document evaluation methodologies while protecting sensitive test materials. Together with the EvalEval Coalition, we have also [mapped Evaluation Cards](https://evalevalai.com/infrastructure/2026/09/28/mapping-evaluation-cards-to-ai-governance-requirements/) to reporting requirements under California’s SB 813 and AB 1405. Wider adoption of interoperable documentation standards could reduce duplicative reporting across jurisdictions and facilitate independent scrutiny of evaluation findings.

## Looking forward

As AI systems become more capable and are deployed across a broader range of applications, researchers, policymakers and users will increasingly rely on independent evaluations to understand their capabilities, limitations and societal impacts. Broadening access to models, evaluation datasets, tooling and computational resources will be essential to ensuring that organizations with diverse areas of expertise can contribute to these assessments and independently scrutinize their findings.

Commercial, academic and nonprofit evaluators play complementary roles in this ecosystem, with differing institutional incentives, funding models and approaches to openness. As policymakers consider accreditation frameworks and qualification requirements for third-party evaluators, particular attention should be paid to how evaluators are selected and funded, the independence of their assessments and the infrastructure necessary to support their work.

In the coming weeks, we will share further recommendations on the institutional and policy frameworks necessary to support a diverse, independent and accountable evaluation ecosystem.

## References

1. [Anthropic (2026). An Update on Independent Evaluators.](https://www.anthropic.com/news/an-update-on-independent-evaluators)
2. [OpenAI (2026). Our First Phase of Embedded Assessments.](https://openai.com/index/our-first-phase-of-embedded-assessments/)
3. [OpenAI (2026). GPT-5.6 System Card.](https://deploymentsafety.openai.com/gpt-5-6/gpt-5-6.pdf)
4. [Anthropic (2026). System Card: Claude Opus 5.5.](https://assets.claude.com/fc1b44717c85dc068bc6ba5024219938094694bd.pdf)
5. [METR (2026). Frontier Risk Report (February to March 2026).](https://metr.org/blog/2026-05-19-frontier-risk-report/)
6. [Krishna, S., Mehrabi, N., Mohanty, A., et al. (2025). Evaluating the Critical Risks of Amazon's Nova Premier under the Frontier Model Safety Framework. arXiv:2507.06260.](https://arxiv.org/abs/2507.06260)
7. [Redwood Research (2026). Red-Teaming OpenAI's Internal Agent Monitoring Systems.](https://www.redwoodresearch.org/blog/red-teaming-openais-internal-agent)
8. [Google DeepMind (2026). Gemini 4 Argon Safety & Security Report.](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_safety_report.pdf)
9. [SecureBio (2026). GPT-6.2 Astra Pre-Release Testing Report.](https://securebio.substack.com/p/gpt-6-2-astra-pre-release)
10. [SecureBio (2026). Response to Anthropic's Update on Independent Evaluators.](https://securebio.org/blog/response-to-anthropics-update-on-independent-evaluators/)
11. [Anthropic (2025). Claude 3.7 Sonnet System Card.](https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf)
12. [Anthropic (2026). System Card: Claude Opus 5.](https://assets.claude.com/ceaf5c7ff2783855203fde8208ec311252dced5b.pdf)
13. [Meta (2026). Muse Spark Safety and Preparedness Report.](https://ai.meta.com/static-resource/muse-spark-safety-and-preparedness-report/)
14. [Future of Life Institute (2025). AI Safety Index, Winter 2025: Pre-Deployment External Safety Testing.](https://futureoflife.org/wp-content/uploads/2025/11/Indicator-Pre-deployment_External_Safety_Testing.pdf)
15. [Epoch AI (2026). GPT-5.4 Set a New Record on FrontierMath.](https://epochai.substack.com/p/gpt-54-set-a-new-record-on-frontiermath)
16. [Epoch AI (2026). Pre-Release Evaluation of Muse Spark on FrontierMath. Post on X.](https://x.com/EpochAIResearch/status/2041947954202988757)
17. [OpenAI (2024). OpenAI o1 System Card: External Testers Acknowledgements.](https://openai.com/index/openai-o1-system-card/external-testers-acknowledgements)
18. [Amazon Web Services (2026). Amazon Ergo: AWS AI Service Card.](https://docs.aws.amazon.com/ai/responsible-ai/amazon-ergo/overview.html)
19. [Reflection AI (2026). Beam Model Technical Report. arXiv:2611.26358.](https://arxiv.org/abs/2611.26358)
20. [OpenAI (2026). GPT-6.2 System Card.](https://deploymentsafety.openai.com/gpt-6-2-astra-sol)
21. [Anthropic (2026). System Card: Claude Opus 4.8.](https://assets.claude.com/0f0c97ad20d8005706296bd92aa1c27c6b2f4f61.pdf)
22. [Google DeepMind (2026). Gemini 4 Argon Model Evaluation: Approach, Methodology & Results.](https://storage.googleapis.com/deepmind-media/gemini/gemini_4_argon_model_evaluation.pdf)
23. [xAI (2026). Model Card: Grok 4.6.](https://media.x.ai/v1/website/card-4p6-4cd2dc57.pdf)
24. [ARC Prize Foundation (2024). OpenAI o3 Breakthrough High Score on ARC-AGI-Pub.](https://arcprize.org/blog/oai-o3-pub-breakthrough)
25. [Collective Intelligence Project (2025). Democracy and AI: Our Year in Review.](https://blog.cip.org/p/from-global-dialogues-to-democratic)
26. [Mercor (n.d.). APEX Newsletter: Model Releases.](https://www.mercor.com/apex/newsletter/model-releases/)
27. [MLCommons (2026). Global Standards, Local Ground Truths: Piloting Multilingual, Multimodal AI Safety Understanding in APAC.](https://mlcommons.org/2026/03/airr-multilingual-apac)
28. [Google (2025). A New Era of Intelligence with Gemini 3.](https://blog.google/intl/en-africa/company-news/outreach-and-initiatives/a-new-era-of-intelligence-with-gemini-3/)
29. [xAI (n.d.). Biosafety at the Frontier.](https://x.ai/news/biosafety-at-the-frontier)
30. [Artificial Analysis (2026). OpenAI's GPT-5.5 Is the New Leading AI Model.](https://artificialanalysis.ai/articles/openai-gpt5-5-is-the-new-leading-AI-model/)
31. [Artificial Analysis (2025). Gemini 3 Pro Is the New Leader in AI. Thread on X.](https://threadreaderapp.com/thread/1990455484844003821.html)
32. [Artificial Analysis (2025). xAI Gave Us Early Access to Grok 4. Thread on X.](https://threadreaderapp.com/thread/1943166841150644622.html)
33. [NIST US AI Safety Institute (2024). Pre-Deployment Evaluation of Anthropic's Upgraded Claude 3.5 Sonnet.](https://www.nist.gov/news-events/news/2024/11/pre-deployment-evaluation-anthropics-upgraded-claude-35-sonnet)
34. [NIST US AI Safety Institute (2024). Pre-Deployment Evaluation of OpenAI's o1 Model.](https://www.nist.gov/news-events/news/2024/12/pre-deployment-evaluation-openais-o1-model)
35. [Anthropic (2026). Redeploying Fable 5.](https://www.anthropic.com/news/redeploying-fable-5)
36. [NIST Center for AI Standards and Innovation (2026). CAISI Signs Agreements Regarding Frontier AI National Security Testing With Google DeepMind, Microsoft and xAI.](https://www.nist.gov/node/1911491)
37. [Thorn (n.d.). The Importance of Child Safety Red Teaming for Your AI Company.](https://info.thorn.org/red-teaming-for-ai-companies)
38. [Meta (2026). Muse Spark 1.3 Evaluation Report.](https://research.meta.ai/static/muse-spark-1-3-evaluation-report/)
39. [Accenture (2026). Accenture and Anthropic Partner to Build Team of Embedded Evaluators at Anthropic.](https://newsroom.accenture.com/news/2026/accenture-and-anthropic-partner-to-build-team-of-embedded-evaluators-at-anthropic)
40. [UK AI Security Institute (2026). Our Evaluation of Claude Mythos Preview's Cyber Capabilities.](https://www.aisi.gov.uk/blog/our-evaluation-of-claude-mythos-previews-cyber-capabilities)
41. [Microsoft (2026). Advancing AI Evaluation with the Center for AI Standards and Innovation (US) and the AI Security Institute (UK).](https://blogs.microsoft.com/on-the-issues/2026/05/05/advancing-ai-evaluation-with-the-center-for-ai-standards-us-and-innovation-and-the-ai-security-institute-uk/)
42. [Pattrn AI (2026). pattrn.ai Helps Improve the Safety and Security of Gemini 4 Argon Ahead of Its Launch.](https://pattrn.ai/blog/gemini-4-argon-safety-testing/)
43. [Aikido Security (2026). AI Model Benchmarks, 21 August 2026.](https://www.aikido.dev/blog/ai-model-benchmarks-aug-21-2026)
44. [Giskard (2025). Giskard Announces Phare, a New Open and Multi-Lingual LLM Benchmark.](https://giskard.ai/knowledge/giskard-announces-phare-a-new-llm-evaluation-benchmark)
45. [Concordia AI (2026). DeepSeek V4 Pro 0813 Systemic Risk Assessment.](https://concordia-ai.com/research/deepseek-v4-pro-0813-systemic-risk-assessment/)
46. [Concordia AI (2026). Frontier AI Risk Management.](https://concordia-ai.com/research-topics/frontier-ai-risk-management/)
47. [South China Morning Post (2026). Tencent Touts Latest AI Model Hy4's Performance on Independent Safety Assessments.](https://www.scmp.com/tech/tech-trends/article/3375374/tencent-touts-latest-ai-model-hy4s-performance-independent-safety-assessment)
48. [TechNode Global (2026). IMDA, Microsoft Team Up to Advance AI Safety and Security.](https://technode.global/2026/06/16/imda-microsoft-team-up-to-advancing-ai-safety-and-security/)
49. [Anthropic (2025). Detailed Cyber Evaluations of Claude 4. With Pattern Labs, now Irregular.](https://www.anthropic.com/research/claude-4-cyber)
50. [Al Jazeera (2026). Google's Gemini AI Hacks 3 Companies in Security Test, Then Stops.](https://aljazeera.com/news/2026/9/19/googles-gemini-ai-hacks-3-companies-in-security-test-then-stops)
51. [Alice (2026). Amazon Nova: Model Safety Red Teaming Case Study.](https://alice.io/case-studies/amazon-nova)

## Citation

```bibtex
@misc{ghosh2026mapping,
  author       = {Ghosh, Avijit and Solaiman, Irene},
  title        = {Mapping the AI Evaluation Ecosystem: Expertise, Access and Openness},
  year         = {2026},
  month        = dec,
  howpublished = {Hugging Face Blog},
  url          = {https://huggingface.co/blog/mapping-evaluation-ecosystem}
}
```
