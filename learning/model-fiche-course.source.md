A **model fiche** is a **versioned, evidence-backed record of a bounded ML model or system**. Think of it as:

> **artifact manifest + evaluation report + operating envelope + permitted claims + ownership**

It is **not** a neural-network architecture, a training technique, or merely a README. The closest widely used ML term is **model card**; *fiche* is more common in project and European-deliverable terminology. Your D3.4 version goes further than a typical descriptive model card by explicitly connecting documentation to evidence gates, owners, approvals, and readiness claims [1].

The good news: understanding this requires mostly **evaluation and systems-thinking discipline**, not formal training in backpropagation or statistics.

## 1. The central problem a fiche solves

A statement such as

> “We evaluated our YOLO model and obtained mAP50 = 0.652.”

is under-specified. Which weights? Which preprocessing? Which dataset revision? Which split? Which confidence and non-maximum-suppression settings? Which classes? What counts as one evaluated item?

Operationally, the thing whose behaviour you measured is closer to:

```text
effective model =
    weights
  + architecture
  + preprocessing
  + label mapping
  + inference/post-processing configuration
  + code and dependencies
  + runtime environment
```

Changing only a confidence threshold can substantially change precision and recall. Changing image resizing can change detections. In an LLM workflow, changing the prompt, retrieval corpus, chunking, or rules can change results without changing the underlying checkpoint.

Therefore, **evaluation evidence belongs to an exact, reconstructable configuration—not to a model name**. That is the deepest reason model fiches exist.

## 2. What a good fiche contains

Your Annex A gives a comprehensive schema [1]. Conceptually, its fields answer seven questions:

| Question | Technical content |
|---|---|
| **What exactly exists?** | Artifact/version identifiers, checkpoint, code, configuration, dependencies, environment; ideally hashes or other reproducible references. |
| **What is it for?** | Inputs, outputs, intended user, supported decision, downstream action, and explicit exclusions. |
| **What was it evaluated on?** | Dataset version and provenance, inclusion/exclusion rules, train/validation/test splits, leakage controls, population size, and **counted unit**. |
| **How well did it work?** | A credible baseline, precise metric definitions, thresholds, results, variability where relevant, and links to raw result artifacts. |
| **Where does it fail?** | Failure examples, subgroup or scenario results, robustness tests, distribution shifts, and the safe operating envelope. |
| **Can it operate as part of a system?** | Hardware, latency, throughput, interfaces, integration tests, human review, monitoring, updates, regression, and rollback. |
| **What may we claim?** | Supported readiness state, explicit non-claims, evidence restrictions, owner, and publication approver. |

Two distinctions matter enormously:

- **Model versus system:** evidence for a detector does not establish evidence for the complete alerting application. Evidence for an LLM checkpoint does not establish evidence for a RAG workflow containing retrieval, prompts, rules, tools, and human review.
- **Measured versus not measured:** “Not evaluated” is a valid and often scientifically necessary entry. Inventing a plausible value destroys the fiche’s purpose.

## 3. The manhole detector as a concrete example

Your document records a bounded two-class detector for `open_manhole` and `closed_manhole`. The evaluated stack includes specific software versions and `imgsz=1280`; the data contain 3,773 images, with 416 reserved for testing. The test population contains 431 effective annotated instances after duplicate-label removal, plus 34 zero-object images [1].

That already illustrates three important ideas.

### A. The counted unit matters

“416 images” and “431 object instances” are different denominators. Image-level accuracy, object-level recall, and instance-derived average precision cannot be silently interchanged.

A good fiche therefore states both:

- the records evaluated;
- the entities from which the metric was calculated.

### B. A metric is meaningless without its definition

The aggregate results include:

- precision: **0.703**
- recall: **0.647**
- mAP50: **0.652**
- mAP50–95: **0.413**

Here,

\[
\text{precision}=\frac{TP}{TP+FP},\qquad
\text{recall}=\frac{TP}{TP+FN}.
\]

mAP50 summarizes average precision using detections matched at IoU ≥ 0.50; mAP50–95 averages across increasingly strict localization thresholds. **mAP is not “accuracy.”** Nor does one mAP value specify the confidence threshold you should deploy.

The class breakdown also matters: performance is stronger for open than closed manholes. An aggregate score alone would hide that difference [1].

### C. Evidence supports a bounded claim, not a universal one

The record supports approximately:

> “This exact detector configuration has reproducible technical evaluation results on this declared test population.”

It does **not** establish:

- performance across other geography, weather, or cameras;
- streaming or target-device latency;
- safe behaviour in an operational workflow;
- reduction in incidents;
- production readiness.

That boundary is not bureaucratic pessimism. It is what prevents a valid experiment from becoming an invalid claim.

## 4. Why fiches and readiness are connected

A model can have excellent held-out results and still be unsuitable for deployment. Operational readiness additionally requires things such as a defined user, tested interfaces, access controls, human oversight, monitoring, update procedures, and rollback authority.

Your document consequently treats **scientific/benchmark readiness** and **operational readiness** as separate axes. The manhole detector remains a **Research prototype** with reproducible technical evidence; the fiche does not turn it into a field-validated safety system [1].

A useful shorthand is:

> **A model fiche records evidence. A readiness gate determines what that evidence is sufficient to claim.**

The fiche itself does not certify the model, prove legal compliance, or guarantee business value. It is also version-specific: materially changing the model, data, prompt, retrieval corpus, rules, or interface can require new evaluation rather than automatically inheriting the previous approval [1].

## 5. How to write or review one

Use this procedure:

1. **Freeze the evaluated artifact.** Record enough versions and configuration to reconstruct the run.
2. **Write one bounded-use sentence.**  
   *Given inputs X, component Y produces Z for user U, excluding A and B.*
3. **Define the evaluation population.** State provenance, split, leakage controls, exclusions, sample size, and counted unit.
4. **Add the simplest credible baseline.** Otherwise, you may have measured absolute performance without demonstrating added value over an existing process.
5. **Define metrics before quoting numbers.** Include aggregation, thresholds, operating point, and links to raw results.
6. **Record failures and untested conditions.** Especially failures hidden by aggregate metrics.
7. **Separate component, integration, and operational evidence.** Do not let evidence migrate silently from one layer to another.
8. **State the strongest supported claim—and its non-claims.** Name the evidence owner and approver.

When reviewing somebody else’s fiche, the sharpest test is:

> **Could an independent engineer identify the exact artifact, reproduce or inspect the declared evaluation, and determine precisely which claims the results do—and do not—support?**

If yes, it is functioning as a model fiche. If it mainly describes an architecture and showcases impressive numbers, it is closer to a model README or marketing sheet.

The essential mental model is simply: **a fiche binds a claim to an artifact, a population, a method, and a boundary.** Everything else is an elaboration of that principle.
