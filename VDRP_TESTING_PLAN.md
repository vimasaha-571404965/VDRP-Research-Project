# VDRP: Testing and Experiment Plan for the Research Paper

Companion to `VDRP_BUILD_SPEC.md`. Target: a Scopus-indexed venue.
All result tables are blank on purpose. Fill them only with measured values.

---

## Part A: Software testing (before any experiment)

| Test | Pass condition |
|---|---|
| Parser | Text and tables recovered with page numbers |
| Evidence check | A made-up quote is downgraded to `UNCERTAIN` |
| Conflict rule | Two different values give `CONFLICTING` |
| Verdict rules | R1 to R7 each produce the expected verdict |
| Tolerance edges | Difference of exactly 2.0 passes; 2.01 fails |
| Claim hiding | Claimed value is absent from code and repair prompts |
| Sandbox | Network blocked, infinite loop killed, no host access |
| Static checks | File, network and `subprocess` code is rejected |
| Audit rules | A1 to A7 each have one buggy and one clean example |
| Gateway | Cache, budget stop and HTTP 429 handling work |

---

## Part B: Research design

### B1. Research questions

- **RQ1:** Does VDRP give more valid reproductions than direct LLM prompting?
- **RQ2:** How accurately does it detect missing information?
- **RQ3:** How well do its rules detect silent methodology errors?
- **RQ4:** Which components matter?
- **RQ5:** How many tokens does it use compared with the baselines? (your main project goal)
- **RQ6:** Do its explanations help people judge a result faster or more correctly?

### B2. Paper set

- **5 development papers:** for building and tuning. Never report them.
- **30 evaluation papers:** chosen and frozen before the first evaluation run. This is a practical target, not a venue rule.

**Include:** English ML classification paper; public tabular or text dataset; at least one numeric metric; trainable on a laptop CPU.

**Exclude:** private data, GPU-only models, surveys, papers used in development.

- Record the search query, database, date and every rejected paper with its reason.
- Mix venues and model types. Do not keep only well-written papers.

**`experiments/papers.csv` columns:**
`paper_id, title, year, venue, doi_or_url, dataset, dataset_source, model_type, metric, claimed_value, split_reported, seed_reported, notes`

### B3. Ground truth (manual)

- Two annotators label each evaluation paper independently, without seeing VDRP output.
- Label the claim, dataset, model, and these six items as reported or missing:
  1. Random seed
  2. Split or cross-validation protocol
  3. Preprocessing steps
  4. Hyperparameters
  5. Dataset link or exact source
  6. Metric name and averaging
- Write a one-page labelling guide first and try it on the development papers.
- Compute **Cohen's kappa** before discussing disagreements. Aim for at least 0.6.
- Then resolve disagreements (a third person or your guide) and freeze the file.

### B4. Fairness rules

- Same model ID, temperature, token cap, sandbox and dataset files for all systems.
- Mask claimed values in the text given to every code writer, baselines included.
- Provider fallback **off**.
- Unattended mode for the main comparison (no human help).
- Run each system **3 times** per paper. The cache key must include the repetition number.
- Run all systems in the same short period, and record dates. Free models change or get retired.
- Check your rate limits first and split the runs over several days.

---

## Part C: Experiments

### E1. Baseline comparison (RQ1)

| System | Description |
|---|---|
| Baseline 1 | One prompt asks for a full training script. Run once, no repair. |
| Baseline 2 | Same as Baseline 1, plus up to 2 repairs from the error message. |
| VDRP | Full pipeline. |

Baseline 2 is important: without it, VDRP's gain could come only from retrying.

**Measure:**
- Execution success rate
- Within-tolerance rate (at 1, 2 and 5 points)
- **Valid match rate:** within tolerance *and* a manual check finds no leakage or wrong protocol
- Tokens, run time, human minutes

| System | Executed | Within 2 pts | Valid match | Mean tokens |
|---|---|---|---|---|
| Baseline 1 | | | | |
| Baseline 2 | | | | |
| VDRP | | | | |

### E2. Missing information detection (RQ2)

- Compare VDRP's `MISSING` labels with the adjudicated labels for 30 papers × 6 items.
- Report precision, recall and F1 per item, and overall.
- Also report human-to-human agreement from B3.

| Item | Precision | Recall | F1 |
|---|---|---|---|
| Seed | | | |
| Split | | | |
| Preprocessing | | | |
| Hyperparameters | | | |
| Dataset source | | | |
| Metric | | | |

### E3. Silent error detection (RQ3)

1. Write and hand-check at least 15 correct reference scripts (manual).
2. Create copies with **one** planted error each, wherever it applies:

| Mutation | Rule |
|---|---|
| Scaler or imputer fitted before the split | A1 |
| Scored on training data | A2 |
| Wrong test size | A3 |
| Feature selection or oversampling before the split | A4 |
| Wrong F1 averaging | A5 |
| Target leaked into features | A6 |

3. Add correct variants written in a different style, to test for false alarms.
4. Write some mutants inside functions or loops, and ask a classmate to write some without seeing the rules.
5. **Freeze the auditor before running this experiment.**
6. Compare three reviewers: rules only, LLM review only, rules + LLM.

| Reviewer | Recall | Precision | False alarms on clean scripts | Tokens |
|---|---|---|---|---|
| Rules | | | | |
| LLM | | | | |
| Rules + LLM | | | | |

Also report how much each error changed the score. Errors that barely change it show why number matching alone is not enough.

Rules + LLM is for this experiment only. The LLM's opinion never decides a verdict in the product.

### E4. Ablation (RQ4)

Change one switch at a time.

| Variant | Switch | Watch |
|---|---|---|
| Full VDRP | defaults | all metrics |
| No evidence check | `evidence_check: false` | wrong values accepted |
| No completeness gate | `completeness_gate: false` | unfair runs, wasted tokens |
| No repair | `repair_attempts: 0` | execution success |
| No audit | `audit_enabled: false` | invalid matches |
| No section selection | `section_selection: false` | tokens, extraction errors |
| Mismatch repair on | `repair_on_mismatch: true` | do matches rise while valid matches do not? |

Do not assume every component will help. Report what you measure.

### E5. Token efficiency (RQ5)

- Report input and output tokens per paper and per stage, using the API's own counts.
- Compare VDRP, Baseline 1, Baseline 2 and full-PDF prompting.
- Report **tokens per valid match** (total tokens ÷ number of valid matches).
- Show cached and uncached totals separately; research results use uncached.

### E6. Small user study (RQ6, human-centered part)

- 8 to 12 participants who know basic ML. Ask your guide about ethics approval first, and collect consent.
- Each participant judges results for some papers with (a) raw code and logs, and others with (b) the VDRP report.
- Rotate the order and the papers between participants.
- Include some cases where the verdict is wrong or misleading, to see whether people trust it blindly.
- Measure judgment accuracy, time, a 1 to 5 confidence rating, and the System Usability Scale.
- Present it as an exploratory study because the sample is small.

### E7. Optional: model type comparison

- Group results by classical ML, ensemble and text models. With small groups, show counts and draw no strong conclusions.

---

## Part D: Statistics

- Proportions: show counts and 95% Wilson intervals, for example `k/30`.
- Paired success/failure (VDRP against Baseline 2): exact McNemar test, using the majority of 3 runs.
- Tokens and time: median, range, Wilcoxon signed-rank test.
- Agreement: Cohen's kappa.
- Name the primary comparison in advance: **valid match rate, VDRP against Baseline 2**.
- A non-significant result is still a result. Report it.

---

## Part E: What is manual and what is automatic

| Task | Who |
|---|---|
| Paper selection, annotation, adjudication | You and a second annotator |
| Reference scripts and mutation checking | You |
| Manual validity check of matches | Two people, without knowing which system made the code where possible |
| Running systems, logging tokens, exporting CSV | Experiment runner |
| Metrics and statistics | `experiments/analyze.py` |
| User study | You, with participants |

### What the coding agent must implement for experiments

- `experiment --name e1|e3|e4|e5`
- Baseline 1, Baseline 2 and full-PDF runners using the same gateway and sandbox
- Repetition number, resume after rate limits, no fallback
- CSV export with: paper_id, system, repetition, executed, mean_metric, difference, verdict, tokens_in, tokens_out, seconds, model_id, date
- `analyze.py` producing the tables above

---

## Part F: Writing the research paper

### F1. Working title

*VDRP: A Token-Efficient, Human-in-the-Loop Agent for Rule-Based Verification of ML Paper Reproductions*

Keep "token-efficient" only if E5 supports it.

### F2. Related work (read each paper yourself before citing)

| Work | What it does | Possible difference for VDRP |
|---|---|---|
| PaperCoder / Paper2Code (Seo et al., ICLR 2026, arXiv 2504.17192) | Multi-stage paper-to-repository generation | Claim-level rule verdict, low token budget |
| RePro (arXiv 2508.16671) | Paper "fingerprints" for reflective code revision | Deterministic metric and audit rules |
| AutoReproduce (ACL 2026, arXiv 2505.20662) | Paper lineage plus unit tests for executability | Flags gaps to the user instead of mainly inferring them |
| PaperBench (arXiv 2504.01848) | Benchmark for replicating AI research | A tool, not a benchmark |
| CORE-Bench (arXiv 2409.11363) | Reproducibility with authors' code available | Starts from the paper only |
| RECLAIM (arXiv 2609.28850) | Benchmark of agents reproducing paper claims | Human-centered verification on small tasks |
| ReproBoundary (arXiv 2612.03381) | Benchmark of coding agents on reproduction tasks | Same as above |

- **Safe claim:** VDRP *combines* evidence-checked extraction, rule-based verdicts, leakage audit and human review within a small token budget.
- **Unsafe claims:** "first", "no existing tool executes code", "proves a paper correct", "works on any ML paper".
- Search again just before submission; this area moves quickly.

### F3. Outline

1. Abstract
2. Introduction and contributions
3. Related work
4. Method: pipeline, evidence tags, rules, human interaction
5. Implementation
6. Experimental setup
7. Results (E1 to E6)
8. Discussion and failure analysis
9. Threats to validity
10. Conclusion and future work

### F4. Threats to validity

- Small, hand-picked paper set.
- CPU-friendly classification only.
- One or two LLMs, which change over time.
- A model may already know famous papers or datasets; prefer including recent, less-known papers.
- You built both the system and the planted errors.
- Tolerance choice affects verdicts.
- A match can happen by chance; a mismatch can come from library differences.

### F5. Before submitting

- Check the venue in the official Scopus source list, not only on its website. Avoid venues that promise very fast acceptance for a fee.
- Release code, prompts, paper list, labels and logs (without API keys or copyrighted PDFs).
- State how AI tools were used, as the venue requires.
