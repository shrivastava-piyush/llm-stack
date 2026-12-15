# Deep read: Snell, Lee, Xu, Kumar (2024), "Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters"

arXiv 2408.03314v1, Google DeepMind / UC Berkeley, 6 Aug 2024. 37 pages.

**What was read.** Every page: the main text (pp. 1–16), the references (pp. 16–20) and the appendices A–M (pp. 21–37), including all
29 figures and the worked examples. Numbers marked **(text)** are stated in the paper. Numbers marked **(fig)** were read off a plot by
eye, so they are approximate (± about 1 point). Where the figure print was too small to read reliably, I say so.
Section 10 has notes on our own setup; those are mine, not the paper's.

---

## 1. The question the paper asks

> Given a prompt and a fixed test-time compute budget, what is the most effective way to spend that budget, and how does that
> compare with using a much bigger pretrained model?

The paper treats every test-time method as a change to the model's output distribution, conditioned on the prompt.
There are two independent ways to make that change (§2):

| Axis | Level | What changes | Paper's instance |
|---|---|---|---|
| **Proposal distribution** | input | Extra tokens that the model conditions on | A fine-tuned *revision model* sees its own earlier attempts |
| **Verifier** | output | Candidates are sampled, then scored or selected afterwards | A *process reward model* (PRM) drives best-of-N or a tree search |

The authors compare this to MCMC: a simple proposal plus a score function. The two axes are studied **separately**.
§8 admits that the paper never combines PRM tree search with revisions.

### Formal objective (Eq. 1)

θ\*(q, N) = argmax over θ of E[ 1{ y = y\*(q) } ], where y is drawn from Target(θ, N, q).

- θ are the hyperparameters of the test-time strategy, for example the sequential-to-parallel ratio or the beam width.
- N is the compute budget. q is the prompt. y\*(q) is the **ground-truth answer**.

The optimum is defined per prompt and **requires knowing the correct answer**, so it cannot be computed at deployment time. All the
practical content of the paper lies in how to approximate it.

## 2. The approximation: difficulty as a sufficient statistic (§3.2, App. C)

The paper assumes that one scalar, *question difficulty*, decides the best strategy. It then chooses θ per **difficulty bin**
rather than per prompt.

**Oracle difficulty**
- For each test question, take 2048 samples from the base model and estimate pass@1 with the ground-truth checker. **(text)**
- Split the questions into 5 quantile bins; bin 1 is the easiest and bin 5 the hardest.
- These bins depend on the model. They predicted the value of test-time compute **better than MATH's hand-labelled levels 1–5**. (text)

**Predicted difficulty**
- Same 2048 samples and the same binning, but the ground-truth check is replaced by the **average final-answer score from the PRM**. (text)
- This needs no labels, but it is "extremely costly" (App. C).

**Strategy selection.** The strategy is chosen with **2-fold cross-validation inside each bin of the test set**. The best θ is picked on one
half and scored on the other, and the two halves are averaged.

**What this section quietly assumes**
1. **The cost of measuring difficulty is left out of every compute comparison.** The paper says so twice: "our experiments do not account
   for this cost largely for simplicity" (§3.2), and App. C says the same.
   - The difficulty estimate uses 2048 samples per question. The largest budget studied is 256.
   - So the headline "4× less compute" excludes a step that costs **8× more than the largest budget it is compared against**.
   - The paper presents this as a result about what is possible, not as a deployable method. Any system that copies it has to pay for
     difficulty estimation somehow.
2. **The paper names this as the explore/exploit problem.** Quote: "akin to the exploration-exploitation tradeoff in RL: in actual
   deployment conditions, we must balance the compute spent in assessing difficulty vs applying the most compute-optimal approach." It
   leaves the problem open (§8: "dynamically switching between assessing difficulty and attempting to solve a question").
   - **This is the exact question the owner asked, and the paper does not answer it.**
3. **The strategy is tuned on labelled data from the same distribution.** The selection step needs correctness labels on questions like
   the test questions.
4. **Sample sizes are small.** 500 test questions make 5 bins of 100, and each fold holds 50.
   - At p = 0.5 and n = 100, the standard error of a bin's accuracy is √(0.25/100) = **5 points** (computed).
   - Inside one fold, a single question moves accuracy by **2 points**.
   - The per-bin bar charts (Fig 3 right, Fig 7 right) have no error bars, and many of the bar-to-bar differences there are smaller than 5
     points.
   - Only Figs 6 (right), 13, 14 and 15 show shaded bands.

## 3. Setup (§4)

- **Data.** MATH, using the Lightman et al. split: 12k train and 500 test questions. **(text)** Answers are final values checked by
  Lightman's grading function (App. G). **Every method below assumes a checkable final answer that can be put into equivalence classes.**
- **Model.** PaLM 2-S\* ("Codey"). The authors chose it because it scores above zero on MATH and is not saturated. It is one model from
  one family.
- **Prompt.** 4-shot, with correct step-by-step solutions from PRM800k phase 1 (GPT-4 generated), steps separated by newlines (App. G).
- **Capability fine-tuning is required.** Footnote 1 says off-the-shelf models, even strong proprietary ones, cannot verify or revise
  well. The authors fine-tune for both and expect future models to be pretrained for these abilities.

## 4. Verifier axis

### 4.1 Training the PRM (§5.1, App. D)

**Human labels failed.**
- A PRM trained on PRM800k was **easy to exploit with plain best-of-N**.
- The authors blame distribution shift: those labels were written for GPT-4 outputs, not for PaLM 2 outputs.
- Lesson: a verifier only works on the distribution of the policy it was trained on. App. J shows the same effect again.

**Their approach: labels without humans, in the style of Math-Shepherd.**
- From each step, run Monte Carlo rollouts with the base policy. The PRM learns the *value* of that step: the reward-to-go under that
  policy.
- So the PRM does not judge "is this step correct". It judges "how likely is this policy to finish correctly from here".
  - These two are different things.
  - A correct step that this policy usually fails to build on will get a low score.

**Training details.**
- Binary cross-entropy on soft labels.
- AdamW: lr 3e-5, batch 128, dropout 0.05, betas (0.9, 0.95).
- Early stopping on a 10 % validation split.
- 16 samples per question and 16 rollouts per step.
- Samples without a parseable final answer are dropped; keeping them hurt.

### 4.2 Aggregation (§5.1, App. E, F)

- **Per step.** Using the score of the **last step** beat min and product (Fig 13). Prior work found min to be best. The authors attribute
  the difference to soft MC labels versus binary human labels.
- **Last step ≈ ORM, yet PRM > ORM.**
  - Fig 14, at 2^11 samples (fig): PRM ≈ 40 %, ORM ≈ 35 %, majority vote ≈ 30 %.
  - The authors conclude that per-step training mainly acts as **representation learning**, not as a tool used at inference time.
  - This is a hypothesis they did not test.
- **Across answers: "best-of-N weighted".** Add up the verifier scores of all samples that reach the same final answer and pick the answer
  with the largest total. This blends majority voting with verifier confidence. **It needs answers that can be grouped into equivalence
  classes.**

### 4.3 The three search methods (§5.2, Fig 2)

1. **Best-of-N weighted.** Draw N full samples independently, then aggregate as above.
2. **Beam search**, similar to BFS-V:
   - draw N candidates for step 1 and score them with the PRM;
   - keep the top N/M;
   - expand each into M next-step candidates, giving N again;
   - repeat until the solution ends or 40 rounds pass;
   - aggregate the final N with best-of-N weighted.
3. **Lookahead search.**
   - Inside beam search, score each step by rolling **k further steps at temperature 0** and using the PRM score at the end of the
     rollout. k = 0 is plain beam search.
   - The authors call it **MCTS with the random exploration removed**: "less useful at test-time when we want to exploit rather than
     explore". The PRM is frozen, so no value function is being learned.
   - This is the **only deterministic component** in the paper.

**Cost accounting.**
- One "generation" is one sampled answer. Beam search costs N. Lookahead costs **N × (k+1)**.
- This is a count of samples, not of tokens or FLOPs:
  - a beam step is shorter than a full answer;
  - a lookahead rollout stops early when the solution ends.
- So the x-axes are only roughly comparable across methods.

### 4.4 Results (§5.3, Figs 3–4, 12, 24–29)

**Sweep** (max budget 256): beam width √N; beam width 4; lookahead k = 3 on both; lookahead k = 1 on width √N.

**Overall (Fig 3 left)**
- At small budgets, beam search is clearly better than best-of-N.
- The gain shrinks as the budget grows, and at high budgets beam search often falls **below** best-of-N.
- Lookahead is the worst at equal budget.

**Why the gain fades: the verifier gets exploited.**
- The strongest optimiser, lookahead, does the worst because it pushes hardest against the PRM's mistakes.
- Example of repetitive filler (Fig 29): the solution reaches the right answer (40), then repeats "And we're done! And that is our final
  answer" with step scores of 0.90–0.98.
- Search also finds **solutions only 1–2 steps long** that the PRM likes.
- This is Goodhart's law, shown on a learned verifier.

**By difficulty (Fig 3 right; bars for budgets 4, 16, 64, 256)**

| Bin | Beam search vs best-of-N |
|---|---|
| 1–2 (easy) | Beam search **gets worse as the budget grows** (over-optimisation): the verifier is mostly right, so more search only amplifies its quirks |
| 3–4 (medium/hard) | Beam search wins consistently, because the base model rarely samples a correct answer without guidance |
| 5 (hardest) | No method makes real progress; bar heights are about 0–2 % (fig) |

**Compute-optimal search (Fig 4)**
- Choosing the best search setting per bin and per budget *nearly* matches PRM best-of-N **with up to 4× less compute: 16 vs 64
  generations**. (text)
- Oracle and predicted bins mostly overlap.
  - At high budgets, the predicted bins lose some of the gain.
  - The oracle bins keep improving.
  - The predicted-bin curve uses the PRM, so its cost is the 2048-sample estimate that is not counted.
- At 2^8 (fig): oracle compute-optimal ≈ 40 %, PRM best-of-N weighted ≈ 38 %, ORM best-of-N ≈ 34–35 %, majority ≈ 29 %. All start at
  about 10.5 % with one sample.

So at the top budget, the gain of compute-optimal over best-of-N is about **2 points on 500 questions**, which is within noise. The "4×"
claim comes from **the low-budget region** of the curve.

## 5. Proposal axis: revisions (§6, App. H–K)

### 5.1 Building a revision model

**Goal.** Train on trajectories of *wrong answers followed by a right answer*, where the right answer is **correlated** with the wrong
ones. The model should learn to fix the specific mistake, not ignore its context and start over.

**Data**
- Sample 64 answers per question **in parallel at higher temperature**.
- Build multi-turn trajectories afterwards from those independent samples. True on-policy multi-turn rollouts, as in Qu et al. (RISE),
  cost too much.
- For each correct answer:
  - draw k uniformly from 0–4 (fewer if not enough wrong answers exist);
  - the **wrong answer closest by character edit distance** to the correct one becomes the last item in context;
  - the others are random.
- The paper admits edit distance is a crude measure of correlation.

**Training (App. H)**
- AdamW: lr 1e-5, batch 128, dropout 0, betas (0.9, 0.95).
- **Validation loss is a poor early-stopping signal.** The best revision checkpoint comes *after* validation loss starts to rise.
- Reason: the validation data is off-policy, since the model produced it before fine-tuning.

**Inference**
- Chains run longer than 4 by keeping only the last 4 attempts in context.

### 5.2 What happens when you revise

**Gains**
- Pass@1 rises with each revision, from about 18 % at step 0 to about 24 % by step ~30 (fig, Fig 6 left).
- It keeps improving **past the 4 steps it was trained on**.

**Regressions**
- **About 38 % of correct answers get turned into wrong ones** on the next revision. (text)
- The model was only ever trained with *wrong* answers in context, so at test time it treats a correct answer as one to fix.
- So "take the last revision" is wrong. You need **selection across the chain**: majority vote or a verifier.

**Selecting the answer (App. I)**
- With a verifier, selection is hierarchical: best-of-N weighted inside each chain, then again across chains.
- With majority vote, hierarchical selection broke at small sizes, so they used one flat majority over all answers.

**The verifier must match the policy (App. J)**
- The PRM trained on base-model outputs did worse on revision-model outputs.
- So they trained a separate ORM with **the previous revisions in context** (Fig 15).
  - History helps a little.
  - Without history, sequential still beats parallel, so the gain is not just extra context for the verifier.

**Sequential vs parallel (Fig 6 right, at 2^6 generations, fig)**

| | Sequential | Parallel |
|---|---|---|
| Best-of-N weighted | ≈ 41.5 % | ≈ 39.5 % |
| Majority | ≈ 37.5 % | ≈ 35 % |

Sequential wins narrowly, and the shaded bands are about ±1 point.

### 5.3 The two modes complement each other

- **Parallel sampling = global search.** It tries different high-level approaches.
- **Sequential revision = local refinement.** It repairs an answer that is already close.

**Ratio sweep (Fig 7 left)**
- At every budget there is an ideal sequential-to-parallel ratio.
- At high budgets the best ratio is a balance, not either extreme.

**Ratio by difficulty, budget 128 (Fig 7 right)**
- **Easy bins: all-sequential is best.**
- Bins 3–4: the best ratio lies in between.
- Bin 5: still close to zero.
- Majority selection gives the same pattern (App. B, Fig 10).

**Compute-optimal revisions (Fig 8)**
- Beat parallel best-of-N **with up to 4× less compute: 64 vs 256**. (text)
- Parallel levels off at high budgets, while compute-optimal keeps rising.
- At 2^8 (fig): oracle ≈ 44 % vs parallel ≈ 40 %.

### 5.4 A negative result that is easy to miss (App. K)

- They pushed the revision model further with ReST^EM, a simple RL method: 64 trajectories, each at most 5 long, stopping at the first
  correct answer.
- With this model, more sequential revisions made results **clearly worse** (Fig 16).
- Their explanation: on-policy RL data **amplifies spurious correlations** in revision data.
- So "more optimisation of the reviser" can break revision altogether.

## 6. Trading pretraining compute for test-time compute (§7, Fig 1 right, Fig 9)

**FLOPs model**
- Pretraining: X = 6·N·D_pretrain. Inference: Y = 2·N·D_inference.
- Making the model M× larger raises total cost to M(X+Y), keeping the data fixed (LLaMA-style).

**Matching the budget.** To spend the same total FLOPs, the small model's inference budget is multiplied by:

> M + 3·(D_pretrain / D_inference)·(M − 1).

**Ratio R = D_inference / D_pretrain.**
- R ≪ 1: self-improvement pipelines, where inference load is small.
- R ≫ 1: production serving.
- Values tested: **0.16, 0.79 and 22**. The larger model is **~14×** the size.

**Result (Fig 9)**
- Stars mark the larger model's greedy pass@1. A star below the test-time curve means test-time compute won.
- Easy and medium bins, or low R: **test-time compute wins**.
- Hard bins (4–5), or high R: **the larger model wins**.

Relative gains from Fig 1 (right). Bar labels were read; the small print is marked "≈":

| | R ≪ 1 | R ≈ 1 | R ≫ 1 |
|---|---|---|---|
| Revisions, easy | +21.6 % | +16.7 % | +5.4 % |
| Revisions, medium | +27.8 % | +3.5 % | ≈ −24 % |
| Revisions, hard | +11.8 % | −11.9 % | ≈ −37 % |
| PRM search, easy | +19.1 % | +2.2 % | +2.0 % |
| PRM search, medium | ≈ −4 % | ≈ −35 % | ≈ −31 % |
| PRM search, hard | 0.0 % | ≈ −31 % | ≈ −53 % |

**Paper's conclusion.** Test-time compute and pretraining compute are **not interchangeable 1-to-1**. On questions beyond the base model's
ability, more test-time compute does not substitute for a bigger model.

**Caveats inside this section**
1. **2ND ignores attention cost.** That cost grows with context, and revision chains carry four previous answers.
2. **FLOPs are not latency.** Parallel samples batch well. Sequential revisions are bound by latency.
3. **The 14× model is a different pretraining run.** Its greedy pass@1 is compared with no test-time compute at all.

## 7. Limitations, as the authors state them (§8)

- Verifier search and revisions were never combined with tree search, and critique-and-revise was not tested.
- Gains on hard problems are small across the board.
- Estimating difficulty costs a lot. Future work: predict difficulty directly, or interleave assessing difficulty with solving.
- Distilling test-time outputs back into the model was not tested.

## 8. Limitations the authors do not stress (my reading)

1. **One benchmark and one model family**, with fine-tuned verifier and reviser. Whether the results transfer is argued, not shown.
2. **Answers must be checkable and groupable.** Best-of-N weighted, majority vote and the difficulty bins all need short, checkable final
   answers. Open-ended text has no equivalence classes.
3. **Everything depends on sampling diversity at temperature > 0.**
   - Parallel samples and beam candidates need it.
   - So does the revision training data (64 samples at high temperature).
4. **Budgets count samples, not tokens.**
   - A revision prompt carries up to 4 earlier answers, so with no prefix caching its prefill cost is several times that of a parallel
     sample.
   - The x-axis treats them as equal.
5. **No confidence intervals on per-bin results** (see §2, point 4).
6. **The paper predates trained reasoning models.**
   - Thinking tokens (refs 12 and 51) appear only in related work.
   - Today's open models, including ours, ship with trained step-by-step reasoning. That is the "future models pretrained for such
     capabilities" that footnote 1 expects.
   - A long internal reasoning trace already blends sequential revision with self-verification. The paper does not measure this.

## 9. What the paper establishes, compressed

1. The best way to spend extra test-time compute **depends on how hard the problem is for this particular model**. One fixed strategy is
   always wrong for some problems.
2. **Easy for the model:** local refinement (sequential) is best. Heavy search against a learned verifier **hurts**.
3. **Medium:** broad exploration (parallel or beam) helps, ideally mixed with refinement.
4. **Beyond the model's ability:** no test-time method helps much. A stronger model is the only lever.
5. **Optimising harder against an imperfect verifier finds its holes.** The verifier must match the distribution it is scoring.
6. **A model that revises its own answers flips about 38 % of correct answers to wrong.** Without selection across attempts, revision
   loses accuracy.
7. **Choosing a strategy requires a difficulty estimate.** That estimate has a cost the paper does not pay, and deciding when to pay it
   is an **open problem**, which the paper itself calls explore vs exploit.

## 10. Mapping to this stack

Our constraints:
- deterministic only;
- one RTX 3090 with 2 slots;
- agentic multi-step tool use;
- mostly open-ended answers;
- Claude as the "larger model", behind a call budget.

### 10.1 Determinism changes the mechanics

**Measured 2026-12-15.** Three identical temperature-0 requests to the GPU server (thinking off, 300 tokens, one request at a time) gave
**byte-identical replies**: same SHA-1, same length.

Not yet tested: whether replies stay identical while the other slot is busy, since batch composition can change GPU numerics.

| Paper mechanism | Under determinism |
|---|---|
| Parallel best-of-N from one prompt | **Does not exist**: N identical copies. Diversity has to come from **different inputs**: different stated approaches, data sources or decompositions, written explicitly. That is diversity by design, not by chance |
| Beam search over sampled steps | Same problem. Candidates must come from different prompts, not from sampling |
| Lookahead at temperature 0 | **Carries over directly.** It is the paper's own deterministic piece, but it did worst per unit of compute |
| Sequential revision | With identical context, greedy decoding repeats the same answer. **A revision only changes something if new information enters the context**: a tool error, a failed check, a verifier finding, owner pushback. The paper's reviser saw only its own earlier attempts and relied on sampling; ours cannot |
| Majority / weighted vote | Needs several *different* attempts with answers that can be grouped. Only numeric results from code qualify |

### 10.2 Our "difficulty" is currently the hand-labelled kind the paper beat

- Today's routing uses regexes over the prompt: ANALYSIS, RETRY, ADMITTED.
- That is the equivalent of MATH's hand-labelled levels. The paper found that **model-specific** difficulty predicts better.
- The model-specific labels we can afford come from real outcomes we already record or could record:
  - **Gate result** (verify.py pass or fail): a provenance label, not a correctness label.
  - **Owner pushback** on an answer: a real negative label, but sparse and delayed.
  - **Claude takeover result:** did Claude succeed where the GPU failed?
  - **Tool-run failures** inside the transcript.
- The paper's own suggestion that the first attempt can double as the difficulty probe fits us: one local attempt plus checks yields both
  a candidate answer and a difficulty signal.

**Statistical honesty.**
- The paper needed about 100 questions per bin to get ±5-point estimates.
- We have about 129 local calls in total, spread over very different task types.
- **We cannot have data-driven difficulty bins for a long time.** Until then, any policy is a prior and should be labelled as one, while
  outcome labels are logged from day one.

### 10.3 Our verifier is a different kind of object

- verify.py is a **rule-based provenance check**: every number must trace to tool output. It is not a learned value function, so it
  has no training distribution to drift from.
- **It can still be exploited, in the paper's sense.**
  - A model retried until the gate passes will find outputs that pass the rule without being correct, for example by printing a number
    in Python and then quoting it.
  - The paper's lesson: **few retries, and harden the verifier before increasing search pressure.** The pending lineage check (numbers
    must come from code that read the data files) is that hardening.
- **For computed results we can do better than any PRM.**
  - Deterministic code on frozen data gives the same output every time, so re-running it is an exact check *of the computation*.
  - The remaining uncertainty is whether the code does what was asked. That is what a second, independent model has to judge.

### 10.4 Claude is the "larger model", but the currency is different

- The paper prices everything in FLOPs. Our real currencies are:
  - **Claude calls**: about 6 per 5 h and 20 per day (estimate);
  - wall-clock time;
  - GPU-slot occupancy, since 1 of 2 slots is reserved for chat.
- The local marginal cost is only electricity.
- §7 carries over in spirit: **on tasks beyond the local model's ability, extra local steps are wasted.** Escalate early.
  - Bin 5 in the paper ≈ a task class where the GPU has repeatedly failed the checks or been pushed back on.
- §7 does **not** carry over in numbers: none of the FLOPs ratios or R values apply.

### 10.5 What this means for the explore/exploit "chain of hooks"

A fixed knob (20 steps, 1 retry) is the "one strategy for all prompts" that this paper shows is wrong. The design that follows from the
paper has four parts:

1. **State.** Per task class, keep outcome counts from the labels in §10.2, with sample sizes, so that thin evidence is visible as
   thin.
2. **Probe = attempt.** The first local attempt runs with checks and yields both an answer and a difficulty signal. No separate,
   unpaid difficulty step.
3. **Policy by signal, not by regex:**
   - passes checks → stop (exploit);
   - fails with a specific, fixable error → **sequential revision with that error in context** (local refinement);
   - fails with no clear fix → **a structurally different approach**, given explicitly (deterministic "parallel");
   - task class with a record of failure, or owner pushback → **escalate to Claude at once** (the "bigger model" rule).
4. **Selection across attempts, never "last answer wins".** This is the 38 % flip lesson.

What the paper does not supply, and what therefore has to be designed and measured here rather than copied:
- how much a probe may cost;
- how to group open-ended answers;
- how to label correctness for research-style outputs.

---

### Appendix: figure and number index

| Item | Value | Source |
|---|---|---|
| Difficulty-estimate samples | 2048 per question | text §3.2 |
| Max search budget studied | 256 | text §5.3 |
| Beam rounds cap | 40 | text §5.2 |
| PRM data | 16 samples/question, 16 rollouts/step | App. D |
| PRM optimiser | AdamW lr 3e-5, bs 128, dropout 0.05 | App. D |
| Reviser optimiser | AdamW lr 1e-5, bs 128, dropout 0 | App. H |
| Reviser data | 64 parallel samples, 0–4 wrong in context | §6.1, App. H |
| Correct→wrong flip rate | ≈ 38 % | text §6.1 |
| Efficiency claim, search | 16 vs 64 generations | text, Fig 4 |
| Efficiency claim, revisions | 64 vs 256 | text, Fig 8 |
| Larger model | ~14× params | text §7 |
| R values | 0.16, 0.79, 22 | text §7 |
| Test set | 500 (12k train) | text §4 |
| Per-bin SE at p = 0.5 | 5 points | computed |
