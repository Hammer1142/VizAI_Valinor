# Phase II — Generative AI Interaction Log

Model: Claude Opus 5.5, Reasoning set to Medium
All prompts were presented in german and for this document translated to english!

## Our approach

We first present a task description, findings and scripts from Phase 1 to the model to give it context. Then we let the LLM "loose". Meaning we just explained the scope, what we wanted to investigate and didn't retrict it to certain visualization types and in which we to approach our investigations.

**Initial Prompt:** <!-- prettier-ignore -->*I'm working on an assignment for my “AI and Visualization” course. The assignment description is in “Assignment_Description.md.” Our team has chosen a task involving YOLO detections from drone images. A detailed description is in “selected_task.md.” In Results/Phase1/\*, you’ll find the YOLO detections from Phase 1 as CSV files. These come from /Phase1/no_ai.py, among other sources. In /Presentations, you’ll find Valinor_Phase1_Midpoint.pdf, which summarizes our results from Phase 1 for both the No_AI and AI teams. Be sure to familiarize yourself with these files, as well as the other files in the repo, to get a sense of the problem statements, our model selection, the scope of the investigation, and the results from Phase 1. Your goal will continue to be to support us on the AI team during Phase 2. Please provide me with a summary of your understanding so that I can make sure you’ve understood everything correctly.*

## Key interactions with Generative AI

### Check existing code

**Prompt:** _still in initial prompt_
We let the LLM check the existing code. It pointed out certain differences between the AI and non-AI pair in phase 1, which had no effect on the results but would be needed to be kept in mind for the upcoming phase.

### Plan upcoming approaches

**Prompt:** _On the one hand, I’d like to take a closer look at GradCam, but also at the activation maps. In Phase 1, we found that objects smaller than 8 pixels are detected with the same low frequency in both image sizes, right? I’m curious whether these objects aren’t detected by the model at all—meaning no activations occur there—or whether the activations are simply too weak. Are there any other aspects you’d recommend I look into? I also find fine-tuning very interesting, but I’d like to save that for later. To improve our analysis, I’d also like to show specific examples from the data where “occlusion” led to an incorrect prediction. But let’s first plan exactly what we want to look at; we can decide on fine-tuning and example picking later, right?_

We already had ideas in mind that we wanted to investigate but still asked for other aspects that may have forgotten but are intersting too. Also we delayed certain approaches to later stages.

### Implement Code

The model asked for certain decissons regarding the approach which we answered and after telling the model the write everything into a Jupyter-Notebook the model started the coding process. We did the same for the Fine-tuning which we delayed in the beginning. For the prompt we just told the LLM to implement our plan.

### Discuss Interpretation

**Example Prompt:** _If I have interpreted the results in Section 3 correctly, then for unrecognized objects, less attention is focused on the object itself and more on other objects surrounding it. For recognized objects, more attention is focused on the object itself than on its surroundings. (Recognized by HiResCam, right?) Please create a new plot in the notebook that illustrates this point._

In this phase we discussed our interpretation of the plots and results created in the Notebook. By discussing the LLM and we refined our interpretations.

---

## Summary of AI use in Phase 2

- The "letting AI 'loose'" approach resulted in a huge amount of different plots which took quite a while to understand and interpret, to retrieve the most cruical results.
- We then had to refine some plots and let it create presentation-ready plots, since the initial plots weren't made specifically for presentations.
- LLMs work really well nowadays at understanding a codebase, what is done and to find mistakes. Especially agents like Claude Code (which was used) test their own code themselves aleady before presenting them to the user and thereby catching a lot of errors already before outputting them, therefore lowering error rate.
- But reading through an LLMs code, especially if it's a lot at once, feels tiring and is an exhausting task to do.
- But for a lot of claims it's too fast. Meaning it claims findings that turn out wrong in the end. So humans need to question claims and double check them themselves. Another best practice is to let the LLM create tests to check its claims itself too.
- Reading LLMs interpretation before making them yourself might bias you in your own interpretations.
- In general, the LLMs interpretation were really good and matched most of ours and we came together after a few refinements.
- In future, it might be best to let an LLM suggest strategies to analyze certain claims/observsations one wants to investigate, then let it create the code and then interpret the results yourself before double checking and disucssing with the LLM. Then continue with the next topic, rather than doing all at once and let AI "loose" and then having to spend a lot of time to understand what it did.

## Phase 2 analysis with Claude:

**Setup.** We decided what to look at; Claude proposed how to measure it, wrote the code, ran the notebook end to end and looked at every figure before handing it over. All code is in one notebook ([Phase2/AI_pair.ipynb](../Phase2/AI_pair.ipynb)) so that we can check and rerun every step. The intermediate results are cached in `Results/Phase 2/`.

### What we asked for and what was decided

| Step               | Our request                                                                                   | Claude's proposal                                                                                                                                                                                                                                       | Decision                                                                                                                         |
| ------------------ | --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Scope              | Grad-CAM and activation maps: do objects < 8 px produce _no_ activation or only a _weak_ one? | Measure the signal at three points: the raw head score before the threshold, feature maps layer by layer, and Grad-CAM per object. Compare groups: A = same object at 640 vs 1280, B = size bin × outcome, C = same-size pairs (one found, one missed). | Accepted. IoU 0.5, all classes, 1,000 objects per group for Person/Car (ours). Fine-tuning and example picking postponed (ours). |
| Head score         | –                                                                                             | Read the raw output of the detection head and reproduce the Phase 1 preprocessing exactly. Phase 1 ran with `batch=8`, and mixed-size batches are padded to a square. Define "absent" relative to the image's own background cells.                     | Accepted after the validation (below).                                                                                           |
| Activation maps    | –                                                                                             | Measure "distinctiveness" `D` (distance of the feature vector from the mean background vector) and activation energy `E` at 15 layers.                                                                                                                  | Accepted.                                                                                                                        |
| Grad-CAM           | –                                                                                             | Use HiResCAM as the main measure, because classic Grad-CAM is unsuitable for single-object targets in a detector. Compute both from the same gradients and compare them.                                                                                | Accepted. The comparison became a finding of its own.                                                                            |
| Occlusion examples | "Concrete examples where occlusion led to a wrong prediction."                                | Select examples by a fixed rule instead of by hand. Then classify _why_ each failure happened.                                                                                                                                                          | Accepted. The rule was refined twice (see failure 6).                                                                            |

### Failure patterns observed in the AI-assisted analysis (Phase 2)

1. **Convincing but wrong claims.**
   - Claude formulated a plausible hypothesis from the activation maps: the neck makes small objects visible again "through context". Grad-CAM refuted it.
   - In the first draft of the fine-tuning findings, numbers were written before they were checked: "~17× higher" instead of ~6×, and "vans ignored", although they are mapped to car.
   - These errors were caught only by testing with a second technique and by comparing every number against the notebook output.
2. **Methodological flaws that surface late.**
   - The background statistics first included the grey letterbox padding. Section 1 had to be recomputed, which shifted the shares by ~2 percentage points.
   - The first selection of occlusion examples mixed up different failure mechanisms. This led to a systematic classification, which itself had to be refined once.
3. **Silent failures.** Code that runs without an error is not necessarily correct:
   - an out-of-memory crash looked like success because the exit code came from `tail`;
   - a NaN comparison silently shrank a sample from 792 to 12 objects;
   - a helper written for log axes made a label disappear on a linear axis.
4. **Artefacts that look like effects.** The zig-zag of the distinctiveness curves across layers comes from alternating layer types, not from information being lost and regained. Levels can only be compared within one layer.
5. **Figures and wording not ready for us.** Figures were too narrow, facet titles were broken, labels collided, and terms like P3/P4/P5 were used without explanation. Everything was only fixed after several rounds of feedback and after rendering and looking at each figure.
6. **Practical issues.** Incompatible package versions in the shared environment required a dedicated one, and a 217 MB result table was too large for GitHub. A mechanical mistake (a missing argument) cost nothing only because of loud error handling.

### Best practices

- **Reproduce before you interpret.** First show that the pipeline reproduces the model's real outputs, and measure "before" and "after" with identical code.
- **Test every hypothesis with a second technique**, and choose explanation methods that fit the model type instead of the most common one.
- **Cross-check every number in a written finding against the output**, especially the ones that "sound right".
- **Make failures loud.** Use `set -o pipefail`, explicit error counts, and checks of sample sizes and NaN handling. Verify faster implementations numerically against the simple version.
- **Calibrate reference levels per model** (e.g. background percentiles) instead of reusing thresholds from another model.
- **Find the mechanism before reporting a surprising result.** For example, a strong signal without a detection turned out to be a box-fit problem, since 1 px of error at 4 px already gives IoU 0.39.
- **Select examples by a rule written down beforehand**, and report how many candidates it produced.
- **Render and look at every figure** at the size it will be viewed. Code that runs is not a readable figure.
