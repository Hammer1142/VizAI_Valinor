# AI Reflection — Phase II Final

**Project:** Drone-Based Object Detection

**AI-assisted pair**

| First name | Last name      | Student ID |
| ---------- | -------------- | ---------- |
| Fabian     | Hammerschmid   | k52210676  |
| Jakob      | De Jesus Silva | k11701574  |

## Reflection on our Phase II experience

During Phase II, we wanted to look deeper into the model's mechanisms. In Phase I we had observed that objects smaller than about 8 pixels are almost never detected, regardless of the input size. This led us to question whether small objects produce only weak activations in the model or whether they produce no activation at all. Next we were curious to check if errors are architectural or a domain-problem, by fine-tune YOLO on VisDrone and also show us examples were occlusion lead to missclasification/no detection to investigate the reasons on a specific problematic example. We gave the LLM (Claude Code Opus 5.5) the task description, our Phase I findings and scripts as context. So we provided an initial scope and ideas for the investigation and asked it to suggest further aspects worth investigating. So we provided the questions we wanted to investigate and the AI proposed how to measure each question, wrote the code into a single Jupyter notebook, ran it and checked its own figures before handing them to us.

The biggest benefit was the breadth of the analysis we could cover. Within one phase we looked at the raw head scores before the confidence threshold, at activation maps layer by layer, at HiResCAM and classic Grad-CAM, at concrete occlusion examples and at a fine-tuned model. On our own we would probably would not have managed all of them in the same amount of time. The AI also brought in methodological knowledge we did not have. For example, it explained why classic Grad-CAM is misleading for a single detection in YOLO and suggested HiResCAM instead. Before interpreting anything, it showed that its pipeline reproduces the original detections, which gave us confidence in the numbers.

The results gave us a much clearer picture than Phase I. Objects below 4 pixels produce no signal at all, and objects of 4–8 pixels are a transition zone. A large part of the information is already missing in the first layer and is further erased in the first layers of the model. Missed objects receive less attention on themselves and more on their neighbours than detected objects of the same size. Fine-tuning on VisDrone moved the threshold from about 8 to about 4 pixels. This showed us that the 8-pixel limit was mostly a domain effect, while the limit below 4 pixels comes from the architecture.

The collaboration also had clear downsides. Letting the AI work freely produced a large number of plots, and it took us a long time to understand them and to pick out the most important results. Many initial figures were too narrow to read, used unexplained terms and were not made for a presentation, so we had to refine them and ask for presentation-ready versions. Reading through a large amount of AI-written code at once was tiring. We also noticed that reading the AI's interpretation before forming our own can bias one's view.

Most importantly, the AI was sometimes too fast with its claims. It formulated for example a convincing hypothesis which its own analysis later refuted. In the first draft of the fine-tuning findings, some numbers were wrong because they had not been checked against the output. During interpreting the results we had to make sure our interpretation matches not only the findings in the plots, but also that this is what was done in the code. We therefore discussed our interpretations with the AI's, asked for focused plots that test one specific statement and had the AI check its claims numerically. In the end, its interpretations were mostly good and largely matched ours after a few rounds of refinement.

For future projects we would change the workflow. Instead of letting the AI run through everything at once, we would go one question at a time. Let the AI suggest how to analyse it, let it write the code, interpret the results ourselves first, and only then compare and discuss them with the AI before moving on. This keeps the speed and the methodological input of the AI, but makes the results easier to follow and keeps the interpretation in our hands. As in Phase I, the AI supported the process, but the research questions, the decisions and the final conclusions remained our responsibility.
