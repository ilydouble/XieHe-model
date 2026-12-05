# Interactive Vertebral Corner Refinement on AP Spine Radiographs

Research update · December 5, 2026
English slide draft · Nine slides for an approximately 10-minute talk

## 1. Can one manual correction help fix the next point?

- AP YOLO-Pose predicts four corners per vertebra on an anteroposterior (AP) radiograph.
- I tested whether a small number of confirmed corners could improve the remaining predictions.
- I started by feeding coordinates into the detector, then tried refining its predictions within a vertebra and across the spine.

*Speaker note.* “The goal is to make a manual edit more valuable. If I correct a corner or a whole vertebra, can the model use that information to improve the points I have yet to touch?”

## 2. How I measured the benefit of a manual edit

- Simulate manual edits with ground-truth coordinates on held-out radiographs. Score only the corners that were left unedited.
- In Experiment 9, use PCK@1%, the percentage of eligible corners predicted within 1% of the image diagonal. Missing predictions count as failures.
- In Experiments 10 and 11, measure mean corner error in original-image pixels on matched detections. A severely mislocalized vertebra has at least one initial corner error of 2% of the image diagonal or more.
- In the whole-vertebra experiments, compare the same edits on the same 250 test images. The manual-only baseline applies the four confirmed coordinates and leaves every other prediction as it was.

*Speaker note.* “Pixel errors are comparable within a row. The within-vertebra and across-vertebra tasks score different corners. The offline worst-center edit also changes which vertebra is removed from scoring, so I read it against its own baseline.”

## 3. Experiment 9 · FiLM showed little sensitivity to the supplied coordinates

- I encoded vertebra ID, corner ID, and normalized coordinates and used FiLM to modulate P3/P4/P5 features before the YOLO pose head. Stage 1 trained FiLM with YOLO frozen. Stage 2 jointly fine-tuned both.
- The main control paired the correct coordinates with swapped coordinates while keeping the prompt present.

| PCK@1% | Original YOLO | Stage 2, no prompt | Stage 2, correct prompt | Stage 2, swapped prompt |
| --- | ---: | ---: | ---: | ---: |
| 250 images, random four-corner prompts | 97.17% | 97.39% | 97.37% | 97.37% |
| 31 images, other corners on a severely affected vertebra | 4.30% | 44.09% | 47.31% | 47.31% |

*Speaker note.* “Most of the gain on the severe subset was already present with an empty prompt after fine-tuning. Correct and swapped prompts gave identical PCK in these comparisons. The variable-count follow-up, including random four- and twelve-point prompts on 64 images, also gave identical PCK for correct and shuffled coordinates at the validation-selected checkpoint.”

[Method](../9-train_condition_ap/README.md) · [Two-stage test](../9-train_condition_ap/runs/film_ap_800-local-eval-20261202/results.json) · [Variable-count test](../9-train_condition_ap/runs/film_ap_800_variable-stage2/local-eval-20261203/results.json)

## 4. Experiment 10 · Local refinement improved the other corners on the same vertebra

- LightCorrect uses frozen YOLO P3 features, the initial corners, and the confirmed coordinates to predict offsets for the remaining corners.
- Across 250 test images, the 300-epoch model improved over manual-only editing at each fixed edit budget. The simulated edits selected the largest initial errors within each vertebra.

| Corners edited on the same vertebra | Manual only | Translate by mean edit | LightCorrect, 300 epochs |
| --- | ---: | ---: | ---: |
| 1 | 12.32 px | 17.63 px | **8.31 px** |
| 2 | 10.27 px | 15.00 px | **6.78 px** |
| 3 | 8.53 px | 11.89 px | **4.87 px** |

*Speaker note.* “With one edit, the average benefit was 4.01 px on the remaining corners. On the severe subset, one edit reduced mean error from 137.77 to 74.01 px. With two edits on that subset, simple translation reached 45.08 px and LightCorrect reached 58.01 px. The best-performing method can change with the edit budget and the type of error.”

[Experiment log](../10-lightcorrect/EXPERIMENT_LOG.md) · [All matched vertebrae](../10-lightcorrect/runs/ap_yolo_correct_scratch300/local-eval-20261203/three-corners-all.json) · [Severe subset](../10-lightcorrect/runs/ap_yolo_correct_scratch300/local-eval-20261203/three-corners-severe.json)

## 5. Experiment 10 · The value of choosing the next corner depended on the case

- After two corners were confirmed, a learned policy chose between the two remaining corners. It reduced final-corner error from 7.38 px with random selection to 6.68 px across all two-corner combinations.
- On severe cases where the two worst initial corners were already confirmed, random selection averaged 43.67 px and the full-data policy averaged 42.47 px. This condition accounted for about 0.15% of training records.
- Gradient-based selection gave small average gains in some protocols and inconsistent results on severe cases.

*Speaker note.* “There is room to improve the choice of edit. The offline oracle dropped final-corner error from 42.30 to 36.66 px in the severe subset after the same first two edits. The learned policy and the oracle were evaluated in different reports, so I use the oracle to show headroom.”

[Third-corner comparison](../10-lightcorrect/runs/third_point_scratch300/full/local-evaluation/comparison.json) · [Training-data audit](../10-lightcorrect/runs/third_point_scratch300/full/local-evaluation/training-data-audit.json) · [Oracle evaluation](../10-lightcorrect/runs/ap_yolo_correct_scratch300/local-eval-20261203/anchor-choice-three.json)

## 6. Experiments 10 and 11 · From refining one vertebra to refining the spine

- **10, cross-vertebra LightCorrect.** Confirm all four corners of one vertebra and use P3 features to update other detected levels. Random-anchor training gave 13.16 px overall in the random-edit test. Training on every eligible anchor gave 13.11 px, with a paired confidence interval for the difference that included zero and a larger optimization budget.
- **11, full-image refiner.** Reuse the detector’s P3/P4/P5 features and let each vertebra attend to the full image. In the first version, keeping the confirmation flag and zeroing the edit changed the other predicted corners by only 0.00011 px on average with random edits.
- **11, explicit displacement transfer.** Separate the image-based correction from the manual displacement. Give each receiving vertebra a learned gate so it can inherit a fraction of the confirmed vertebra’s motion. I also tested a neighboring-center loss and a newer configuration with mixed anchor sampling, cosine learning-rate decay, and a gate cutoff at inference.

*Speaker note.* “The zero-edit test was the turning point. The full-image model could refine a prediction while barely responding to the actual user movement. The next design gave that movement a direct path into the prediction.”

[Experiment 10 comparison](../10-lightcorrect/EXPERIMENT_LOG.md) · [Experiment 11 method and results](../11-spine_refine/README.md)

## 7. The latest Experiment 11 helped the severe subset most

![Two bar charts comparing manual-only editing, LightCorrect 10, and the latest refiner 11. The left chart scores all other levels after a random edit. The right chart scores severe cases after an offline worst-anchor edit.](figures/ap_refinement_paired_results.png)

[SVG for slides](figures/ap_refinement_paired_results.svg)

Mean error on unedited corners in pixels. Each simulated trial confirms one whole vertebra. The random protocol repeats the trial independently for five different vertebrae per image.

| Anchor chosen for the edit | Scored vertebrae | Manual only | 10, random-anchor model | 11, original anchor constraints | 11, latest, gate cutoff 0.2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | All other levels | 14.27 | **13.16** | 13.95 | 13.97 |
| Random | Severe other levels | 147.59 | 139.17 | 142.24 | **138.83** |
| Largest initial center error, selected offline | All other levels | 13.06 | **12.29** | 13.38 | 12.97 |
| Largest initial center error, selected offline | Severe other levels | 143.58 | 129.40 | 119.91 | **114.60** |

*Speaker note.* “When I used ground truth to choose the worst anchor, the latest model lowered severe-case error by about 29 px versus manual-only. For all other levels under that same protocol, the change versus manual-only was −0.086 px, with a paired 95% confidence interval of [−0.412, +0.247] px. With random edits, the earlier LightCorrect model still had the lowest overall error in this comparison. The latest configuration changed three settings together, so I treat the checkpoint comparison as a combined result.”

[Latest paired test and ablations](../11-spine_refine/runs/ap_refine_phase1/test_comparison.json) · [Training log](../11-spine_refine/runs/ap_refine_phase1/metrics.jsonl)

## 8. The gate trades severe-error recovery for fewer large regressions

Same Experiment 11 checkpoint, with the largest-error anchor selected offline.

| Inference condition | Overall mean error | Severe mean error | Other corners worsened by ≥5 px |
| --- | ---: | ---: | ---: |
| Real edit, gate cutoff 0.2 | 12.97 px | 114.60 px | 4.74% |
| Real edit, gate cutoff disabled | 13.39 px | 108.94 px | 8.12% |
| Zero displacement, confirmation flag kept | 12.84 px | 142.34 px | 1.37% |

*Speaker note.* “Removing the displacement takes away most of the severe-case gain. Turning off the cutoff recovers more of that gain and increases the fraction of corners that get at least five pixels worse. Even with the cutoff, mean error on initially accurate corners rose from 10.62 to 11.11 px.”

[Gate and zero-displacement ablations](../11-spine_refine/README.md)

## 9. Preliminary conclusions and next experiments

![Experiment plan using the epoch-66 fixed gate as a baseline, followed by a gate based on target-level evidence and a separate local P3 refinement experiment. Each comparison uses the same images and edits.](figures/ap_refinement_next_experiments.png)

[SVG for slides](figures/ap_refinement_next_experiments.svg)

- **Within one vertebra,** one confirmed corner gave the clearest benefit in the local LightCorrect experiment.
- **Across the spine,** the earlier LightCorrect model had the better overall result in the paired random-anchor comparison. Experiment 11 with explicit displacement transfer gave substantially lower error on severely mislocalized vertebrae when the edited anchor was the worst one on the image.
- **Next experiment.** Keep the epoch-66 Experiment 11 checkpoint as a reference. Test whether evidence of an error at the receiving vertebra can guide the gate, then test local P3 refinement as a separate change. Track overall error, severe error, and the fraction of corners that worsen by at least 5 px.
- **Workflow check.** Test anchor choices that can be made from model outputs or selected by a reader. The current edit simulations estimate coordinate accuracy on detected vertebrae. Reader effort, edit time, and recovery of missed detections remain open.

*Speaker note.* “The next question is whether the model can tell where an edit should propagate. I want to keep the benefit on severely displaced levels while protecting the corners that were already close.”

## Backup · Additional runs for discussion

| Variant | Observation |
| --- | --- |
| 10, synthetic errors and real hard-case weighting | The small synthetic-error pilot and the 2× hard-case fine-tune both had higher error than their respective controls. |
| 10, 100 versus 300 epochs within a vertebra | With one edit, 300 epochs improved 8.74 to 8.31 px overall. With three edits, 100 epochs left a lower final-corner error, 4.61 versus 4.87 px. |
| 10, P3 recentering | With a random anchor, the share of initially accurate corners worsened by at least 5 px fell from 2.49% to 1.54%. Overall error rose from 13.16 to 13.91 px in the same comparison. |
| 11, neighboring-center loss | With random anchors, the pairwise center-vector error fell from 7.92 to 7.77 px and overall corner error rose from 13.95 to 14.04 px. |
| 11, latest 100-epoch run | Validation manual-only error was 15.799 px. The best checkpoint reached 15.291 px at epoch 66. At epoch 100, validation error rose to 15.456 px as training error continued to fall. |

[Experiment 10 log](../10-lightcorrect/EXPERIMENT_LOG.md) · [Joint retest of 10 and 11](../10-lightcorrect/runs/cross_vertebra_joint_review_20261205.json) · [Experiment 11 training and test results](../11-spine_refine/README.md)
