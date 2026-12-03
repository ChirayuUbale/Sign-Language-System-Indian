# Pose-matched public evaluation

The six original saved models were each trained on 2,160 local images. This run
evaluates all six on the same 432 downloaded public images, with 14 or 15 images
for each of 30 included signs. 0, 7, 8, 9, E and F are excluded from the test
images. Test labels remain clean; models still output all 36 classes and a
prediction of an excluded sign counts as an error.

The sample was selected from 100 random candidates
per included sign using 2D hand-landmark similarity to same-label local training
examples. The comparison allows reflection and rotations up to +/-
20.0 degrees, as well as swapping hand order. Full
detected-hand-count matches are preferred; 14 selected
images use a weaker single-hand match when counts do not match. Neither model
predictions nor accuracy were used to select images. The images were not flipped
or rotated for inference; these transforms were allowed for selection only.

These are **pose-matched subset accuracies**, not an unbiased estimate of accuracy
across the complete downloaded dataset. The landmark distance is a visual
heuristic and does not prove two photos show the same sign; nearby frames or
augmentations may also be similar. Public images have been used for earlier
exploratory evaluations of other models in this project.

Each selected public image was run through the same existing crop, preprocessing,
SURF-heatmap and skeleton recipe used for training. The CNN uses the two resized
feature channels; the SVM uses SURF descriptors and the saved training-only BoVW
vocabulary. No models or vocabulary were fitted on public images.

| Model | Training label noise | Correct | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| BoVW + linear SVM | 0% | 42/432 | 9.72% | 0.0815 |
| BoVW + linear SVM | 10% | 40/432 | 9.26% | 0.0950 |
| BoVW + linear SVM | 20% | 28/432 | 6.48% | 0.0680 |
| CNN | 0% | 32/432 | 7.41% | 0.0226 |
| CNN | 10% | 32/432 | 7.41% | 0.0272 |
| CNN | 20% | 34/432 | 7.87% | 0.0512 |

[Candidate pool](selection/candidate_pool.csv) records the candidate draw,
[candidate audit](selection/candidate_audit.csv) the pose comparisons, and the
[test manifest](selection/test_manifest.csv) the frozen test set. The
[preparation directory](preparation/) holds the generated features. Per-image
predictions, per-sign results, 36-class confusion matrices, [metrics](metrics.csv),
and [verification](verification.json) are saved alongside this file.
Verification passed.

## Independent replay and diagnostics

[Independent verification](independent_verification.json) records a replay of all six
checkpoints on both the 432 public inputs and the original 2,160 training inputs.
It verifies public source and feature hashes, rechecks the frozen selection,
and freshly extracts and compares one SURF descriptor pair for each of the 30
tested signs. All six checkpoint replays passed.

[Representation diagnostics](diagnostics/representation.json) measure a difference in the skeleton input:
the median nonblank skeleton spans 36% of the input height for local training
images and 75% for the selected public images. This is a possible source of
distribution shift, not proof of the cause of the accuracy gap.

Only combined model-input PNGs, SURF descriptor archives, and the processed manifest remain under `preparation/`. Original public photos remain in `Download data/`. Separate copies of originals, intermediate preprocessing images, skeletons, heat maps, and optional comparison sheets were removed. Their optional export-path columns remain in the original processed manifest as recipe metadata; evaluation and verification read `image_path`, `feature_image_path`, and `descriptor_path`.
