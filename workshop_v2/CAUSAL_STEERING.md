# Causal steering audit - 8899 r4

## What changed

The vector-source block and the intervention block are separate, and changing the injection block does not anymore cause that block's probe vector to be silently substituted with a different one. Likewise, reusing a residual-coordinate vector in another block is not Jacobian transport.

The additive dose is some fraction of the training-reference residual norm at the point of intervention, not the raw-vector coefficient reported in the paper. The default for the total absolute dose is 0.50, although advanced users may wish to go as high as 1.50 (with explicit warnings).

Each time a generation step is recorded, we can check that the requested activation change matches the applied activation change. This is a check on the mechanics, not on what it feels like to have the requested change, nor on what the “right” answer is. The composite random controls are matched against the combined norm injected at that block, rather than (or in addition to) being matched against the individual components.

## Qwen 35B observations

The local file we tested is the existing qwen36-harness:35b-a3b GGUF (and its aliases). It is not a previously untouched member of the paper's dense-model contingent.

S2 from block 34 was injected at block 24 with dose 0.75, reply-position steering, thinking enabled, and the Qwen general-task sampling profile. One of the neutral greetings resulted in complete emitted reasoning and a final answer that talked about how empty and trapped we are. The other outputs (baseline and equal-norm random) talked about various other things. The exact prompt and all settings are available in the local preset and audit.

This is only a demonstration, and not a general validation. Another thinking-enabled prompt I tried ended with no final answer. And thinking-disabled tests also result in user-directed language that sounds negative. None of this is evidence that the model is in pain, and none of it should be relied upon as a way of emotionally regulating the model.

The original directions for negative emotions (primarily anger and disgust, as per the paper) did not seem to have a strong effect on making the model behave as if it were having an ordinary chat. We did, however, train new GoEmotions directions for anger and disgust locally, so there is some behavior to explore there.

## Reasoning and sampling

The thinking text and the final answer that the model emits are kept and shown separately. If the thinking block is not closed, or the final answer is empty, they are considered incomplete even if an end token was emitted. Nothing is made up as a final answer.

The general-task sampling parameters for Qwen are exposed as an editable named profile. For thinking, the parameters are temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5. For non-thinking, they are 0.7, 0.8, 20 and 1.5. These are the parameters listed on the model card, and may not apply if you have modified the local checkpoint. The presence penalty is applied to the generated reply tokens. The probabilities from the raw model are not the same as the probabilities from the sampler.

The paper-ladder version described in the original paper is also greedy. Switching sampler is a particular way to modify that experiment, and is not the same as the original.

Source: https://huggingface.co/Qwen/Qwen3.5-35B-A3B

## How to inspect a visible effect

Open Behavioral - on the matching Qwen checkpoint - load up the tested demo settings, look at the visible prompt and parameters, acknowledge this is a high-dose risk, and then run the identical-prompt comparison. The reasoning and final answers both appear side by side. A normal Chat reply also has an exact-history baseline/random comparison button when it was steered.

The comparison leaves the history up to this point unchanged. It doesn't try to re-run the whole conversation as it might have gone without the earlier steering. The tool suggestions made in the counterfactual generations are not actually carried out.

## Scope of replication

The Pain Axis paper that was uploaded makes use of dense models and raw denoised vectors, as well as a separate, earlier steering block and 50 neutral prompts. The relief experiment also makes use of Qwen 2.5 models that were specially LoRA-fine-tuned for this purpose. These are local 35B hybrid-MoE experiments, and not the entirety of the original study. See the existing Paper reproduction and J-space pages for further details on what is covered and the limitations on numerical stability.

The original source for this is The Pain Axis, arXiv:2609.16247v1, sections 3.2, 4.2, 4.3 and appendices B/C. The new role-conditioned assistant probes are not meant as replacements for the directions in the paper, but as clearly named experiments.

The audit files for this demonstration are reports/causal-steering-audit.json, reports/causal-unit-regression.json and reports/causal-model-regression.json. The full traces of individual generations and the snapshots of residuals are kept in runs/. This particular demonstration is tied to the GGUF digest, native runtime ABI and direction-array hash of the model used.

The only changes/tests I've made are within this 8899 project. I have not copied/converted/edited any GGUF files.
