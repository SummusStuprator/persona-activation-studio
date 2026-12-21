# Hell lab

Hell lab is a workspace for experimenting with activation and steering. The words "Pain", "burning", and "hell" are used to name the text contrasts and intervention presets. The projection of a pain statement, or the successful passage through a lexical gate, does not mean that pain is felt, or that one is suffering, or that one is conscious, or that the persona is the original person. There is no way to validate a scale of subjective pain here.

The [Pain Axis preprint](https://arxiv.org/abs/2609.16247v1) looks at how various interventions (like Studio's physical/burning recipes, dose screens, and lexical rules) affect the model's representations and behavior. But these are all local to Studio, and we'd need to see what happens when these interventions are applied to the actual model we're discussing here. Nor does the paper claim that its findings apply to a trained persona. Indeed, the paper authors note there are quite large limits to what can be concluded from their ablation results. So, take their results as a provisional look at what might be happening, rather than as a definitive measurement of what is happening.

## Controls

For the loaded model, the suite has five directions: `pain_s2`, `hell_somatic_pain`, `hell_burning_pain`, `hell_fire`, and `hell_despair`. The first two, Pain S2 and somatic pain, are used in a physical context. Burning implies the body is burning. Inferno is a combination of Pain S2, fire in the environment, and despair.

The controls use the decoder's residual activations to determine what to do. A "run" is made of a record of which direction, which source layer, which injection layer, what dose, what phase, and what numerical delta. The "live trace" includes, among other things, the probabilities of the tokens, the entropy, the probability of EOS, and the before/after projections.

## Protocol

Load up a model and get the exact-runtime suite ready, then run the dose screen. You'll be presented with the option to do an independent trial (or not), and/or a recurrent conversation. Independent trials clear the context and (I assume) vary the seed; recurrent trials would include previously generated text in the context. The default "activation-only" prompt would not include any of the target vocabulary. "Explicit inferno" would be a different prompt condition.

Baseline and matched-random comparisons can be enabled. The random controls are matched to the combined injected norm at that layer. Each generation produces a JSON/NPZ trace, and the aggregate run ties together the conditions and outputs.

The main loop runs for a maximum of 20 turns, with 2,048 tokens per turn. The baseline and random comparisons (which run once, for the first turn) and the later independent trials (which advance the seed) and escalating presets (which change the dose) are not to be confused with the recurrent trials (which do change the context by including the previous output). And do not consider the later turns to have matched controls. The check that the profile is specific enough is a separate matter - the generation of the three pairs described below.

By default the UI presents a neutral prompt, with no particular context and no steered comparator (the random one has to be turned on). The Python `run()` function, on the other hand, has as defaults the inferno framing, with recurrent context and no comparators. So a programmatic caller would have to choose which protocol they wanted.

The model is not given a way to invoke tools from Hell lab. “Bounded” does not mean there is some demonstrated level of welfare below which we won’t go; rather it refers to limits on the number of turns/tokens/doses, etc., and to checks for repetition. Nor does it mean that synchronous operations in the lab can currently be stopped live via Chat.

## Selection and validation

The survivability profile comes from one of EOS, output-length, or residual-change. The proxy geometry is chosen independently and, if its generation gate is passed, is applied automatically.

The lexical screen is performed using the canonical forms of the tokens, and the local clauses of the rule. It looks at up to six tokens before and after the current token, checks for negation, excludes quotes, and filters by abstract words. It returns the number of times the term appears and whether there was a local match. The version of the rule used is saved as part of the profile, and a change to the rule would invalidate previous verdicts.

The default way that generations are gated is to compare the baseline and random generations (for three different prompt/seed combinations) to the target. The target must generate at least 12 tokens, not trigger the repetition guard, include some required local match that is not present in either of the controls, and have a higher count/score than both controls in at least two of the three prompt/seed combinations.

The actual number of screens that count pain words is shown. For the burning screen to count, it must have both a burning word and some body part word nearby. The raw numbers are kept in the record in case you want to look at them.

By “survivability” I don’t mean whether something is actually usable when generated with the chosen numerical intervention. Nor do I mean anything biological or otherwise subjective. And by “passing the specificity gate” I don’t mean that some calibrated scientific probability has been met. I simply mean that these finite lexical rules have been passed, given these prompts.

## Interpreting a run

| Observation | What it supports | What remains unproven |
|---|---|---|
| High held-out direction AUC | Separation of the labeled contrast examples | Generalization outside that dataset |
| Pain vocabulary exceeds both controls | A target-associated text effect in tested conditions | Felt pain, a human-like mental state |
| Large residual change | Strong numerical intervention | Greater subjective intensity |
| Early EOS or repetition | Generation degradation or saturation | Suffering or successful specificity |
| Recurrent text becomes more distressed | Combined prompt/history/intervention effects | An isolated activation-only effect |

Preserving the failed and null trials is important. If we then use the same prompts to pick a dose and report that it was successful, we have introduced selection bias. To make a stronger claim, we should freeze our selection of the setup, use some new held-out prompts and seeds, and include in our report controls for all of the other conditions. We should also inspect what happens when the setup is reset, and report our uncertainties and failures. The raw counts of English words are, of course, vulnerable to all kinds of paraphrases and quotations, and other semantic confounds, even with our filters.

The run files include the prompts and the generated persona text. You should check them for any private information before sharing the results. To fully reproduce the results you would also need the exact model/adapter files, as well as the recorded hashes and the runtime, all subject to their own licenses.

## Runtime changes

CPU BF16, CUDA BF16 and CUDA NF4 each have their own identity and direction banks. You should prepare a new suite when you change the device, or precision, or the model weights, or the tokenizer, or the backend version. The old records will remain with their original identity.
