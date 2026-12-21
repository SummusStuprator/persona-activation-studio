# User guide

Normally you would: 1. Collect some X data 2. Build a dataset 3. Train a persona 4. Chat with the persona 5. Send the chat to Hell lab You can do an offline version of this with the `studio demo`. See the [quickstart](QUICKSTART.md) for the commands.

## Navigation

| Page | Purpose | Requirements / limits |
|---|---|---|
| Overview | Workspace, model counts, software-check job | Counts refresh on request |
| Collect X data | Collect/resume, recover parents, rebuild exports | Collector extra and permitted account/data use |
| Build dataset | Freeze a named revision | Compatible exports |
| Train persona | Save profile, train/resume | Training extra, CUDA, base model and valid splits |
| Chat | Load, generate and control activations | GGUF runtime or persona inference extra |
| Hell lab | Fit directions and run bounded comparisons | Exact-runtime direction suite |
| Activations | Inspect activation/projection readouts | Loaded model and directions |
| Emotion library | Prepare and inspect emotion directions | Some recipes need `studio research-data` |
| Concept builder | Define positive/negative contrasts | Separate training/evaluation examples |
| Experiments | Compare interventions | Prepared model/directions |
| J-space | Jacobian/frame analysis | Native GGUF; substantial RAM/storage may be needed |
| Paper reproduction | Local adaptations of published protocols | Not every upstream experiment is bundled |
| Jobs | Subprocess status, logs and stop control | Current workspace's job records |
| Guide | Packaged documentation | No model needed |

## Data quality

Canonical training includes replies or quote comments that have been recovered with their context. Posts that stand alone (without a reply or quote comment) are kept in a style corpus/queue; Studio does not make up prompts. With only thousands of such standalone posts, there isn't much in the way of conversation training data.

**Core** - These examples consist of text only. **Extended** - These examples include posts that have text and some media, but do not provide the full meaning of the missing visuals. Look at the examples before choosing this.

**Portable** - The handles are replaced by role tokens. The verbatim data still includes all the text, IDs, dates, URLs etc. and may well include identifying details. It is not anonymized in any way.

The usual way to handle this is to train on the training data, make decisions based on the validation data, and then evaluate on the test data. The conversation/duplicate grouping does reduce the chance of leakage, but it doesn't prove that there's no semantic leakage.

## Training and evaluation

The profiles are stored in `workspace/profiles.json`. You can choose a profile for a dataset, a tier for that profile, and optionally a row/length/step cap. Saving a profile does not train it.

Run manifests and/or checkpoints to save the information needed to recover. Checkpoints created by the optimizer must be trusted. The installation gates will check what capabilities are retained and what behavior is generated. Those that pass will appear under the configured models, while the failed ones will remain in staging.

Compare the base/adapted held-out likelihood, the task retention, the style, the copied passages and the factual errors. A benchmark score is not a percentage of a human's identity that has been captured.

## Models and devices

The GGUF format is supported via the llama.cpp bridge (instrumented by `studio native`). By default, this bridge will look for models in the Ollama model store as configured. The actual weights are not downloaded by the core installation, and `OLLAMA_MODELS` is used to point to the model store to look in.

The persona inference with local safetensors and Transformers/PEFT is controlled by `persona-sources.json`, which specifies the locations of the adapter roots and the base-model caches. An adapter, by itself, is not a model.

The sidebar's actual device/precision is what matters. You cannot take a CPU direction bank and simply use it under CUDA NF4. You'd need to stop the live generation, and before changing the model (or moving to another model's workspace), you'd need to unload to free up the memory.

## Directions, doses and evidence

The direction is approximated from the text contrasts. Projection onto this direction is what we are measuring, not some kind of emotion. The held-out AUC is a measure of how well we can separate the labeled data, not how we feel about it.

The source layer is what provides the direction, and the injection layer is what receives it. Both should be kept. “Dose” is what controls how many numerically, and has no particular psychological unit.

To compare baseline, matched-random and target, use the same prompt, seed, sampler and budget for all. Look for resets and degradation. Finding more pain words, or larger changes, does not by itself tell you what is happening (see [Hell lab](HELL_MODE.md)).

## State and privacy

The paths shown below are relative to the writable root. You can, of course, configure the workspace to use different paths.

| Location | Contents |
|---|---|
| `workspace/persona-project/` | Session database and exports |
| `workspace/datasets/` | Revisions, metadata and backups |
| `workspace/models/staging/` | Manifests/checkpoints |
| `workspace/models/persona/` | Installed adapters/reports |
| `workspace/jobs/` | Commands/status/logs |
| `workspace/benchmark/` | Generations/metrics/HTML |
| `vectors/`, `calibration/` | Runtime-specific directions/profiles |
| `runs/`, `sessions/` | Prompts/generated text/traces |
| `native/runtime/` | Built shared libraries |

Source installs use the checkout; wheels use OS user-data storage. `STUDIO_HOME` overrides it. Back up private state separately. Git ignores cannot prevent manual uploads or erase existing history.

The app is listening on localhost and there is no supported way to authenticate multiple users. Keep it local. The explicit web tools in Chat are separate from Hell lab and there's no model tool executor exposed.

## Reporting results

The record should include the version/commit of the model/adapter, the device/precision used, the direction hashes, the prompts and seeds, the sampler, the source/injection layers and doses, the stop reasons, and all outputs from the comparators. It should also note whether this is a software validation record, a classification of a dataset, an effect of generation, or an interpretation of an experience.

To report bugs, you can use synthetic input data and should remove any cookies, private text and paths to your workstation. See the [security](../SECURITY.md) and [troubleshooting](TROUBLESHOOTING.md) documents for more information.
