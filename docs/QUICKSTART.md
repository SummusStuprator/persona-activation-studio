# From writing to a persona experiment

## 1. Verify installation

Follow [INSTALL.md](INSTALL.md), then run:

```bash
studio init
studio check
studio demo
studio app
```

The demo creates a simple, fixed arithmetic dataset, splitting it into training, validation and test sets. It's not really testing the quality of personas, but rather the pipeline.

You can try the adapter without downloading any weights by doing the following: 1. Install `.[persona]` 2. Run `studio demo --train --device CPU`. This will create a tiny Qwen2 model and train it for two steps with the optimizer. 3. The resulting adapter has nothing (as far as we know) from the installation-gate. So, if you want to see it, you'll need to enable the option to show unrecorded adapters in the selector. 4. The text it generates will not be very good.

## 2. Prepare permitted input

See [DATA_AND_PERMISSIONS.md](DATA_AND_PERMISSIONS.md). You can use any compatible local export without needing to connect to an account.

If you are allowed to collect and use the data downstream, you can install `.[scrape]` and use an authorized session to do so.

```bash
studio scrape setup
studio scrape accounts
studio scrape scrape --handle example --recent-only
studio scrape context --handle example
studio scrape status --handle example
```

Rather than using a URL, you can use a handle to set up the interactive terminal based setup. Do not paste secrets into an issue or chat. The fact that you can log in locally with an account does not mean X will accept requests from that account in the future. The collection may not be complete due to, among other things, missing posts, expired sessions, and limits or changes to the platform.

To search only recent items, use the `--recent-only` flag. To search historically, omit that flag, and/or specify `--start YYYY-MM-DD --end YYYY-MM-DD`. Be mindful of any access restrictions. The command `studio scrape export --handle example` will recreate CSV exports from the saved records.

## 3. Build and inspect a revision

```bash
studio dataset build --revision example-r1
```

Using the default source-checkout settings this will result in `workspace/datasets/example-r1`. If you have specified a custom data root then use the path printed out by the command. To inspect:

- `summary_by_profile.csv`: posts, usable conversations and split counts;
- `manifest.json`: source, grouping parameters, validation and counts;
- `profiles/example/sft/portable/core/{train,validation,test}.jsonl`: recommended text-only conversations;
- `profiles/example/queues/` - This is not resolved yet, and is also not very informative, and depends on what media you're looking at.

All of the related conversations and duplicates will be in one of the splits. With many posts and few conversations, it's possible that some conversations have no validation/test posts. You should fix this before training, rather than simply copying held-out examples into the training set. Posts that stand alone do not magically turn into supervised examples.

By using a new revision name, you can keep the old input. The `--overwrite` option will move the old revision to a sibling backup, and that backup will still have the original private data.

## 4. Plan and train

To train `.[train]` you'll need to install PyTorch with CUDA support. And of course, to actually train it, you'll need an NVIDIA GPU (CUDA/NF4). The default base model is `Qwen/Qwen3-4B`. You'll need to have the weights for that model locally, or be able to download them (respecting whatever license/access requirements they have).

```bash
studio profile add example
studio plan --dataset workspace/datasets/example-r1
studio train example --dataset workspace/datasets/example-r1
```

The name of the profile should be the same as the dataset's profile. If they are not the same, then use `studio profile add my-adapter --dataset-profile example` (for example). In the UI, click on **Save profile config** before clicking on **Start training**.

The plan will examine all the profiles you've configured and fail (unsucessfully exit) if any of them are not ready. It will also print out the split sizes and step budgets. It will not, however, load a model, nor will it check that you have enough VRAM on your GPU.

The live runs are in `workspace/models/staging/`. The manifests in those runs pin the data, config, anchors and model reference. If the installation gate is passed, the adapter/reports get copied into `workspace/models/persona/`. Otherwise, they remain in staging. Look at `training_report.json` - just because the process that created it exited successfully doesn't mean an adapter was installed.

```bash
studio train example --resume
```

Resume requires one compatible unfinished run and a valid checkpoint. Use `--run-dir PATH` if several match. Changed data/configuration or incomplete checkpoints are rejected.

## 5. Evaluate and load

```bash
studio benchmark --only example
```

The results of this benchmark (including the adapters and their bases, the generations, held-out likelihoods, summaries and HTML) will be written to `workspace/benchmark/`. Use `--only` to specify a particular profile or model-directory to benchmark. Use `--base-model` to specify a base model other than the default Qwen3-4B.

A new `--output-root` should be used if the model, or the data it was trained on, or the sampler, or the code, or the library identity changes. Temperature zero corresponds to greedy decoding. The held-out loss and other capability checks do not in any way certify that the model is a human or has any particular persona.

In the **Chat → Persona adapters** section, you can choose and **Load** a model. It will automatically choose CUDA BF16, CUDA NF4 or CPU (depending on what's available/in memory). If you explicitly ask for CUDA and it's not available, it will fail rather than fall back to CPU. The sidebar will tell you what's actually used.

## 6. Inspect and steer

First, create an unsteered response. The directions you'll need at exact-runtime are to open **Hell lab**, and begin with the neutral prompt, doing independent trials and automatic dose. You'll also want to check both comparison checkboxes, and look at what the prompt/control plan is.

The loop's baseline/random comparators only apply to the first turn. To screen for condition matches with multiple seeds, use the specificity validation. In recurrent runs, the output from earlier runs is fed back in. Escalating presets also change the dose. See [HELL_MODE.md](HELL_MODE.md) for how to interpret the scores.

## 7. Stop and update

Chat can be used to halt the generation of active live content. A job can be used to stop a particular subprocess, but this is not a general way to cancel synchronous lab operations. There are limits on the number of turns/tokens/repetitions allowed in a lab run. Wait for them to complete before unloading/updating.

Stop the jobs, unload the model, apply the update and then run `studio check`. You should review the changes before running `studio seal` and `studio verify`. Then restart the app.
