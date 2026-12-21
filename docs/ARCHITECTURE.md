# Architecture

## Components

The `persona.x_scraper` module is used to scrape posts and their corresponding reply parents. Then `persona.dataset_builder` takes these conversations, groups them, normalizes the participants, removes duplicates and writes out isolated splits. With `persona.trainer_v4`, we can train LoRA adapters, using capability replay and checkpoint gates. Finally, `persona.benchmark` can be used to compare the adapters with their base models.

The `studio_app` is what renders the UI. The `isolated_engine` has a model worker (via authenticated local IPC) and that's where the GGUF workers call the native residual bridge, and where the persona workers use the decoder hooks in Transformers/PEFT. The web process does not own the model tensors.

## Execution

The per-user launch lock ensures that only one process is started up at a time. The lock is a model lock, meaning it is held by one of the worker/training jobs. When the process that holds the lock exits, the lock file is released by the operating system. The `STUDIO_LOCK_DIR` environment variable can be used to specify a lock directory.

GGUF Auto will guess how much VRAM is available and try to offload less after a load failure. Persona Auto will choose BF16, then NF4, then CPU. If an explicit mode is chosen, it will stick with that device/precision. All loads will check for host-memory to reserve. Longer operations (like examples, or tokens) will check for available RAM at those boundaries.

The live generation includes the prompt, the sampler, the token IDs, the logits (and derived measurements), the controls, the injection layers, the activation projections and the stop reason. On completion (and failure) we run the intervention cleanup and cache reset.

## Identity

The persona's identity is hashed (base, adapter, and tokenizer included) and the result used to bind the source identity to the inference ABI. Among other things, the ABI describes what device the model is on, how it's quantized, what numerical precision it's using, which versions of ML software are relevant, and what backend code is used. The GGUF runtime's identity is also hashed (all deployed shared libraries). Hashes of the stored arrays are kept separate (SHA-256).

## Files

`studio_paths.CODE_ROOT` is where importable code lives. `ASSET_ROOT` is where packaged templates, docs, datasets and native sources live. `data_root()` is where writable state lives, resolved from `STUDIO_HOME` or the installation default.

The state directory includes `workspace/`, `vectors/`, `calibration/`, `paper_reproduction/`, `runs/`, `sessions/`, `cache/`, and `native/runtime/`. Nothing is required in Git. The models are referenced from where they are already configured to be stored.

## Recovery

The training manifests contain the pin dataset and pin configuration. Jobs contain when the process was created and its exit status. Native deployment creates a full runtime, then switches directories and keeps the old runtime. The source seal checks that none of the application's files have changed or are missing before the worker starts.
