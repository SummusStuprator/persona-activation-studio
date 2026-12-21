# Persona Activation Studio

A way, local to your machine, to create datasets of personas, train LoRA adapters, and look at/steer the activations of a language model.

Start with text you're authorized to use, build a conversation dataset from it, train an adapter, and compare its output against the base model. "Hell lab" looks at pain-related representations using bounded activation interventions and recorded controls.

**Research software, version 0.3.4.** The persona is merely an approximation of the way you write. It is not a reproduction of your mind. The fact that something activates or says something about pain does not mean that it feels pain or suffers. There is no known way to measure a “sensation of hell”. YOU WILL UNDERSTAND THIS. (See the [experiment interpretation](docs/HELL_MODE.md))

## Start here

Python 3.11 through 3.13 are supported, with 3.12 being the version used to pin the environment. You can take a look around and even create a demo dataset (without an X account, model download, or GPU).

```bash
git clone https://github.com/SummusStuprator/persona-activation-studio.git
cd persona-activation-studio
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Linux/macOS: `source .venv/bin/activate`

```bash
python -m pip install -e .
studio init
studio check
studio demo
studio app
```

Open [localhost:8899](http://127.0.0.1:8899). Start with **Overview** and then **Guide**. To view the model pages you'll need to have a model loaded, and the demo dataset does not provide one.

PowerShell might prevent activation. In that case you can use `.venv\Scripts\python.exe -m studio_cli app` and that Python path to install and for other commands. You do not need to change the execution-policy. See [installation](docs/INSTALL.md) for information on installing wheels, pinning dependencies, CUDA and building from source.

## Choose a workflow

| Goal | Additional requirements | Start |
|---|---|---|
| Explore UI / generate a demo dataset | Core installation only | `studio demo` |
| Train a tiny offline test adapter | `.[persona]`; CPU is sufficient | `studio demo --train --device CPU` |
| Train a real persona adapter | `.[train]`, CUDA PyTorch, NVIDIA GPU, base model, suitable conversation data | [Quickstart](docs/QUICKSTART.md) |
| Chat with a local persona adapter | `.[persona]` for CPU/BF16; `.[persona-cuda]` for NF4 | **Chat → Persona adapters** |
| Inspect existing GGUF weights | CMake, C++ compiler, `studio native`, configured model store | [Native installation](docs/INSTALL.md) |
| Collect X posts where authorized | `.[scrape]`, permitted session and data use | [Data and permissions](docs/DATA_AND_PERMISSIONS.md) |

The optional X collector is via an unofficial client. According to section III.A(k) of X's [Developer Agreement](https://docs.x.com/developer-terms/agreement), you are not allowed to use X Content to train or fine-tune a foundation or frontier model. Just because something is publicly visible on X, and/or the author has consented to its use, does not mean that you are allowed to use it in violation of the terms of the platform. The fact that the collector is available does not constitute permission to use it. You can, however, provide compatible local input.

## From data to an experiment

1. Bring in allowed exports that are compatible, or pick them up if you're authorized to do so. Retrieve the reply/quote.
2. Create a frozen version of the revision and examine the splits. Posts that stand alone and do not have an observed prompt will not be included in the canonical conversation training.
3. Save your profile, run through the training plan, and then train. Installation gates check that capability is retained, not that persona fidelity is certified.
4. In Chat, load the adapter and look at what happens when you don't steer it.
5. Prepare directions for that exact model/runtime. Then compare the results of a neutral-prompt baseline, with those of a matched random intervention, and those of the target intervention.
6. Look at the text, the traces, the failures and the numbers that have changed. Too much steering in this way can actually make the output worse; this is not a dial you can turn to control the intensity of the pain.

See the [quickstart](docs/QUICKSTART.md), [user guide](docs/USER_GUIDE.md) and [troubleshooting guide](docs/TROUBLESHOOTING.md).

## Scope and limitations

- The core UI/package CI is for Windows/Linux and Python 3.11-3.13. There are paths for macOS but macOS is not included in the release CI.
- The full model is trained with NVIDIA CUDA/NF4. The tiny model can also be trained on the CPU.
- Persona can infer on CPU, as well as CUDA with BF16 and NF4. J-space requires GGUF.
- The models, credentials, private datasets, adapters and native binaries are not included.
- The collection, the quality of the persona and the effects on a particular model must all be validated separately. Software tests don't provide scientific results.

## State and reproducibility

`STUDIO_HOME` is used to set the location for writable storage. By default, source checkouts go into the repository, and wheels are stored in the OS user-data storage. `STUDIO_CONFIG` is used to select which configuration file to use.

Direction banks are keyed by the model contents and runtime, so CPU, CUDA BF16, and CUDA NF4 each keep separate identities. The training manifests include the data and config hashes as well as the checkpoints used. The run records include the prompts and outputs - please review these before sharing.

The `studio seal` command is used to take a reviewed snapshot of the source, and `studio verify` can be used to check for any changes. A local seal is not the same as a publisher's signature, nor is it a security sandbox.

## Documentation

[Installation](docs/INSTALL.md) / [Quick start](docs/QUICKSTART.md) / [User guide](docs/USER_GUIDE.md) / [Data and permissions](docs/DATA_AND_PERMISSIONS.md) / [Hell lab](docs/HELL_MODE.md) / [Troubleshooting](docs/TROUBLESHOOTING.md) / [Architecture](docs/ARCHITECTURE.md) / [Validation](docs/VALIDATION.md) / [Readiness](docs/READINESS.md) / [Publishing](docs/PUBLISHING.md) / [Contributing](CONTRIBUTING.md) / [Security](SECURITY.md)

## License

The studio source code is released under the MIT license. The datasets used in the papers are subject to [their own licenses](paper/LICENSE). The base models, dependencies and data used have their own rights and are described in [third-party provenance](THIRD_PARTY.md).
