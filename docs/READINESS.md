# Verification records

## 0.3.4 — 24 September 2026

Windows/Python 3.12: 80 regression tests and all 14 model-free UI routes passed from both source and a regular wheel installation outside the checkout. Checks include local-export dataset construction, input validation, archive/history regressions and documentation links. Dependency consistency, the offline dataset demo and source sealing also passed. Artifact hashes and source identity are recorded in `release.json`.

The audit performed on release consists of scanning the tracked files, the contents of the distribution, and the locally accessible Git history for patterns that correspond to private files, credentials and workstation paths. A pass on this pattern scan does not of course prove the absence of all possible private data.

The [0.3.3 hosted workflow](https://github.com/SummusStuprator/persona-activation-studio/actions/runs/35859676895) has completed all six Windows/Linux Python jobs, as well as the Linux native build and Release gate, for commit `c57cd2d64f12516370ab12107eea01f0194ef21e`. A successful hosted matrix is also required for the 0.3.4 release.

The Real X collection, along with its full persona training and CUDA/model inference, was not re-run for version 0.3.4. The hardware/model records below are from previous runs. The numerical algorithms for training/steering the model are unchanged. What has changed is the way the model-store is searched, inputs are validated, and some wording in the documentation/UI. Also changed are some package metadata/resources and the way the release is audited. None of this software verification constitutes a new scientific result related to pain.

## Release CI

The `release.json` commit records the release. The associated GitHub Actions run has the installed-wheel results for Windows/Linux and Python 3.11-3.13, as well as the Linux CPU-native build and the aggregate Release gate.

## 0.3.2 — 23 September 2026

Windows - 59 regressions and 14 UI routes passed. Ubuntu 22.04 / Python 3.13 - The installed wheel passed 59 regressions and 14 UI routes. The native CUDA generation/intervention/reset test and the actual CUDA NF4 persona sidebar load passed on the Windows test machine.

The changes in 0.3.3 are limited to packaging, CI, release checks and documentation. None of the files in the numerical backends have changed since 0.3.2.

## 0.3.0

Executed on 22 September 2026.

| Component | Executed check | Result |
|---|---|---|
| Windows / Python 3.12 | Fresh wheel install outside the checkout; init, checks, demo, seal, verify, dependency consistency | Passed |
| Linux / Python 3.13 | Fresh wheel install and 45 regression tests | Passed |
| Linux native | CPU bridge compiled from packaged sources; Llama 3.2 1B generation, injection, reset | Passed |
| Windows native | Primary CUDA runtime; Llama 3.2 1B generation, injection, reset | Passed |
| Persona CPU | Qwen3 1.7B adapter; generation, injection, reset | Passed |
| Persona CUDA BF16 | Qwen3 1.7B adapter; generation, injection, reset | Passed |
| Persona CUDA NF4 | Qwen3 4B adapter; generation, injection, reset | Passed |
| Persona Auto | Selected CUDA NF4 for the 4B adapter | Passed |
| CUDA direction fitting | Fit 40 text examples, reload the bank, generate 26 tokens under a control; zero excess rounding error | Passed |
| Demo | Local dataset and two-step tiny Qwen2 LoRA training | Passed |
| Benchmark | Base and adapter generations, two held-out examples, NLL, JSON/CSV/HTML export | Passed |
| Source seal | Changed contents detected even with unchanged file size and timestamp | Passed |
| Persona UI | Actual Load persona model action with CUDA NF4 | Passed |
| Optimizer recovery | Resumed step 2 to step 4; final adapter weights identical | Passed |
| GPU trainer | Two NF4 optimizer steps across 14 quantized layers | Passed |
| Model-free UI | All 14 destinations | Passed |

The Windows CUDA environment for this results in Torch 2.11.0+cu128, Transformers 4.57.1, PEFT 0.19.1 and bitsandbytes 0.50.0 on an RTX 5070 Laptop GPU. The CPU, CUDA BF16 and CUDA NF4 records keep their own separate runtime identities.

The release process generates, for each of Python 3.11, 3.12 and 3.13, a Windows and a Linux (CPU native) package. The commands used locally, and the steps performed in the hosted workflow, are documented separately.
