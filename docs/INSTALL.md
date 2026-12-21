# Installation

## Python environment

Create and activate a virtual environment with Python 3.11-3.13 (Python 3.12 is used for the pinned set of core dependencies).

The Windows/Linux versions are tested with the release CI. The macOS version is not part of that matrix. To train with CUDA you need an NVIDIA GPU and a supported CUDA platform. Without a GPU you can start with the core UI/demo.

```bash
python -m pip install -e .
studio init
studio check
```

For Python 3.12, the command to use is `python -m pip install -c constraints/core.txt -e .`. The release wheels contain the application resources, so you can install a wheel in the usual way and then run `studio init`; the wheel's state will default to your operating system's user data directory.

## Native GGUF backend

You'll need Git, CMake 3.24 or newer, and a C++17 compatible compiler. On Windows, this would be the Visual Studio 2022 Build Tools, with the "Desktop development with C++" option. NVIDIA also requires the CUDA toolkit and `nvcc` on your PATH.

```bash
studio native --jobs 2
studio native --cuda --jobs 2
```

The builder gets llama.cpp at revision `c0bc8591e8815c63cb01dd3f051a8b0df02501c9`, builds it with shared CPU/CUDA backends, checks that the resulting library set is valid, and then swaps out the installed runtime for the backup "rollback" version. You can override which GPU(s) to target with `--architectures`; by default it will target whatever GPU is available on your local machine. You can also specify which CUDA toolkit to use with `--cuda-root`.

`STUDIO_NATIVE_RUNTIME` - Choose a pre-built runtime from outside. The hashes of its binaries will be included in the direction-bank's identity.

## Persona environments

```bash
python -m pip install -e ".[persona]"
python -m pip install -e ".[persona-cuda]"
python -m pip install -e ".[train]"
python -m pip install -e ".[scrape]"
```

`persona` itself supports BF16 on CPU and CUDA. `persona-cuda` adds support for NF4 (via bitsandbytes) on CUDA. You should install a CUDA-enabled version of PyTorch before installing the CUDA extras. The training code uses NF4 and thus requires CUDA, but the tiny demo can be trained on the CPU.

The core install doesn't include these extras or model weights. To install with the extras (e.g., for a wheel install) you can do `python -m pip install "persona-activation-studio[persona] @ file:///ABSOLUTE/PATH/TO/THE.whl"` (with a valid local file URI for your wheel); from a source checkout, use the commands above. It doesn't need to be published on PyPI.

How much VRAM/RAM you need depends on the size of the model, the precision (e.g. BF16, NF4) you're using, the context length, and your training settings. Just the BF16 weights for the model would take up about two bytes per parameter, but then you'd also need additional space for running/training the model. NF4 would save some space for the weights, but you'd still need space for activations, optimizer states, etc. There isn't a hard minimum amount of hardware that will guarantee it will work. Check what device/precision Studio is actually using to validate your setup.

To use a separate training environment, set `[python].executable` in `studio.toml`. Set `python` in `persona-sources.json` for adapter inference. Both environments must be able to import Studio.

## Configuration

`STUDIO_HOME` is the path to the writable root directory for data. `STUDIO_CONFIG` is the path to a TOML configuration file. Other paths in the `[paths]` section of the config file are relative to this data root and workspace. `persona-sources.json` is used to specify the roots of external models/projects and the local HF cache. `OLLAMA_MODELS` and `HF_HOME` can be used to override where models are cached.

```toml
[runtime]
port = 8899
cpu_threads = 4

[python]
# executable = "/path/to/venv/bin/python"
```

To check that you have the prerequisites for GGUF, run `studio doctor --require core --require native`. If you also want to check the training environment, add `--require train` to the command. The `studio app` command will bind to localhost.

The `studio doctor --require scrape` command only checks that the optional module and database are present, not that you can actually authenticate with X. See the data permissions documentation (DATA_AND_PERMISSIONS.md) before you start collecting or training on X data. And see the troubleshooting documentation (TROUBLESHOOTING.md) if your setup doesn't work.
