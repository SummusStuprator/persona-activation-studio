# Validation

## Software

`studio check` sets up separate directories for state, cache, model-store and lock. Then it runs the unit tests, as well as profile/hash checks, cache recovery, recipe checks and all 14 UI routes. This command is invoked by the package workflow after a normal wheel installation, from outside the checkout.

```bash
python -m build
python -m pip install dist/BUILD.whl
studio init
studio check
studio demo
studio seal
studio verify
```

## Native runtime

You can build using `studio native` or `studio native --cuda`. Then `studio doctor --require native` will load those libraries and report back the native identity. The native CPU CI job builds from the packaged bridge sources.

`tests/native_fleet_smoke.py --model NAME --output FILE` will run generation, intervention and reset checks. You can also specify `--gpu-layers N` to test with an explicit offload split.

## Persona runtime

```bash
python tests/persona_fleet_smoke.py --model NAME --device CPU --output cpu.json
python tests/persona_fleet_smoke.py --model NAME --device CUDA --precision bf16 --output bf16.json
python tests/persona_fleet_smoke.py --model NAME --device CUDA --precision nf4 --output nf4.json
```

These tests use the locally selected adapter and check that generation, storage-precision injection error, and reset logits work as expected. The results of the tests include which device was actually used, the precision, the ABI, and the hashes of the sources.

## Training and benchmark

The test `tests/optimizer_resume_smoke.py` is a comparison between a tiny LoRA run that gets interrupted and then resumed, and one that doesn't get interrupted. The test `tests/qlora_gpu_smoke.py` exercises the NF4 loader and the production trainer on CUDA. And `studio demo --train` creates the local fixture to benchmark against.

You can run `studio benchmark --model-root PATH --only MODEL --output-root RESULTS` to get the baseline and adapted generations, held-out NLL, and reports. Then you can run it again with the same identity to resume the result set. If you change the sampler/data/model/code you need a new output directory.

The file `tests/ui_persona_cuda_smoke.py` tests the action of actually loading the sidebar. The file `tests/persona_direction_smoke.py` tests fitting a direction, then reloading its bank, and generating CUDA NF4 under that direction's control. Both take `--model NAME --output FILE` as arguments.
