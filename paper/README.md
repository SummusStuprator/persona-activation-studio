# Pain Axis datasets

This is the directory for the dataset subset used by Studio in "The Pain Axis: LLMs Represent Self-Directed Harm and Act to Relieve It", a paper by Valen Tagliabue, Leonard Dung, and Cameron Berg.

Source: https://github.com/valen-research/Pain-axis
Paper: https://arxiv.org/abs/2609.16247

The files included are: sentence contrasts, sadness controls, self/other scenarios, self-medication scenarios, training pairs, and the 50 neutral steering prompts. The neutral-prompt file also includes information about what commit it came from, the hash of the original file, and its license.

The local experiments conducted by Studio are in `workshop_v2/paper_reproduction.py`. We did not include the upstream training scripts and model result bundles here; they can be found in the upstream repository.

License and attribution: [LICENSE](LICENSE).
