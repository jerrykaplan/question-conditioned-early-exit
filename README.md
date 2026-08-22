# Question-Conditioned Early Exit

Code, prompt sets, and results for:

**One Size Does Not Fit All: Setting Inference Depth from the Questions a Deployment Actually Asks**
Jerry Kaplan, Stanford University

## What this is

A transformer language model is trained to respond to any prompt, but each deployment
sees only a narrow range of them. This work measures how much computation per token a
deployment can avoid when the range of prompts is known in advance, using early exit:
a small trained readout attached to an intermediate layer proposes a token, and a
confidence test decides whether to emit it or run the remaining layers.

Models are frozen. No retraining, no human-labeled data — the model's own outputs on
ordinary traffic supply all supervision.

## Layout

```
code/      pipeline.py       recording, readout fitting, threshold sweeps,
                             closed-loop generation, scoring
           arith_acc.py      arithmetic answer-accuracy measurement
           mac_timing.py     elapsed-time measurement on Apple silicon
           run_all.sh        end-to-end run for one model
           setup_runpod.sh   environment check

prompts/   the seven corpora (60 prompts each), plus the disjoint
           arithmetic test set with its answer key

results/   sweep_{model}_L{depth}.json   per-corpus acceptance, exit rates at ten
                                         thresholds, global-vs-calibrated comparison,
                                         confidence-signal comparison, reliability
           scores_{model}.json           closed-loop perplexity, exit rate, speedup,
                                         coherent output length, arithmetic accuracy
           depths_{model}.json           exit depths used
```

Model keys: `q05` = Qwen2.5-0.5B-Instruct, `q15` = Qwen2.5-1.5B-Instruct,
`q7` = Qwen2.5-7B-Instruct, `l8` = Llama-3.1-8B-Instruct.

## Reproducing the measurements

Requires a GPU with 24 GB or more for the 7B and 8B models, and a Hugging Face token
with Llama access accepted if you want the Llama results.

```
pip install --upgrade transformers accelerate safetensors
./setup_runpod.sh                    # reports torch version and GPU
python3 pipeline.py preflight q7     # verifies the generator on this architecture
./run_all.sh q7 60 200 12            # record, fit, sweep, generate, score
```

The preflight check is worth running first on any new architecture: it requires that
the mixed-depth generator, when forced to run the full network at every token,
reproduces ordinary greedy decoding exactly. It takes under a minute and catches
architecture incompatibilities before hours of recording.

Arithmetic accuracy, on the disjoint test set:

```
python3 arith_acc.py q7 14 400            # unmodified model and both thresholds
```

Elapsed time on Apple silicon:

```
python3 mac_timing.py 5 150
```

## Notes

Recording writes the residual stream at every layer for every generated token, which
is roughly 10-20 GB per model for the full seven corpora. These files are not included
here; the scripts regenerate them. Everything needed to reproduce the reported numbers
from those recordings is in `results/`.

Generation uses greedy decoding with the repetition penalty disabled. The Qwen models
ship with a repetition penalty of 1.1 enabled by default, which overrides the model's
highest-scoring token at roughly one position in five; leaving it on would make the
recorded token something other than the model's own top choice.

## License

MIT
