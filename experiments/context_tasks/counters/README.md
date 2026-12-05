# One Mistral forward on an H100

This counter measurement used the first synthetic receipt in the development panel. Both prompts are included as frozen Mistral token IDs in `inputs.json`. The full prompt has 3,831 tokens and the task-aware selection has 2,082. Each arm runs the same 40-layer BF16 model, batch size one, with the KV cache disabled.

Once the experiment dependencies and local model manifest described in the repository README are in place, check the prompt hashes from the repository root:

```bash
python experiments/context_tasks/counters/collect.py --gpu 0 --check-only
```

To take a new measurement, use a Linux host with an H100 and a user account that can read NVIDIA performance counters. Set `--ncu` to the installed Nsight Compute executable if it is outside PATH. The experiment used Nsight Compute 2025.1.1.

```bash
python experiments/context_tasks/counters/collect.py --gpu 0 --scope whole
```

The collector profiles the NVTX range named `measure` after an uncounted warm-up. It checks the first output token against the original run. The reported BF16-input, FP32-accumulating tensor-operation count fell from 177,621,056,880,640 to 95,730,123,407,360, a 46.10% reduction on this forward. The calculated matrix FLOP reduction for the same forward was 46.33%. The full-request figures in the paper accumulate matrix work across all observed generation steps.
