# NODE Split

Split a language model into **one Safetensors shard per device**. NODE Split
reads the weight headers, plans contiguous ranges and writes local weights
and configuration files. You can try the planner without model files or a GPU.

**Python 3.9+** · **Standard library only** · [MIT license](LICENSE)

## Quick start

```sh
git clone https://github.com/alexisparzigas-dev/node-split.git
cd node-split/node-split
python3 -m unittest -v
```

## Try a memory plan

```sh
python3 - <<'PY'
from node_split import memory_ranges

# All sizes in MiB for this example. The API only requires consistent units.
print(memory_ranges(shared=100, costs=[10] * 28, available=[800, 300]))
PY
```

The result is `[(0, 25), (25, 28)]`. Each end index is exclusive.

| Device | Free memory | Layers | Estimated load including shared data |
| --- | ---: | --- | ---: |
| 0 | 800 MiB | 0–24 | 350 MiB |
| 1 | 300 MiB | 25–27 | 130 MiB |

The planner reserves 15% of each device’s free memory and minimizes the
highest fraction used. Each device must receive at least one layer.

## Write layer shards

Run this from `node-split` with a trusted, dedicated local model directory
containing config.json, Safetensors weights and tokenizer assets.

```python
import json
from pathlib import Path
from node_split import memory_costs, memory_ranges, split

source = Path("my-model")
config = json.loads((source / "config.json").read_text())
total = config.get("text_config", config)["num_hidden_layers"]
shared, costs = memory_costs({"layers": total}, source)
available = [4_000_000_000, 3_000_000_000]  # replace with free bytes in rank order
plan = memory_ranges(shared, costs, available)
split(source, Path("shards"), total, workers=len(plan), ranges=plan)
```

Use a fresh output directory with an existing parent. Each numbered folder
contains a local configuration, model.safetensors and supporting files.
Layer indices restart at zero. Shared text weights are copied to every rank.
The layer writer also copies auxiliary JSON, TXT and Jinja files, so keep
unrelated files out of the source directory. Retain the plan for your runtime.

## Choosing a split

- `layer_ranges(total, workers)` divides by count. This is the default when
  calling `split` without a plan. It does not check device memory.
- `memory_ranges(shared, costs, available)` uses estimated per-layer costs.
  For text models the estimate includes cache space and a fixed 450 MB
  allowance per rank. Actual peak memory varies. Use non-negative integer costs and
  positive integer capacities in the same unit. Dynamic programming finds
  an optimal split for the given device order, even with uneven layers.
- `balanced_ranges(shared, costs, available, scores, latencies, thermals, low_power, parallel=False)`
  takes one entry per device in the same order. Supply positive relative
  throughput scores, latency in milliseconds, thermal levels 0–3 and power-saving
  flags. Serial mode minimizes estimated total time with the slowest stage
  as a tie-breaker. Parallel mode targets the slowest participant.
- For Inkling 2 loop models, pass the routed expert count as `total` to
  `split`. The writer slices switch_mlp tensors along their first axis
  and replicates shared language weights. Use parallel mode for expert
  planning with per-expert costs and shared memory supplied separately.

This release covers offline partitioning for the model layouts handled in
[node_split.py](node-split/node_split.py). It excludes the app, networking,
inference runtime and model weights. Tests use synthetic tensors.

## Contributing

Run the quick-start tests before opening a pull request. For planner bugs,
include costs, available memory in device order and the expected ranges.
Use synthetic tensors for writer tests. Keep model weights and private
configuration files out of issues and commits.

Model licenses apply separately.
