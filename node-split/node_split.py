"""NODE model partitioning and Safetensors shard writer."""

from fractions import Fraction
import json
import re
import shutil
import struct

WEIGHTS = "model.safetensors"
TEXT_TYPES = {"qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen4_moe", "smollm3"}
PART = re.compile(r"model\.layers\.(\d+)\.")


def layer_ranges(total, workers):
    if not isinstance(workers, int) or not 1 <= workers <= total:
        raise ValueError(f"Wähle zwischen 1 und {total} Rechengeräten für dieses Modell.")
    return [(rank * total // workers, (rank + 1) * total // workers) for rank in range(workers)]


def validate_ranges(total, ranges, workers):
    if (
        len(ranges) != workers
        or not ranges
        or any(len(pair) != 2 or any(type(n) is not int for n in pair) for pair in ranges)
        or ranges[0][0] != 0
        or ranges[-1][1] != total
        or any(not 0 <= first < last <= total for first, last in ranges)
        or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:]))
    ):
        raise ValueError("Der Modellplan ist unvollständig oder überlappt.")
    return [tuple(pair) for pair in ranges]


def canonical_key(key):
    for prefix in ("model.language_model.", "language_model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            if not key.startswith(("model.", "lm_head.")):
                key = "model." + key
            break
    if key.startswith(("visual.", "model.visual.", "vision_tower.", "mtp.", "model.mtp.")):
        return None
    return key


def cache_bytes(config, index):
    text = config.get("text_config", config)
    types = text.get("layer_types") or ["full_attention"] * text["num_hidden_layers"]
    if types[index] == "linear_attention":
        heads = text["linear_num_value_heads"]
        key, value = text["linear_key_head_dim"], text["linear_value_head_dim"]
        conv = (
            (2 * text["linear_num_key_heads"] * key + heads * value)
            * max(0, text["linear_conv_kernel_dim"] - 1)
            * 2
        )
        return heads * key * value * 4 + conv
    return (
        2
        * 4096
        * text["num_key_value_heads"]
        * text.get("head_dim", text["hidden_size"] // text["num_attention_heads"])
        * 2
    )


def header_costs(config, header, total):
    shared, costs = 450_000_000, [0] * total
    for key, tensor in header.items():
        if key == "__metadata__":
            continue
        key = canonical_key(key)
        if key is None:
            continue
        start, end = tensor["data_offsets"]
        match = PART.match(key)
        if match:
            index = int(match[1])
            if index >= total:
                raise ValueError("Modellschicht außerhalb des Plans.")
            costs[index] += end - start
        else:
            shared += end - start
    if not all(costs):
        raise ValueError("Modellschichten fehlen im Speicherplan.")
    return shared, [cost + cache_bytes(config, i) for i, cost in enumerate(costs)]


def memory_costs(model, directory):
    """Weights plus conservative runtime/cache allowance, never a promise of peak memory."""
    if model.get("architecture") == "inkling2":
        return model["sharedMemory"], [
            ((model["expertBytes"] + model["layers"] - 1) // model["layers"])
        ] * model["layers"]
    config = json.loads((directory / "config.json").read_text())
    tensors = {}
    for location in directory.glob("*.safetensors"):
        with location.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if not 0 < length < 8 * 1024 * 1024:
                raise ValueError("Ungültiger Safetensors-Header.")
            header = json.loads(stream.read(length))
        tensors.update(header)
    return header_costs(config, tensors, model["layers"])


def memory_ranges(shared, costs, available):
    """Minimize the largest fraction of free memory used, with contiguous ranges."""
    if (
        not available
        or len(available) > len(costs)
        or any(type(n) is not int or n <= 0 for n in available)
    ):
        raise ValueError("Ungültige Speicherangabe der Rechengeräte.")
    if any(type(n) is not int or n < 0 for n in (shared, *costs)):
        raise ValueError("Memory costs must be non-negative integers.")

    # For each reachable prefix keep its lowest peak utilization. Future
    # ranks depend only on the prefix length, so other plans can be dropped.
    total = len(costs)
    best = {0: Fraction(0)}
    parents = []
    for rank, free in enumerate(available):
        budget = free * 85 // 100
        remaining = len(available) - rank - 1
        peaks, cuts = {}, {}
        for start, peak in best.items():
            size = shared
            for stop in range(start + 1, total - remaining + 1):
                size += costs[stop - 1]
                if size > budget:
                    break
                if remaining == 0 and stop != total:
                    continue
                candidate = max(peak, Fraction(size, free))
                if stop not in peaks or candidate < peaks[stop]:
                    peaks[stop] = candidate
                    cuts[stop] = start
        parents.append(cuts)
        best = peaks

    if total not in best:
        raise ValueError("No contiguous split fits the device memory budgets.")
    ranges = []
    stop = total
    for cuts in reversed(parents):
        start = cuts[stop]
        ranges.append((start, stop))
        stop = start
    return validate_ranges(total, ranges[::-1], len(available))


def split(directory, output, total, workers=2, ranges=None):
    original = json.loads((directory / "config.json").read_text())
    ranges = validate_ranges(total, ranges or layer_ranges(total, workers), workers)
    if original.get("model_type") == "inkling2_loop":
        return split_experts(directory, output, original, ranges, total)
    text = original.get("text_config", original)
    if original["model_type"] not in TEXT_TYPES or text["num_hidden_layers"] != total:
        raise ValueError("Das Modell passt nicht zum Schichtplan.")
    tensors = {}
    metadata = {}
    for location in sorted(directory.glob("*.safetensors")):
        with location.open("rb") as source:
            (header_size,) = struct.unpack("<Q", source.read(8))
            if not 0 < header_size < 8 * 1024 * 1024:
                raise ValueError("Ungültiger Safetensors-Header.")
            header = json.loads(source.read(header_size))
            origin = source.tell()
            size = location.stat().st_size - origin
        metadata = header.pop("__metadata__", metadata)
        for key, value in header.items():
            start, end = value["data_offsets"]
            normalized = canonical_key(key)
            if not 0 <= start <= end <= size or (normalized is not None and normalized in tensors):
                raise ValueError("Doppelte Tensoren oder ungültige Tensor-Position.")
            if normalized is not None:
                tensors[normalized] = (location, origin + start, end - start, value)
    required = sum(
        length
        for key, (_, _, length, _) in tensors.items()
        for first, stop in ranges
        if local_key(key, first, stop) is not None
    )
    if shutil.disk_usage(output.parent).free < required + 1_000_000_000:
        raise ValueError("Zu wenig Speicherplatz für die gewählte Geräteaufteilung.")
    for rank, (first, stop) in enumerate(ranges):
        target = output / str(rank)
        target.mkdir(parents=True)
        config = shard_config(original, first, stop)
        for field in ("quantization", "quantization_config"):
            if isinstance(config.get(field), dict):
                config[field] = {
                    new: value
                    for key, value in config[field].items()
                    if (new := local_key(key, first, stop)) is not None
                }
        (target / "config.json").write_text(json.dumps(config))
        for path in directory.iterdir():
            if (
                path.is_file()
                and path.name != "config.json"
                and not path.name.startswith("model.")
                and path.suffix in {".json", ".txt", ".jinja"}
            ):
                shutil.copyfile(path, target / path.name)
        selected = {"__metadata__": metadata or {"format": "mlx"}}
        copies, offset, counts = [], 0, set()
        for key, (location, start, length, value) in sorted(tensors.items()):
            new = local_key(key, first, stop)
            if new is None:
                continue
            layer = PART.match(key)
            if layer:
                counts.add(int(layer[1]))
            selected[new] = {**value, "data_offsets": [offset, offset + length]}
            copies.append((location, start, length))
            offset += length
        if counts != set(range(first, stop)):
            raise ValueError("Mindestens eine Modellschicht fehlt.")
        encoded = json.dumps(selected, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with (target / WEIGHTS).open("wb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            for location, start, remaining in copies:
                with location.open("rb") as source:
                    source.seek(start)
                    while remaining:
                        data = source.read(min(remaining, 1024 * 1024))
                        if not data:
                            raise ValueError("Die Modelldatei ist abgeschnitten.")
                        stream.write(data)
                        remaining -= len(data)


def local_key(key, first, stop):
    key = canonical_key(key)
    if key is None:
        return None
    match = PART.match(key)
    if not match:
        return key
    layer = int(match[1])
    return f"model.layers.{layer - first}." + key[match.end() :] if first <= layer < stop else None


def shard_config(original, first, stop):
    config = json.loads(json.dumps(original))
    kind = config["model_type"]
    if kind in {"qwen3_5", "qwen3_5_text"}:
        text = config.get("text_config", config)
        config = {
            **text,
            "model_type": "qwen3_5_text",
            **{
                k: original[k]
                for k in (
                    "quantization",
                    "quantization_config",
                    "eos_token_id",
                    "bos_token_id",
                    "pad_token_id",
                )
                if k in original
            },
        }
    text = config.get("text_config", config)
    total = text["num_hidden_layers"]
    if kind == "qwen3_moe":
        if text.get("decoder_sparse_step", 1) != 1:
            raise ValueError("Dieses MoE-Modell benötigt einen abweichenden Schichtplan.")
        text["mlp_only_layers"] = [
            i - first for i in text.get("mlp_only_layers", []) if first <= i < stop
        ]
    types = text.get("layer_types")
    if types is None and kind in {"qwen3_5", "qwen3_5_text", "qwen4_moe"}:
        interval = text.get("full_attention_interval", 4)
        types = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(total)
        ]
    if types is not None:
        text["layer_types"] = [
            "full_attention" if kind == "qwen4_moe" and t == "indexed_attention" else t
            for t in types[first:stop]
        ]
    if kind == "qwen4_moe":
        selected = [
            (ordinal, i)
            for ordinal, i in enumerate(text.get("ple_layer_ids", []))
            if first < i <= stop
        ]
        text["ple_layer_ids"] = [i - first for _, i in selected]
        text["node_ple_indices"] = [ordinal for ordinal, _ in selected]
    if kind == "smollm3":
        interval = text.get("no_rope_layer_interval", 4)
        schedule = text.get("no_rope_layers") or [
            0 if (i + 1) % interval == 0 else 1 for i in range(total)
        ]
        text["no_rope_layers"] = schedule[first:stop]
    text["num_hidden_layers"] = stop - first
    config["node_runtime_version"] = 2
    return config


def split_experts(directory, output, config, ranges, total):
    """Replicate attention/loop weights and partition only the routed experts; no ML runtime."""
    text = config["text_config"]
    if text["n_routed_experts"] != total or text["model_type"] != "inkling2_loop_text":
        raise ValueError("Das Modell passt nicht zum Expertenplan.")
    entries = {}
    sizes = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4}
    for location in sorted(directory.glob("model*.safetensors")):
        with location.open("rb") as source:
            (count,) = struct.unpack("<Q", source.read(8))
            if not 0 < count < 8 * 1024 * 1024:
                raise ValueError("Ungültiger Safetensors-Header.")
            header = json.loads(source.read(count))
            origin = source.tell()
        for key, value in header.items():
            if not key.startswith("language_model."):
                continue
            start, end = value["data_offsets"]
            shape = value["shape"]
            length = sizes.get(value["dtype"], 0)
            if not shape or not length or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError("Ungültige Inkling-Tensorform.")
            for n in shape:
                length *= n
            if (
                key in entries
                or end - start != length
                or not 0 <= start < end <= location.stat().st_size - origin
            ):
                raise ValueError("Ungültiger Inkling-Tensorbereich.")
            if ".switch_mlp." in key and (len(shape) != 3 or shape[0] != total):
                raise ValueError("Die Inkling-Experten sind unvollständig.")
            entries[key] = (location, origin + start, length, value)
    if not entries:
        raise ValueError("Inkling-Sprachgewichte fehlen.")
    shared = sum(n for k, (_, _, n, _) in entries.items() if ".switch_mlp." not in k)
    experts = sum(n for k, (_, _, n, _) in entries.items() if ".switch_mlp." in k)
    if shutil.disk_usage(output.parent).free < shared * len(ranges) + experts + 1_000_000_000:
        raise ValueError("Zu wenig Speicherplatz für die Inkling-Geräteanteile.")
    assets = [
        n
        for n in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        )
        if (directory / n).is_file()
    ]
    for rank, (first, stop) in enumerate(ranges):
        target = output / str(rank)
        target.mkdir(parents=True)
        (target / "config.json").write_text(
            json.dumps({**config, "node_expert_start": first, "node_expert_end": stop})
        )
        for name in assets:
            shutil.copyfile(directory / name, target / name)
        selected = {"__metadata__": {"format": "mlx"}}
        copies, offset = [], 0
        for key, (location, start, length, value) in sorted(entries.items()):
            shape = value["shape"]
            if ".switch_mlp." in key:
                stride = length // total
                start += first * stride
                length = (stop - first) * stride
                shape = [stop - first, *shape[1:]]
            selected[key] = {**value, "shape": shape, "data_offsets": [offset, offset + length]}
            copies.append((location, start, length))
            offset += length
        encoded = json.dumps(selected, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with (target / WEIGHTS).open("wb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            for location, start, remaining in copies:
                with location.open("rb") as source:
                    source.seek(start)
                    while remaining:
                        data = source.read(min(remaining, 1024 * 1024))
                        if not data:
                            raise ValueError("Inkling-Datei ist abgeschnitten.")
                        stream.write(data)
                        remaining -= len(data)


def balanced_ranges(
    shared, costs, available, scores, latencies, thermals, low_power, parallel=False
):
    """Minimize serial token time, or the slowest parallel stage, within memory limits."""
    if not all(type(v) in (float, int) and 0 < v <= 1_000_000 for v in scores):
        raise ValueError("Ungültige Leistungsmessung.")
    count = len(available)
    if not all(len(values) == count for values in (scores, latencies, thermals, low_power)):
        raise ValueError("Unvollständige Gerätemessung.")
    memory_ranges(shared, costs, available)  # Reject impossible groups before optimizing time.
    speed = [
        score * (1, 0.85, 0.55, 0.3)[heat] * (0.7 if saving else 1)
        for score, heat, saving in zip(scores, thermals, low_power)
    ]
    budgets = [int(value * 0.85) for value in available]
    reference_bytes = 4096 * 4096 * 4 * 12
    if not parallel:
        # A token visits every stage in sequence: minimize total time, not the slowest stage.
        prefix = [0]
        for cost in costs:
            prefix.append(prefix[-1] + cost)
        states = {0: (0.0, 0.0, [])}
        for rank, (budget, rate, delay) in enumerate(zip(budgets, speed, latencies)):
            next_states = {}
            for start, (elapsed, longest, ranges) in states.items():
                for stop in range(start + 1, len(costs) - (count - rank - 1) + 1):
                    weight = prefix[stop] - prefix[start]
                    if shared + weight > budget:
                        break
                    duration = weight / reference_bytes / rate + delay / 1000
                    candidate = (
                        elapsed + duration,
                        max(longest, duration),
                        ranges + [(start, stop)],
                    )
                    previous = next_states.get(stop)
                    if previous is None or tuple(round(x, 9) for x in candidate[:2]) < tuple(
                        round(x, 9) for x in previous[:2]
                    ):
                        next_states[stop] = candidate
            states = next_states
        if len(costs) not in states:
            raise ValueError("Kein passender Leistungsplan gefunden.")
        return validate_ranges(len(costs), states[len(costs)][2], count)

    def fit(target):
        ranges, start = [], 0
        for rank, (budget, rate, delay) in enumerate(zip(budgets, speed, latencies)):
            limit = len(costs) - (count - rank - 1)
            stop, size, duration = start, shared, delay / 1000
            while stop < limit and size + costs[stop] <= budget:
                step = costs[stop] / reference_bytes / rate
                if duration + step > target:
                    break
                size += costs[stop]
                duration += step
                stop += 1
            if stop == start:
                return None
            ranges.append((start, stop))
            start = stop
        return ranges if start == len(costs) else None

    low, high = 0.0, sum(costs) / reference_bytes / min(speed) + max(latencies) / 1000 + 1
    for _ in range(60):
        middle = (low + high) / 2
        if fit(middle) is None:
            low = middle
        else:
            high = middle
    result = fit(high)
    if result is None:
        raise ValueError("Kein passender Leistungsplan gefunden.")
    return validate_ranges(len(costs), result, count)
