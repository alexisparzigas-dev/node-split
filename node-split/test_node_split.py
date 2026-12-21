import json
from pathlib import Path
import struct
import tempfile
import unittest

from node_split import balanced_ranges, memory_costs, memory_ranges, split, validate_ranges


class SplitTests(unittest.TestCase):
    def test_memory(self):
        plan = memory_ranges(100, [10] * 28, [800, 300])
        self.assertGreater(plan[0][1], 14)
        validate_ranges(28, plan, 2)
        with self.assertRaises(ValueError):
            memory_ranges(100, [10] * 28, [100, 100])
        for cut in (9, 11):
            with self.assertRaises(ValueError):
                validate_ranges(28, [(0, 10), (cut, 28)], 2)

    def test_uneven_layers(self):
        # Taking the first two layers would strand the smallest device.
        self.assertEqual(memory_ranges(0, [2, 1, 7, 1], [4, 2, 10]),
                         [(0, 1), (1, 2), (2, 4)])

    def test_reserve_boundary(self):
        self.assertEqual(memory_ranges(5, [80], [100]), [(0, 1)])
        with self.assertRaises(ValueError):
            memory_ranges(5, [81], [100])

    def test_invalid_costs(self):
        for shared, costs in [(-1, [1]), (0, [-1]), (0, [True])]:
            with self.assertRaises(ValueError):
                memory_ranges(shared, costs, [100])

    def test_readme_plan(self):
        self.assertEqual(memory_ranges(100, [10] * 28, [800, 300]),
                         [(0, 25), (25, 28)])

    def test_layer_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = dict(
                model_type="qwen3",
                num_hidden_layers=3,
                hidden_size=4,
                num_attention_heads=1,
                num_key_value_heads=1,
            )
            (root / "config.json").write_text(json.dumps(config))
            names = ["model.norm.weight"] + [f"model.layers.{i}.weight" for i in range(3)]
            header = {
                k: dict(dtype="U8", shape=[1], data_offsets=[i, i + 1]) for i, k in enumerate(names)
            }
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            (root / "model.safetensors").write_bytes(
                struct.pack("<Q", len(encoded)) + encoded + b"Nabc"
            )
            shared, costs = memory_costs({"layers": 3}, root)
            self.assertEqual(shared, 450_000_001)
            self.assertEqual(costs, [65537] * 3)
            split(root, root / "parts", 3, ranges=[(0, 2), (2, 3)])
            for rank, expected in enumerate([b"ab", b"c"]):
                part = root / "parts" / str(rank)
                self.assertEqual(
                    json.loads((part / "config.json").read_text())["num_hidden_layers"],
                    len(expected),
                )
                with (part / "model.safetensors").open("rb") as stream:
                    (size,) = struct.unpack("<Q", stream.read(8))
                    entries = json.loads(stream.read(size))
                    payload = stream.read()
                for i, byte in enumerate(expected):
                    a, b = entries[names[i + 1]]["data_offsets"]
                    self.assertEqual(payload[a:b], bytes([byte]))
                a, b = entries[names[0]]["data_offsets"]
                self.assertEqual(payload[a:b], b"N")

    def test_performance(self):
        shared, costs = 100_000_000, [40_000_000] * 36
        memories = [4_000_000_000] * 2
        equal = balanced_ranges(shared, costs, memories, [20, 20], [5, 5], [0, 0], [False, False])
        fast = balanced_ranges(shared, costs, memories, [60, 20], [5, 5], [0, 0], [False, False])
        hot = balanced_ranges(shared, costs, memories, [60, 20], [5, 5], [3, 0], [False, False])
        delayed = balanced_ranges(
            shared, costs, memories, [20, 20], [900, 5], [0, 0], [False, False]
        )
        constrained = balanced_ranges(
            shared, costs, [500_000_000, 4_000_000_000], [60, 20], [5, 5], [0, 0], [False, False]
        )
        assert equal == [(0, 18), (18, 36)]
        assert fast[0][1] > equal[0][1]
        assert hot[0][1] < fast[0][1]
        assert delayed[0][1] < equal[0][1]
        assert shared + sum(costs[: constrained[0][1]]) <= 500_000_000 * 0.85
        for plan in [equal, fast, hot, delayed, constrained]:
            assert plan[0][0] == 0 and plan[0][1] == plan[1][0] and plan[-1][1] == 36
        parallel = balanced_ranges(
            shared, costs, memories, [60, 20], [5, 5], [0, 0], [False, False], parallel=True
        )
        serial = balanced_ranges(shared, costs, memories, [60, 20], [5, 5], [0, 0], [False, False])

        def elapsed(plan):
            return sum(sum(costs[a:b]) / rate for (a, b), rate in zip(plan, [60, 20]))

        assert elapsed(serial) < elapsed(parallel)
        candidates = [[(0, cut), (cut, len(costs))] for cut in range(1, len(costs))]
        assert elapsed(serial) == min(map(elapsed, candidates))

    def test_experts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_text(
                json.dumps(
                    dict(
                        model_type="inkling2_loop",
                        text_config=dict(model_type="inkling2_loop_text", n_routed_experts=5),
                    )
                )
            )
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "chat_template.jinja",
            ):
                (source / name).write_text("{}")
            header = {}
            data = b""
            for key, shape, values in [
                (
                    "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
                    [5, 2, 1],
                    list(range(10)),
                ),
                ("language_model.model.norm.weight", [2], [71, 72]),
                ("vision_tower.weight", [1], [99]),
            ]:
                value = struct.pack("<" + "f" * len(values), *values)
                header[key] = dict(
                    dtype="F32", shape=shape, data_offsets=[len(data), len(data) + len(value)]
                )
                data += value
            encoded = json.dumps(header).encode()
            (source / "model.safetensors").write_bytes(
                struct.pack("<Q", len(encoded)) + encoded + data
            )
            for count in (1, 2, 3, 5):
                output = root / f"shards-{count}"
                split(source, output, 5, count)
                recovered = []
                for rank in range(count):
                    config = json.loads((output / str(rank) / "config.json").read_text())
                    first, last = rank * 5 // count, (rank + 1) * 5 // count
                    assert (config["node_expert_start"], config["node_expert_end"]) == (first, last)
                    with (output / str(rank) / "model.safetensors").open("rb") as f:
                        (n,) = struct.unpack("<Q", f.read(8))
                        entries = json.loads(f.read(n))
                        payload = f.read()
                    assert "vision_tower.weight" not in entries
                    for key, value in entries.items():
                        if key == "__metadata__":
                            continue
                        a, b = value["data_offsets"]
                        values = struct.unpack("<" + "f" * ((b - a) // 4), payload[a:b])
                        if ".switch_mlp." in key:
                            assert value["shape"] == [last - first, 2, 1]
                            recovered.extend(values)
                        else:
                            assert values == (71, 72)
                assert recovered == list(range(10))
