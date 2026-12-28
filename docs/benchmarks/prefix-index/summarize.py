"""Print the tables in docs/BENCHMARKS.md from the raw run-*.jsonl rows."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

rows = [json.loads(line) for path in sorted(Path(__file__).parent.glob('run-*.jsonl'))
        for line in path.read_text().splitlines()]


def spread(values, digits=0):
    return f'{median(values):,.{digits}f} ({min(values):,.{digits}f}–{max(values):,.{digits}f})'


latency = defaultdict(lambda: defaultdict(list))
metadata = {}
for r in rows:
    if r['experiment'] == 'latency':
        latency[r['shape'], r['cached_prefixes'], r['operation']][r['index']] += r['ns_per_op']
        metadata[r['shape'], r['cached_prefixes'], r['index']] = r['metadata_bytes'] / r['cached_prefixes']
print('ns per operation: median (min–max) of every repeat in every run\n')
print('| Prompts | Cached prefixes | Operation | Linear scan | Radix | Scan ÷ radix |')
print('| --- | ---: | --- | ---: | ---: | ---: |')
for (shape, count, op), by in latency.items():
    ratio = median(by['scan']) / median(by['radix'])
    print(f"| {shape} | {count:,} | {op} | {spread(by['scan'])} | {spread(by['radix'])} | {ratio:,.1f} |")
print('\nmetadata bytes per cached prefix\n')
print('| Prompts | Cached prefixes | Linear scan | Radix |\n| --- | ---: | ---: | ---: |')
for shape, count in dict.fromkeys((k[0], k[1]) for k in metadata):
    print(f"| {shape} | {count:,} | {metadata[shape, count, 'scan']:.0f} | {metadata[shape, count, 'radix']:.0f} |")

traces = defaultdict(list)
for r in rows:
    if r['experiment'] == 'trace':
        traces[r['workload'], r['index']].append(r)
print('\ntraces: median (min–max) over seeds and runs\n')
print('| Workload | Index | Prompt tokens reused % | Reused tokens | Live payload KiB | Allocated payload KiB | Metadata KiB | Index µs/request | Total µs/request |')
print('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
for (workload, index), rs in traces.items():
    kib = lambda key: f"{median(r[key] for r in rs) / 1024:,.0f}"
    us = lambda key: spread([r[key] / r['requests'] for r in rs], 1)
    print(f"| {workload} | {index} | {spread([100 * r['token_hit_rate'] for r in rs], 1)} | {median(r['reused_tokens'] for r in rs):,} "
          f"| {kib('peak_live_payload_bytes')} | {kib('peak_allocated_payload_bytes')} | {kib('peak_metadata_bytes')} | {us('index_us')} | {us('total_us')} |")
