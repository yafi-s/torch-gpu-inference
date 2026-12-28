# Lossless projection metadata packing

Calling [`Q4Linear.compact_()`](../torch_gpu/linear.py) on the four projections
in each of Qwen2.5-14B's 48 layers reduces their combined tensor payload by
**147.65625 MiB**, from 6,693.75 to 6,546.09375 MiB. This is a shape-based
calculation. Actual free device memory also depends on the allocator, streamed
layer count, embeddings, vocabulary head, attention cache and workspaces.

## Layout

An 8-output by 128-input tile contains 512 bytes of packed weights in either
layout. Each of its eight output rows needs a 16-bit scale and 4-bit zero point.
The standard layout stores these in eight 32-bit words. The compact layout
uses five words, reducing metadata from 32 to 20 bytes per tile, or 37.5%.

| Compact word | Low to high bits |
| --- | --- |
| 0 through 3 | FP16 scale bits of row `2i`, then row `2i+1`, for word `i` |
| 4 | Zero points in logical row order, row `i` at bit offset `4i` |

The standard zero field is the FP16 bit pattern `0x6400 + zero`. Its low
nibble holds the exact code. The compact reader recovers the biased zero
with integer operations and preserves the original scale bits. An unused
all-zero padding row has scale zero and code zero. Its output is discarded.
No requantization or arithmetic change is involved.

The [pack kernel](../torch_gpu/kernels/linear.cu) assigns one thread to each
tile and allocates only the destination metadata tensor. The packed weights
stay at the same address. The source and destination metadata coexist during
conversion, so running it per assembled projection limits extra live tensor
storage. The largest new metadata tensor in the table is 2.637 MiB.

| Projection | Inputs | Outputs | Tiles | Saved per layer, MiB |
| --- | ---: | ---: | ---: | ---: |
| QKV | 5,120 | 7,168 | 35,840 | 0.41015625 |
| Attention output | 5,120 | 5,120 | 25,600 | 0.29296875 |
| Gate/up | 5,120 | 27,648 | 138,240 | 1.58203125 |
| Down | 13,824 | 5,120 | 69,120 | 0.791015625 |
| Total | | | 268,800 | 3.076171875 |

For arbitrary supported shapes, the exact saving in bytes is
`12 * ceil(out_features / 8) * (in_features / 128)`. Each compact tile takes
532 bytes, equivalent to 4.15625 bits per weight for aligned shapes.

## Loading and execution

```python
qkv = Q4Linear.cat([query, key, value]).compact_()
```

Concatenate first. The method returns the same projection and repeated calls
leave its allocation unchanged. Compact a projection before binding streamed
storage or capturing graphs, since the metadata address changes. Existing
eight-word projections keep their layout and original CUDA entry points.

Decode, [tiled prefill](../torch_gpu/kernels/prefill_linear.cu) and explicit
weight expansion select the kernel specialization using the metadata's final
dimension. The layout choice is resolved before launch. Warp counts, tile
selection, reduction order and accumulator precision are unchanged.

## Validation

The combined suite passed 29 tests on an RTX 3070 in 8.08 s, with the optional
Qwen2.5-7B-Instruct-AWQ fixtures enabled. The nine [compact layout tests](../tests_gpu/test_compact_linear.py)
use synthetic inputs. They compare all 65,536 scale bit patterns and all 16
zero codes, verify exact payload sizes, and compare FP16 bits before and
after compaction for the nine decode variants, 16 tiled prefill variants,
partial rows, tiled dense fallback, and CUDA graph replay on a side stream.
They exercise all four 14B projection shapes individually. These checks do
not establish full-model residency or a throughput gain.

From the repository root, set `QWEN_AWQ_DIR` to the local 7B AWQ checkpoint
to include the original real-weight fixtures.

```sh
python -m pytest -q tests_gpu/test_compact_linear.py tests_gpu/test_linear.py tests_gpu/test_prefill_linear.py --tb=short
```
