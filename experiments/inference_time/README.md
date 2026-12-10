# Inference time of the seagrass model on one 256 x 256 tile

**Model:** the deployed z23 model, UPerNet + ConvNeXt V2-Tiny (`convnextv2`, ImageNet -> all 2,217 fAIr z23 chips,
test F1 0.856). A MASSIMAL- or SeagrassMapper-pretrained model has the same architecture, so the same speed.

**What is timed:** the model only, on a random 3 x 256 x 256 float32 input: no image loading, no resampling, no
polygons. Times are per tile; for a batch of 16, the time per call divided by 16.

## Result

| Hardware | Runtime | Setting | Median ms per tile | Tiles per second |
|---|---|---|---|---|
| Colab Tesla T4 GPU | PyTorch, fp32 | batch 1 | 19.7 | 51 |
| Colab Tesla T4 GPU | PyTorch, fp32 | batch 16 | 14.4 | 70 |
| Colab Tesla T4 GPU | PyTorch, fp16 | batch 1 | 16.1 | 62 |
| Colab Tesla T4 GPU | PyTorch, fp16 | **batch 16** | **6.3** | **159** |
| Laptop CPU, i7-14650HX | ONNX Runtime | 1 thread, batch 1 | 312 | 3.2 |
| Laptop CPU, i7-14650HX | ONNX Runtime | 2 threads, batch 1 | 162 | 6.2 |
| Laptop CPU, i7-14650HX | ONNX Runtime | 4 threads, batch 1 | 87 | 11.6 |
| Laptop CPU, i7-14650HX | ONNX Runtime | **8 threads, batch 1** | **60** | **16.7** |
| Laptop CPU, i7-14650HX | ONNX Runtime | 12 threads, batch 1 | 57 | 17.5 |

- **One tile on a GPU: about 20 ms** (fp32). **Many tiles on a GPU: about 6 ms per tile** (fp16, batches of 16), about
  159 tiles per second, so a 10,000-tile area takes about a minute of model time on a T4.
- **One tile on a CPU: about 60 ms** with 8 threads, and about 160 ms with 2 threads.
- **Batching helps on the GPU, not on the CPU.** At batch 1 the T4 is mostly idle, so fp16 barely helps (16 vs 20 ms);
  at batch 16 fp16 is more than twice as fast as fp32. On the CPU, batches of 16 are 5-10% slower per tile than single
  tiles (all settings in `inference_time_cpu.json`).
- **More than 8 CPU threads barely helps:** this CPU mixes performance and efficiency cores. Using all 24 logical
  CPUs was slower and unsteady in an earlier run (median 135 ms, p90 393 ms).

## Limits

- **fp16 accuracy is not checked.** The timing uses random input, so it says nothing about whether fp16 changes the
  predictions. Score fp16 on fAIr test against fp32 before serving in fp16. fp16 *inference* runs on the T4 (mixed
  precision *training* failed there in Task 2).
- **The CPU numbers are from one laptop and vary with its power state.** Plugged in, three runs gave 57-60 ms (8
  threads); a run two days earlier, power state not recorded, gave 86 ms. Treat about 60-90 ms as the range.
- **The 2-thread figure is not the inference server.** It matches the "about 0.16 s per window" on 2 threads in
  `docs/progress.md`. The fAIr server has 2 vCPU / 4 GB (same file); cloud vCPUs are usually slower than this
  laptop's cores, so expect more than 160 ms per tile there. It has not been measured on that server.
- **Only the model is timed.** Reading the image, resampling to z23 and turning the mask into polygons come on top.

## How it was measured

- **GPU:** `experiments/notebooks/pretrain_massimal_finetune_z23.ipynb`, cell 11, Colab T4, with the `convnextv2`
  weights (`z23_run/convnextv2/model.pt`): 20 warm-up runs, then 200 timed runs (batch 1) or 50 (batch 16), with
  `torch.cuda.synchronize()` around each; forward pass and sigmoid. The numbers above are from the
  cell's printout. The cell also writes `z23_run/inference_time_gpu.json` on Drive. To time only this, set
  `RUN_FULL = False` in cell 5 and Run all (a few minutes; finished training is skipped).
- **CPU:** `time_onnx_cpu.py` with the `convnextv2` `model.onnx` (from the same run), ONNX Runtime 1.32.0, laptop
  plugged in: 10 warm-up and 100 timed runs (1 thread) or 40 (more threads) at batch 1; 3 warm-up and 10 or 8 timed
  calls at batch 16. Result: `inference_time_cpu.json`. Rerun:

```
python experiments/inference_time/time_onnx_cpu.py <path to model.onnx> --out experiments/inference_time/inference_time_cpu.json
```

## Files

| Path | Contents |
|---|---|
| `time_onnx_cpu.py` | CPU timing script (ONNX Runtime) |
| `inference_time_cpu.json` | CPU result: every thread count and batch size, median and p90 per tile |
| `../notebooks/pretrain_massimal_finetune_z23.ipynb`, cell 11 | GPU timing cell |
