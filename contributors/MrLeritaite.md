---
github: MrLeritaite
name: Moldovan Flavius
---

I build distributed LLM training from scratch to understand it down to the last collective. In [minitron](https://github.com/MrLeritaite/minitron), my training framework inspired by Megatron-LM and Nanotron, I hand-wrote ring all-reduce, bucketed DDP with overlapped communication, ZeRO-1/2/3 with prefetch and bf16 mixed precision, all tested against reference implementations. My ZeRO-3 tracks PyTorch FSDP2 to within 5e-7 in loss over 20 steps. Tensor parallelism is in progress, with pipeline parallelism and MoE next.

I'd like to contribute to **G3** (Compute), on distributed training and HPC: parallelism strategy, memory and communication budgeting, GPU-hour estimates, and profiling and scaling training runs.
