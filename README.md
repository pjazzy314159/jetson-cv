# From Computer Vision to AI Systems Engineering
## Personal Direction, Thesis Focus, CUDA/GPU Optimization, and Future Hackathon Ideas

---

# 1. Current Situation

Right now, the strongest and most realistic direction is:

```text
Computer Vision
    +
Edge AI
    +
Jetson / Embedded AI
    +
Inference Optimization
    +
AI Systems Engineering
```

This is already a very valuable intersection.

You are not just "doing AI models".
You are moving toward:

* deploying AI systems,
* optimizing them,
* making them run on constrained hardware,
* building reliable inference pipelines,
* and orchestrating AI workflows.

That is much closer to real industry work than simply training another model.

---

# 2. Jetson Orin Nano Super vs Orin NX

## Orin Nano Super

Strengths:

* Extremely good value
* Enough for:

  * YOLO
  * TensorRT
  * DeepStream
  * robotics
  * local VLM/LLM experimentation
* Lower power consumption
* Easier thermal management
* Great for:

  * thesis
  * MVPs
  * embedded AI learning
  * inference experimentation

Feels like:

```text
"Raspberry Pi for serious AI"
```

---

## Orin NX

Strengths:

* Better sustained workload
* Better thermal headroom
* More suitable for:

  * multi-camera systems
  * multiple concurrent models
  * production edge AI
  * long-running inference pipelines
  * local GenAI workloads

Feels like:

```text
"Mini industrial AI computer"
```

---

# 3. Why CUDA and GPU Optimization Matter

Initially, GPU optimization sounded vague.

The important realization:

```text
CUDA/GPU optimization is NOT about modifying hardware.
It is about optimizing how software uses hardware.
```

Same GPU:

* different runtime
* different precision
* different memory scheduling
* different kernels

=> can result in:

* 2x
* 5x
* even 10x performance differences.

---

# 4. What GPU Optimization Actually Means

GPU optimization is usually about:

| Area                 | Meaning                          |
| -------------------- | -------------------------------- |
| Compute optimization | Using GPU cores more efficiently |
| Memory optimization  | Reducing VRAM bottlenecks        |
| Parallelism          | Running more work simultaneously |
| Data movement        | Reducing CPU↔GPU copying         |

---

## Examples

### Batch processing

Bad:

```python
for img in images:
    model(img)
```

Better:

```python
model(batch_of_images)
```

This alone is GPU optimization.

---

## Quantization

Converting:

* FP32 → FP16
* FP16 → INT8

Benefits:

* lower VRAM usage
* higher throughput
* lower bandwidth pressure

---

## TensorRT

TensorRT performs:

* kernel fusion
* graph optimization
* memory optimization
* tensor scheduling

Result:

* same model
* much faster inference

---

# 5. Relation Between GPU Optimization and Generative AI

Generative AI heavily depends on GPU optimization.

Modern systems like:

* ChatGPT
* Stable Diffusion
* local LLM inference
* VLMs
* video generation

all rely on:

* CUDA
* memory optimization
* inference optimization
* efficient scheduling

The bottleneck is often:

```text
memory bandwidth
NOT raw compute
```

---

# 6. Important Realization About LLMs and Agents

A major realization:

```text
LLM agents are mostly orchestration systems.
```

Most agent systems are fundamentally:

* task decomposition
* planning
* retry loops
* routing
* tool usage

The "magic" is usually orchestration quality.

---

# 7. Thesis Direction

Current best direction:

```text
Focus on Computer Vision FIRST.
```

This is important.

---

## Why?

Because:

* CV gives real sensor data
* CV gives measurable inference pipelines
* CV naturally leads into edge AI
* CV integrates extremely well with Jetson
* CV creates real deployment problems

This becomes the foundation for:

* inference engineering
* GPU optimization
* edge deployment
* AI systems work

---

# 8. Recommended Thesis Direction

The thesis does NOT need a huge LLM system.

A small LLM component is enough.

The important part:

```text
YOLO + inference pipeline + deployment/system integration
```

---

## Recommended Pattern

```text
Camera
    ↓
YOLO detection
    ↓
Event extraction
    ↓
Small LLM reasoning/action
    ↓
System response
```

---

## Example

YOLO:

```text
Detects:
- person
- helmet
- forklift
- restricted zone
```

LLM:

```text
Generates:
- alerts
- summaries
- human-readable reasoning
- recommended actions
```

This is enough.

You do NOT need:

* giant agents
* autonomous AGI systems
* massive RAG pipelines

---

# 9. Practical Industry Perspective

The valuable skill is NOT:

```text
"building another chatbot"
```

The valuable skill is:

```text
making AI systems run reliably in production.
```

That includes:

* inference
* optimization
* deployment
* orchestration
* hardware awareness
* runtime selection
* benchmarking

---

# 10. Future Direction After Thesis

After the thesis, the natural progression becomes:

```text
Computer Vision
    →
Edge AI
    →
Inference Engineering
    →
GPU Optimization
    →
AI Systems Engineering
```

This is a strong and coherent path.

---

# 11. Hackathon Idea Evolution

Original thought:

```text
AI agent that rewrites/optimizes CUDA code
```

Problem:

* too difficult
* hard to validate
* difficult benchmarking
* unrealistic for hackathon scope

---

# 12. Better Hackathon Direction

A much stronger idea:

# "AI Optimizing AI Deployment"

---

## Core Idea

Input:

* AI model
* target hardware
* latency/FPS constraints

Output:

* optimized deployment pipeline
* benchmark results
* deployment recommendations

---

# 13. Edge AI Deployment Optimizer

Target:

* low-cost devices
* constrained edge systems

Examples:

* Jetson Nano
* Raspberry Pi 3/4/5
* Orin Nano
* low-power edge hardware

---

# 14. Why This Idea Is Good

## Clear problem

Edge devices struggle with:

* RAM limits
* low compute
* thermal limits
* low bandwidth

---

## Measurable results

Can benchmark:

* FPS
* latency
* memory usage
* load time
* power usage

---

## Strong demo potential

Before:

```text
Raw PyTorch model:
5 FPS
```

After optimization:

```text
TensorRT + FP16:
22 FPS
```

This is visually convincing.

---

# 15. Why Existing Open Source Projects Do NOT Fully Solve This

Many tools exist:

* TensorRT
* vLLM
* OpenVINO
* DeepSpeed
* TensorRT-LLM

But they are:

```text
optimization frameworks
NOT intelligent orchestration systems
```

There is still room for:

* hardware-aware optimization agents
* edge deployment planners
* automated benchmark/retry loops
* Jetson-focused optimization systems

---

# 16. Multi-Agent Architecture Idea

Best realistic architecture:

| Agent           | Responsibility                                |
| --------------- | --------------------------------------------- |
| Analyzer        | Inspect model and hardware                    |
| Planner         | Decide optimization strategy                  |
| Optimizer       | Convert/quantize/runtime optimization         |
| Benchmark Agent | Measure performance                           |
| Validator/Judge | Compare results and select best configuration |

---

# 17. Skills Needed for the Future

## Immediate Focus

### Computer Vision

* YOLO
* DeepStream
* TensorRT
* inference pipelines
* Jetson deployment

---

## Next Stage

### GPU Optimization

* FP16 / INT8
* batching
* profiling
* memory bottlenecks
* TensorRT
* ONNX Runtime

---

## Later Stage

### AI Systems Engineering

* orchestration
* inference serving
* distributed systems
* runtime optimization
* deployment automation
* benchmarking infrastructure

---

# 18. Final Direction Summary

Current best strategy:

## Step 1 — Thesis

Focus heavily on:

* Computer Vision
* inference
* deployment
* Jetson
* TensorRT

Use LLMs only as a lightweight reasoning/orchestration layer.

---

## Step 2 — Learn Systems Side

Gradually learn:

* CUDA concepts
* GPU optimization
* profiling
* runtime optimization

---

## Step 3 — Move Toward AI Systems Engineering

Long-term direction:

```text
AI systems
+
edge deployment
+
inference optimization
+
GPU-aware orchestration
```

This is:

* practical
* industry-relevant
* difficult to replace
* technically deep
* aligned with modern AI infrastructure trends

---

# Final Key Realization

The most valuable direction is probably NOT:

```text
training giant models
```

but instead:

```text
making AI systems efficient,
deployable,
and reliable on real hardware.
```
