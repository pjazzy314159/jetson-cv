# Thesis â€” Resource-Constrained Edge AI for Parking Lot Management

> **Working title:** *Resource-Constrained Edge AI for Real-Time Parking Lot Management on NVIDIA Jetson Nano*

A thesis project focused on deploying a **modern, temporally aware computer-vision pipeline** for parking management on severely resource-constrained edge hardware.

The project is deliberately framed as an **application + edge-AI research problem**, rather than a generic *Jetson + camera* deployment exercise.

---

## 1. Thesis at a Glance

### Problem

A conventional vision system can detect a vehicle in a frame. A practical parking-management system needs to maintain information such as:

- Which parking slot is occupied?
- Which vehicle is occupying it?
- When did the vehicle arrive?
- How long has it been parked?
- When did it leave?
- Is the current behaviour abnormal?

The thesis therefore investigates:

> **Can a resource-constrained edge-AI system provide reliable, temporally aware parking-management functionality while operating on an NVIDIA Jetson Nano?**

### Target Platform

| Component | Target |
|---|---|
| Edge device | NVIDIA Jetson Nano A02 |
| Memory | 4 GB RAM |
| Camera | Single CSI camera |
| Main detector | YOLOv5n |
| Possible comparison | YOLOv8n |
| Tracking | Lightweight multi-object tracking |
| Primary benchmark | MetaPKLot |
| Fallback dataset | UFPR-ALPR |
| Optional host AI | LLM / multi-agent reasoning |

---

# 2. Why This Is More Than "Jetson + Camera"

The thesis is not intended to answer:

> *"Can YOLO run on a Jetson Nano?"*

That question is already well established.

Instead, the research focuses on the interaction between:

**Modern AI pipeline + parking-management problem + severe edge-computing constraints.**

The contribution is therefore evaluated at the **application level**, combining:

- detection accuracy;
- tracking reliability;
- parking occupancy;
- temporal vehicle state;
- dwell-time estimation;
- event detection;
- FPS;
- end-to-end latency;
- memory;
- CPU/GPU utilization;
- power/energy where measurable.

The key question becomes:

> **How far can a complete modern AI parking-management pipeline be pushed on severely constrained edge hardware, and what accuracyâ€“performanceâ€“resource trade-offs emerge?**

---

# 3. Research Foundation â€” MetaPKLot

A major update to the thesis direction is the discovery of:

**MetaPKLot â€” New Challenges and Protocols for Vision-Based Parking Lot Management**

Published in *Neural Computing and Applications* on **29 August 2026**.

### Paper

https://link.springer.com/article/10.1007/s00521-026-12398-0

### Official repositories

- Dataset: https://github.com/DSBD-Research/MetaPKLot-Dataset
- Challenges / baselines: https://github.com/DSBD-Research/MetaPKLot-Challenges

MetaPKLot is particularly relevant because it defines a standardized benchmark specifically for **vision-based parking-lot management**, rather than treating parking as merely another vehicle-detection problem.

## Three benchmark challenges

### 1. Parking Spot Occupancy Recognition

Determine whether a parking space is:

```text
OCCUPIED
   or
AVAILABLE
```

This directly addresses real-time parking-availability monitoring.

### 2. Parking Dwell Time Estimation

Estimate how long a vehicle remains parked.

```text
Vehicle #17
    â†“
Parking Slot #42
    â†“
Parking started: 14:32
    â†“
Parking ended: 16:47
    â†“
Dwell time: 2 h 15 min
```

This enables applications such as:

- overstay detection;
- prohibited parking detection;
- abandoned/stationary vehicle detection;
- parking management;
- congestion analysis.

### 3. Parking Spot Extraction

Automatically identify or delineate parking spaces from the scene instead of relying entirely on manually predefined parking-slot locations.

This is important for deployment to previously unseen parking environments.

---

# 4. Why MetaPKLot Strengthens the Thesis

MetaPKLot provides more than a collection of parking images.

It introduces:

- standardized parking-management tasks;
- vehicle instance annotations;
- persistent vehicle IDs;
- timestamps;
- parking-space geometry;
- occupancy labels;
- cross-dataset evaluation.

The dataset extends existing parking datasets including **PKLot, CNRPark-EXT and PLds**, adding approximately:

- **1.366 million new annotations**
- **900,000 revised annotations**

It also introduces a **leave-one-dataset-out evaluation protocol**.

For example:

```text
PKLot + CNRPark-EXT
          â”‚
          â–¼
       Training
          â”‚
          â–¼
        PLds
          â”‚
          â–¼
        Testing
```

The test environment is therefore unseen during training.

This allows the thesis to investigate a more meaningful question:

> **Can an edge-AI parking-management system generalize to a previously unseen parking environment?**

That is substantially more useful than randomly splitting frames from the same parking environment.

---

# 5. Dataset Strategy

## Primary â€” MetaPKLot

MetaPKLot is the preferred benchmark because its three challenges directly correspond to the intended thesis functionality.

However, access and licensing conditions must be confirmed before formally locking the dataset into the final thesis proposal.

The MetaPKLot paper states that **PLds images need to be requested from the original dataset authors**.

### Access plan

```text
Contact MetaPKLot authors / dataset owners
                  â”‚
                  â–¼
       Confirm academic access
                  â”‚
        â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
        â–¼                   â–¼
     Approved          Not available
        â”‚                   â”‚
        â–¼                   â–¼
   MetaPKLot          Fallback dataset
```

---

## Fallback â€” UFPR-ALPR

Dataset:

https://web.inf.ufpr.br/vri/databases/ufpr-alpr/

License:

https://web.inf.ufpr.br/vri/databases/ufpr-alpr/license-agreement/

UFPR-ALPR is useful for vehicle-perception experiments, but it is **not a complete replacement for MetaPKLot**.

It does not provide the same standardized benchmark for:

- parking occupancy;
- parking dwell time;
- parking-space extraction.

Therefore:

> **UFPR-ALPR = fallback perception dataset, not a replacement for the complete parking-management benchmark.**

---

# 6. Proposed System Architecture

```text
                         PARKING SCENE
                              â”‚
                              â–¼
                     â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                     â”‚  CSI Camera     â”‚
                     â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â”‚
                              â–¼
                     â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                     â”‚ Vehicle         â”‚
                     â”‚ Detection       â”‚
                     â”‚ YOLOv5n         â”‚
                     â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â”‚
                              â–¼
                     â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                     â”‚ Multi-Object    â”‚
                     â”‚ Tracking        â”‚
                     â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â”‚
                              â–¼
                   â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                   â”‚ Parking-Space       â”‚
                   â”‚ Association         â”‚
                   â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â”‚
                 â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                 â–¼                         â–¼
        â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”       â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
        â”‚ Occupancy       â”‚       â”‚ Vehicle State   â”‚
        â”‚ Recognition     â”‚       â”‚ & Identity      â”‚
        â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜       â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                 â”‚                         â”‚
                 â”‚                         â–¼
                 â”‚                  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                 â”‚                  â”‚ Dwell-Time      â”‚
                 â”‚                  â”‚ Estimation      â”‚
                 â”‚                  â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                 â”‚                           â”‚
                 â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â–¼
                     â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                     â”‚ Event Detection â”‚
                     â””â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                              â”‚
                    â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
                    â–¼                   â–¼
                 Normal              Anomaly
```

---

# 7. Component 1 â€” Vehicle Detection

## Main Candidate: YOLOv5n

**YOLOv5n** is currently the primary model candidate because the target is a severely constrained Jetson Nano.

The selection is based on the hardware constraint rather than simply choosing the newest YOLO version.

Advantages of using a lightweight detector:

- lower memory consumption;
- lower computational cost;
- better suitability for edge deployment;
- higher probability of maintaining real-time performance;
- leaves computational headroom for tracking and temporal processing.

## Optional Comparison: YOLOv8n

YOLOv8n may be evaluated as a secondary model if deployment remains practical.

The thesis will **not assume in advance** that YOLOv8n is better.

Instead, the comparison should be empirical:

```text
Accuracy
    Ã—
Latency
    Ã—
FPS
    Ã—
Memory
    Ã—
Power
    Ã—
Parking performance
```

---

# 8. Model Deployment Pipeline

The intended deployment path is:

```text
YOLOv5n
   â”‚
   â–¼
ONNX
   â”‚
   â–¼
TensorRT
   â”‚
   â–¼
NVIDIA Jetson Nano
```

The important benchmark is therefore the **deployed edge system**, not only model inference on a desktop GPU.

---

# 9. Precision and Model Optimization

FP32 and FP16 can be evaluated where supported by the Jetson Nano software/hardware stack.

INT8 should **not be treated as a mandatory experiment**.

The Jetson Nano uses a Maxwell-generation GPU, and its TensorRT capabilities differ from newer Jetson platforms such as Orin.

Therefore the thesis should not assume that:

```text
FP32
FP16
INT8
```

are equally available as GPU inference modes on Nano.

More importantly, the research question is not:

> "Is FP16 faster than FP32?"

The useful question is:

> **Which supported deployment configuration provides the best application-level trade-off for parking management on Jetson Nano?**

---

# 10. Component 2 â€” Multi-Object Tracking

Object detection provides frame-level detections.

Tracking converts these detections into persistent identities.

```text
Frame 001 â†’ Car â†’ ID 17
Frame 002 â†’ Car â†’ ID 17
Frame 003 â†’ Car â†’ ID 17
...
Frame 500 â†’ Car â†’ ID 17
```

A lightweight tracker such as **ByteTrack** is a candidate.

Final tracker selection should consider:

- Jetson compatibility;
- computational cost;
- tracking stability;
- identity consistency.

### Potential metrics

- IDF1;
- ID switches;
- HOTA;
- MOTA where appropriate.

---

# 11. Component 3 â€” Parking-Space Association

The system associates each tracked vehicle with a parking space.

```text
Vehicle #17
     â”‚
     â–¼
Parking Slot #42
```

A basic state representation:

```json
{
  "slot_id": 42,
  "vehicle_id": 17,
  "occupied": true
}
```

This converts object-level perception into a parking-management state.

---

# 12. Component 4 â€” Temporal Vehicle State

The system maintains a persistent state for each relevant vehicle.

```text
VehicleState {
    vehicle_id
    slot_id
    entry_time
    parking_start
    leaving_time
    dwell_time
    state
}
```

Example:

```text
Vehicle #17
Slot #42

Entered:        14:28
Parking start:  14:32
Leaving:        16:47
Dwell time:     2 h 15 min

State: LEFT
```

This is a key transition from:

> **frame-level computer vision**

to:

> **temporal parking intelligence.**

---

# 13. Component 5 â€” Parking Dwell Time

Dwell time is one of the central research components.

```text
Dwell time =
Leaving time âˆ’ Parking start time
```

### Evaluation

Potential metrics:

- dwell-time MAE;
- parking-start error;
- parking-leave error;
- temporal identity consistency;
- overstay-event accuracy.

Example:

```text
Ground truth:  2 h 15 min
System:        2 h 18 min
Error:         3 min
```

---

# 14. Component 6 â€” Event Detection

Temporal vehicle states can be converted into structured parking events.

## Normal events

```text
VEHICLE_ENTERED
PARKING_STARTED
PARKING_ENDED
VEHICLE_LEFT
```

## Potential anomalies

```text
OVERSTAY
RESTRICTED_PARKING
ABANDONED_VEHICLE
UNUSUAL_STOP
```

The event engine should initially be deterministic so that its behaviour can be objectively evaluated.

---

# 15. Optional Host-Side AI / LLM Layer

An LLM or multi-agent architecture is **not required for the core thesis**.

If the core pipeline is completed early, a host-side reasoning layer can be added.

```text
             JETSON NANO
                  â”‚
                  â”‚ Structured events
                  â–¼
               HOST PC
                  â”‚
                  â–¼
             LLM / Agents
                  â”‚
          â”Œâ”€â”€â”€â”€â”€â”€â”€â”¼â”€â”€â”€â”€â”€â”€â”€â”€â”
          â–¼       â–¼        â–¼
       Reasoning Monitoring Alert
```

Example Jetson output:

```json
{
  "vehicle_id": 17,
  "slot_id": 42,
  "event": "OVERSTAY",
  "dwell_time_minutes": 142
}
```

The host-side system could then transform this into a human-readable interpretation or alert.

The important architectural principle is:

> **Raw vision inference remains on the edge; higher-level reasoning can be offloaded to a more capable host.**

This creates a clear edge-vs-host AI boundary without making the LLM a dependency of the core thesis.

---

# 16. Benchmark Framework

The benchmark should evaluate the **parking-management application as a whole**, rather than treating FP32/FP16/INT8 as an isolated experiment.

## 16.1 Detection

| Metric | Purpose |
|---|---|
| Precision | False-positive behaviour |
| Recall | Missed vehicles |
| mAP50 | Detection quality |
| mAP50-95 | Stricter detection quality |

---

## 16.2 Tracking

| Metric | Purpose |
|---|---|
| IDF1 | Identity consistency |
| ID switches | Tracking failures |
| HOTA | Detection + association quality |
| MOTA | Overall tracking performance |

Only metrics applicable to the selected benchmark/protocol will be used.

---

## 16.3 Parking

| Metric | Purpose |
|---|---|
| Occupancy accuracy | Correct occupied/free classification |
| Occupied precision | False occupied decisions |
| Occupied recall | Missed occupied slots |
| Slot association accuracy | Correct vehicle-to-slot mapping |

---

## 16.4 Temporal

| Metric | Purpose |
|---|---|
| Dwell-time MAE | Time-estimation error |
| Parking-start error | Temporal start accuracy |
| Parking-leave error | Temporal exit accuracy |
| Identity consistency | Persistent vehicle tracking |
| Overstay accuracy | Event-level performance |

---

## 16.5 Edge System

| Metric | Purpose |
|---|---|
| FPS | Real-time throughput |
| End-to-end latency | Practical responsiveness |
| CPU utilization | Host-load measurement |
| GPU utilization | Accelerator utilization |
| RAM usage | Memory constraint |
| Power | Energy efficiency |
| Energy/frame | Computational efficiency |

---

# 17. The Main Trade-off

The thesis should ultimately produce an application-level trade-off rather than a single "fastest model" result.

```text
                 ACCURACY
                    â”‚
                    â–¼
             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
             â”‚ Detection   â”‚
             â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”˜
                    â”‚
                    â–¼
             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
             â”‚ Tracking    â”‚
             â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”˜
                    â”‚
                    â–¼
             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
             â”‚ Occupancy   â”‚
             â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”˜
                    â”‚
                    â–¼
             â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
             â”‚ Dwell Time  â”‚
             â””â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”˜
                    â”‚
                    â–¼
          â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
          â”‚ Edge Constraints    â”‚
          â”‚                     â”‚
          â”‚ FPS                 â”‚
          â”‚ Latency             â”‚
          â”‚ Memory              â”‚
          â”‚ Power               â”‚
          â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
```

The goal is to identify:

> **The most suitable accuracyâ€“performanceâ€“resource configuration for practical parking management on Jetson Nano.**

---

# 18. Real-Time Evaluation Strategy

MetaPKLot provides the reproducible benchmark.

However, MetaPKLot should not be interpreted as a conventional high-FPS video stream. The paper's dwell-time protocol uses at most one processed image per second, and some underlying datasets have larger observation intervals.

Therefore, the thesis separates evaluation into two complementary layers.

## A. Dataset Evaluation

Used for:

- parking occupancy;
- dwell-time estimation;
- parking-space extraction;
- vehicle identity;
- cross-dataset generalization.

## B. Real-Time Prototype

A single CSI camera connected to the Jetson Nano is used for:

- camera capture;
- real-time detection;
- tracking;
- end-to-end latency;
- FPS;
- temporal state updates;
- CPU/GPU/RAM measurement.

This means the thesis does **not** depend on obtaining a commercial parking-garage installation.

---

# 19. Camera Setup

A single fixed CSI camera is sufficient for the core prototype.

The camera setup should consider:

- field of view;
- camera angle;
- parking-space visibility;
- perspective;
- occlusion;
- lighting;
- weather;
- vehicle overlap;
- camera height;
- distance to parking spaces.

The system-design relationship is:

```text
Camera placement
       â†“
Image quality
       â†“
Detection
       â†“
Tracking
       â†“
Parking association
       â†“
Dwell-time estimation
```

Camera placement therefore becomes part of the engineering analysis rather than an ignored implementation detail.

---

# 20. Multi-Camera Deployment

A commercial parking facility may use multiple cameras.

However, physical multi-camera deployment is **outside the core thesis scope**.

Reasons:

- Jetson Nano has limited camera interfaces;
- additional hardware increases implementation complexity;
- camera synchronization introduces another problem;
- multi-camera calibration would significantly expand the scope;
- the core research questions can be addressed with one camera plus cross-environment dataset evaluation.

Multi-camera deployment can be discussed as a production/future-work architecture.

---

# 21. Cross-Dataset Generalization

A major experiment is evaluating the system on an unseen parking environment.

Example:

```text
Training:
PKLot + CNRPark-EXT

        â†“

Testing:
PLds
```

Then rotate the datasets:

```text
Training:
PKLot + PLds

        â†“

Testing:
CNRPark-EXT
```

This evaluates whether the learned parking-management representation is robust to changes in:

- camera;
- parking layout;
- environment;
- lighting;
- vehicle appearance.

---

# 22. Optional Advanced Experiment â€” Adaptive Inference

If the core pipeline is completed early, an additional edge-optimization experiment can be introduced.

Instead of processing every frame at a fixed rate:

```text
Low activity
    â†“
Lower inference rate
```

while:

```text
Vehicle / event activity
    â†“
Higher inference rate
```

Example:

```text
No activity
    â†’ 5 FPS

Vehicle entering
    â†’ 15 FPS

Multiple vehicles / event
    â†’ Higher rate
```

Compare:

```text
Fixed-rate inference
        VS
Adaptive inference
```

using:

- power;
- energy;
- FPS;
- missed events;
- occupancy accuracy;
- dwell-time accuracy.

This remains optional and should not be required for the thesis to be complete.

---

# 23. Research Questions

### RQ1 â€” Detection and Resource Trade-off

> **Which lightweight object-detection configuration provides a suitable accuracyâ€“latencyâ€“resource trade-off for vehicle perception on Jetson Nano?**

### RQ2 â€” Parking Occupancy

> **How reliably can vehicle perception and parking-space information be converted into parking occupancy states on a constrained edge device?**

### RQ3 â€” Temporal Parking Intelligence

> **How accurately can the system maintain vehicle identity and estimate parking dwell time over time?**

### RQ4 â€” Generalization

> **How well does the system generalize to previously unseen parking environments?**

### RQ5 â€” Edge Limitations

> **What are the practical computational limitations of Jetson Nano for this parking-management workload?**

### Optional RQ6 â€” Efficient Inference

> **Can adaptive inference reduce computational cost while maintaining acceptable parking-management accuracy?**

---

# 24. Expected Contribution

The thesis is expected to contribute:

### 1. A Complete Edge-AI Parking Pipeline

```text
Detection
    â†“
Tracking
    â†“
Occupancy
    â†“
Dwell Time
    â†“
Events
```

rather than only demonstrating object detection.

### 2. Hardware-Aware Evaluation

The complete application is evaluated using:

```text
Accuracy
+
Temporal reliability
+
Latency
+
FPS
+
Memory
+
Power
```

on a constrained Jetson Nano.

### 3. Temporal Parking Intelligence

The system maintains vehicle identity and state over time, enabling dwell-time estimation and event generation.

### 4. Cross-Environment Evaluation

MetaPKLot provides a standardized unseen-environment evaluation protocol.

### 5. Optional Efficient Inference

Adaptive/event-driven inference can investigate whether computational resources can be reduced without unacceptable degradation in parking-management performance.

---

# 25. Scope Boundaries

The following are deliberately **outside the core thesis**:

- collision prediction;
- autonomous driving;
- LiDAR;
- drone integration;
- physical multi-camera deployment;
- mandatory INT8 benchmarking;
- dependence on commercial parking-garage access;
- mandatory LLM/agent integration.

These can be discussed as future work or optional extensions.

---

# 26. Minimum Viable Thesis

The thesis should remain complete even without the optional components.

```text
                 MetaPKLot
                     â”‚
                     â–¼
              Parking Dataset
                     â”‚
                     â–¼
                 YOLOv5n
                     â”‚
                     â–¼
             Multi-Object Tracking
                     â”‚
                     â–¼
            Parking-Space Association
                     â”‚
                     â–¼
                 Occupancy
                     â”‚
                     â–¼
             Temporal Vehicle State
                     â”‚
                     â–¼
             Dwell-Time Estimation
                     â”‚
                     â–¼
                Event Layer
                     â”‚
                     â–¼
              Jetson Nano
                     â”‚
                     â–¼
       Accuracy / FPS / Latency /
       Memory / Power Evaluation
```

The optional layers are:

```text
YOLOv8n comparison
        +
Adaptive inference
        +
Host-side LLM / Agents
```

This keeps the project ambitious without making the thesis dependent on high-risk extensions.

---

# 27. Core Thesis Statement

The overall thesis can be summarized as:

> **This thesis investigates whether a modern, temporally aware AI pipeline can provide reliable parking-lot management functionality on severely resource-constrained edge hardware, using the NVIDIA Jetson Nano as the target platform.**

The central distinction is:

```text
Generic project:
Jetson + Camera + YOLO
```

versus:

```text
This thesis:
Parking-management problem
        +
Modern AI perception
        +
Persistent tracking
        +
Temporal reasoning
        +
Edge deployment
        +
Cross-environment evaluation
        +
Hardware/resource analysis
```

---

# 28. Immediate Next Steps

1. Contact the MetaPKLot authors / original dataset owners.
2. Confirm academic access and PLds availability.
3. Inspect MetaPKLot annotations and challenge protocols.
4. Map the three MetaPKLot challenges to the proposed pipeline.
5. Prepare the updated background study.
6. Establish the YOLOv5n baseline.
7. Verify YOLOv5n â†’ ONNX â†’ TensorRT deployment on Jetson Nano.
8. Integrate lightweight multi-object tracking.
9. Implement parking-space association.
10. Implement persistent vehicle state.
11. Implement dwell-time estimation.
12. Define the final benchmark protocol.
13. Evaluate on the available MetaPKLot benchmark.
14. Perform real-time CSI-camera testing.
15. Measure FPS, latency, memory and hardware utilization.
16. Measure power/energy if suitable equipment is available.
17. Evaluate cross-dataset generalization.
18. Add optional adaptive inference or host-side AI reasoning only if sufficient time remains.

---

# 29. References

## MetaPKLot

**MetaPKLot â€” New Challenges and Protocols for Vision-Based Parking Lot Management**

*Neural Computing and Applications*, 2026.

Paper:

https://link.springer.com/article/10.1007/s00521-026-12398-0

Dataset:

https://github.com/DSBD-Research/MetaPKLot-Dataset

Challenges / Baselines:

https://github.com/DSBD-Research/MetaPKLot-Challenges

---

## UFPR-ALPR

Dataset:

https://web.inf.ufpr.br/vri/databases/ufpr-alpr/

License:

https://web.inf.ufpr.br/vri/databases/ufpr-alpr/license-agreement/

---

# 30. Project Status

| Item | Current Decision |
|---|---|
| Thesis direction | Parking Lot Management |
| Target hardware | NVIDIA Jetson Nano B01 / A02 |
| RAM | 4 GB |
| Camera | Single CSI camera |
| Primary detector | YOLOv5n |
| Secondary detector | YOLOv8n (optional) |
| Tracking | Lightweight MOT / ByteTrack candidate |
| Primary benchmark | MetaPKLot |
| Dataset status | Access/permission to be confirmed |
| Fallback | UFPR-ALPR for perception |
| Parking occupancy | Core |
| Dwell-time estimation | Core |
| Parking-space extraction | Core / benchmark-aligned |
| Multi-object tracking | Core |
| Event detection | Core |
| Real-time prototype | Core |
| Cross-dataset evaluation | Core |
| FP32/FP16 | Application-level evaluation |
| INT8 | Not mandatory |
| Adaptive inference | Optional |
| LLM / multi-agent reasoning | Optional |
| Collision prediction | Future work |
| Multi-camera physical setup | Future work |
| LiDAR | Future work |
| Drone | Future work |

---

# 31. Research Workbench (consolidation, 2026-11-23)

Local-first evaluation workbench on branch `research/consolidation-20261123`.

## Quick start (Windows, no Jetson required)

```text
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe dashboard/app.py
```

Then open `http://127.0.0.1:5000`.

## Research focus and scope

- PRIMARY (this workbench): change-triggered temporal inference for parking-slot occupancy on constrained edge hardware. Implemented: occupancy replay evaluation (vendored B0/B1/B2/P1 harness),
  occupancy/detection/dwell/benchmark metric library with golden tests,
  run-record schema, Flask dashboard with honest NOT MEASURED / NOT AVAILABLE /
  NOT VERIFIED states, CSV/JSON/Markdown export.
- VERIFIED (Nano rerun 2026-11-23): full CNR-EXT test B2 macro-F1 0.9862 =
  B0 0.9862 (paired diff CI includes 0) at 48.7% fewer invocations; P1 0.9844;
  classifier 5.57 ms p50, trigger 0.074 ms p50 (component scope).
- Measured: CNRPark-EXT + PKLot change-triggered occupancy replays (credit
  package, provenance in `experiments/manifests/runs.json`). Old credit-table
  occupied-class F1: B2 0.9912 vs always-on 0.9914 (full laptop replay),
  transfer 0.9345 (PKLot). TRUE binary Macro-F1 for laptop-gated replay
  remains NOT VERIFIED; pilot B0 recomputed exactly: macro 0.9833, acc 0.9869.
  See `experiments/results/*.v2.json` (relabeled) and `*.v3.json` (Nano rerun). Jetson Nano e2e latency p50 7.55 ms;
  raw TensorRT trace as NOT VERIFIED evidence.
- BLOCKED: detection/tracking/dwell/spot-extraction accuracy (no licensed
  labels in repo); MetaPKLot baseline transcription (paper located, numbers
  pending); PLds LODO fold (needs author access).
- Future work: adaptive inference, edge/host split, YOLOv5n/v8n Nano comparison
  (ultralytics/torchvision missing on device).

See `AGENTS.md`, `docs/research/`, `reports/consolidation/preflight.md`.

