<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# MobileNetV2 test data

The quantized fixtures preserve the exported graph and use synthetic
parameters for all 53 convolution and depthwise convolution layers.
Layer indices start at zero in graph order. For each tensor, use NumPy
2.4.6 `default_rng([42, layer_index, kind])` with the following settings.

| Tensor | Kind | Distribution |
| --- | --- | --- |
| Weight | 0 | Uniform integers from −32 to 32 inclusive, int8 |
| Bias | 1 | Uniform integers from −256 to 256 inclusive, int32 |
| Per-channel multiplier | 2 | Uniform integers from 2³⁰ to 2³¹ − 1 inclusive, int32 |

Shared SPIR-V multiplier constants use the first generated value for each
constant ID. The tensors are for graph inspection and have no accuracy
target.

The standalone TOSA and VGF adapters share these tensors and use a
per-channel shift of 42. Their classifier has 1,001 outputs. The VGF
module stores one 16-element bias vector inline in SPIR-V. Keep that
vector, the graph constants and the expected JSON snapshots in sync.
