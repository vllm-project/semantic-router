---
title: Projections
sidebar_position: 1
description: Projections sit between signals and decisions, resolving competing signals and combining them into scores and named outputs.
---

# Projections

## Overview

Projections sit between signal extraction and decision matching. They resolve
competition among signals, combine several signals into a score, and turn that
score into named outputs a decision can reference.

The route pipeline is:

1. `recipes[].signals` extracts facts.
2. `recipes[].projections` coordinates or derives facts.
3. `recipes[].decisions` matches policy and chooses candidate models.

## Key Advantages

- Reuses one coordination or threshold policy across several decisions.
- Keeps numeric aggregation out of boolean decision trees.
- Preserves named, explainable outputs for replay and debugging.

## What Problem Does It Solve?

Individual signals are intentionally narrow. Real routing policy often needs
one winner from a competing domain group or one reusable difficulty score from
several weak indicators. Without projections, that logic is duplicated across
decisions and numeric thresholds become hard to audit.

## When to Use

Use projections when:

- only one member of a domain group should remain active
- several signals should contribute to one continuous score
- several decisions should share the same named threshold bands

Skip projections when one raw signal expresses the route condition clearly or
when multiple matches should remain independently visible.

## Projection Types

| Type | Goal | Decision-visible? | Guide |
|---|---|---|---|
| `partitions` | Keep one winner from competing domain signals | No; decisions still reference the winning raw signal | [Partitions](./partitions) |
| `scores` | Combine signal values with `weighted_sum` | No; scores feed mappings or other scores | [Scores](./scores) |
| `mappings` | Convert a score into named threshold outputs | Yes, through `type: projection` | [Mappings](./mappings) |
| trace | Explain partition, score, and mapping results in Router Replay | Operational only | [Projection Traces](./traces) |

Current methods are:

- partition semantics: `exclusive` and `softmax_exclusive`
- score method: `weighted_sum`
- mapping methods: `threshold_bands` (first matching output) and `multi_emit`
  (every matching output; requires at least two outputs)
- optional mapping calibration: `sigmoid_distance`

## Configuration

```yaml
recipes:
  - name: default
    signals:
      domains:
        - name: computing
          labels: [computer science]
        - name: business
      context:
        - name: long-context
          min_tokens: 4K
          max_tokens: 200K
    projections:
      partitions:
        - name: subject-areas
          semantics: exclusive
          members: [computing, business]
          default: computing
      scores:
        - name: request-difficulty
          method: weighted_sum
          inputs:
            - type: domain
              name: computing
              value_source: confidence
              weight: 0.5
            - type: context
              name: long-context
              weight: 0.5
      mappings:
        - name: difficulty-band
          source: request-difficulty
          method: threshold_bands
          outputs:
            - name: difficulty-low
              lt: 0.5
            - name: difficulty-high
              gte: 0.5
    decisions:
      - name: escalated-computing
        description: Route difficult computing requests to the larger model.
        priority: 150
        rules:
          operator: AND
          conditions:
            - type: projection
              name: difficulty-high
        modelRefs:
          - model: large-model
```

Only mapping output names are referenced with `type: projection`. Decisions do
not reference partition or score names directly.

The DSL exposes the same three concepts through `PROJECTION partition`,
`PROJECTION score`, and `PROJECTION mapping` blocks. The Dashboard exposes them
under **Routing → Projections**.

## Route by image quality and layout

Opt in by referencing `image_features` in a recipe's projection score with
`value_source: raw`. Each indicator ranges from 0 to 1, and higher means more
of the property:

| Indicator | Meaning |
|---|---|
| `blur` | Lower Laplacian variance, which can indicate blur or simply a smooth image. |
| `edge_density` | Larger average grayscale changes between adjacent pixels, which can indicate dense text or chart structure. |
| `skew` | Text or lines tilted further from horizontal or vertical; 1 is 45°. Unknown when no direction dominates, as in most photos. |
| `blankness` | A larger share of the image is plain, with no detail. Light grain is not detail, but a faint line is. |
| `small_dimensions` | A shorter side further below 384 pixels; 0 at 384 or more. |
| `low_contrast` | A narrower range between the darkest and lightest pixels, as in a faded scan. |
| `sparsity` | A smaller share of foreground, such as a page with little text. The background is the tone that fills the image's outer edge. Unknown when the image does not split into two tones, or when neither tone fills the edge, as in most photos. |
| `noise` | Stronger grain in the smoothest regions. Unknown with fewer than eight smooth 8 × 8 blocks, free of edges, strokes and texture and at most a quarter pure black or white, as in a screenshot on a pure white background or a page of fine hatching. |
| `block_artifacts` | More lines of an 8-pixel grid, in both directions, where the image changes more than at the lines around them, as JPEG compression leaves, wherever the grid starts. Texture hides the faint blocks of a good JPEG, and blocks on under half of the image count in proportion. A pattern on an 8-pixel grid, such as an 8-pixel checkerboard, reads as blocks; one of 16 pixels steps on only every other line and does not. Unknown when either side is under 64 pixels. |
| `glare` | Clipped highlights surrounded by darker areas, such as a reflection on a photographed page. Within an eighth of the image from its edge they count in proportion to their distance from it, and not at all on it. Unknown on very small or narrow images. |
| `uneven_lighting` | A larger brightness change across the plain background, such as a shadow or vignette. Unknown when too little of the image is plain background. |
| `mixed_sharpness` | A larger gap between the sharpest and softest regions, as when part of a page is out of focus. Unknown when fewer than two regions have enough edges. |
| `grayscale_entropy` | More gray levels in use: photos score high and two-tone text low. |

Apart from `blur`, `edge_density` and `small_dimensions`, every indicator is
also unknown when the image has fewer than 256 pixels.

These are heuristics, not calibrated quality scores. The router takes the
maximum of each indicator independently across readable images, so an
indicator that is unknown for one image does not hide another image's value
or the image's other indicators. A measured 0 is a value, not unknown. It
considers the first four top-level image parts from user messages in the
current turn. System and developer messages do not end the turn; tool results
and earlier turns do not contribute images. It accepts only inline base64 PNG
or JPEG and never fetches URLs. After base64 decoding, each image is limited to
2 MiB of image data and 4,194,304 pixels, with dimensions of at least 3 × 3.
`low_contrast`, `sparsity`, `grayscale_entropy`, `blankness` and
`uneven_lighting` count every pixel. The other indicators read a copy reduced
to at most 384 pixels on the long side; `noise` and `block_artifacts` also
read up to 16 tiles of at most 96 × 96 pixels at full resolution, and
`mixed_sharpness` up to 16 placed where each region has the most detail.
Unreadable images do not contribute. If no image gives an indicator a value,
a score that uses it is unknown; a lower-priority image-presence decision can
provide the fallback.

For example, put this in a recipe whose strategy is `priority`, using model
aliases that accept images. Tune the illustrative thresholds to your traffic.

```yaml
signals:
  input_modality:
    - {name: has-image, modality: image}
projections:
  scores:
    - name: blur-score
      method: weighted_sum
      inputs:
        - {type: image_features, name: blur, value_source: raw, weight: 1}
    - name: layout-score
      method: weighted_sum
      inputs:
        - {type: image_features, name: edge_density, value_source: raw, weight: 1}
  mappings:
    - name: blur-band
      source: blur-score
      outputs:
        - {name: blurry, gte: 0.5}
    - name: layout-band
      source: layout-score
      outputs:
        - {name: dense, gte: 0.5}
        - {name: simple, lt: 0.5}
decisions:
  - name: difficult-image
    priority: 30
    rules:
      operator: OR
      conditions:
        - {type: projection, name: blurry, on_unknown: no_match}
        - {type: projection, name: dense, on_unknown: no_match}
    modelRefs: [{model: strong-vision}]
  - name: simple-image
    priority: 20
    rules: {type: projection, name: simple, on_unknown: no_match}
    modelRefs: [{model: standard-vision}]
  - name: image-fallback
    priority: 10
    rules: {type: input_modality, name: has-image}
    modelRefs: [{model: fallback-vision}]
```

A score can also read a single indicator. With the same `has-image` signal,
this sends faded scans to a stronger model; an image too small to measure
contrast takes the fallback:

```yaml
projections:
  scores:
    - name: contrast-score
      method: weighted_sum
      inputs:
        - {type: image_features, name: low_contrast, value_source: raw, weight: 1}
  mappings:
    - name: contrast-band
      source: contrast-score
      outputs:
        - {name: faded, gte: 0.5}
decisions:
  - name: faded-scan
    priority: 20
    rules: {type: projection, name: faded, on_unknown: no_match}
    modelRefs: [{model: strong-vision}]
  - name: image-fallback
    priority: 10
    rules: {type: input_modality, name: has-image}
    modelRefs: [{model: fallback-vision}]
```

## Dependencies and Limitations

- Projections make no additional model or storage calls; they consume signal
  results already computed for the request.
- A partition default is a fallback, not evidence that its member matched.
- Weighted sums do not automatically calibrate inputs from different signal
  families. Evaluate weights and mapping bands together on labeled traffic.
- Cycles between derived scores are rejected during validation.
- See the
  [`feedback` recipe](https://github.com/vllm-project/semantic-router/blob/v0.5.0/config/recipes/feedback/config.yaml)
  for an end-to-end example of scores and mappings, and
  [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml)
  for a partition.
