# HexCore Visual Identity (`Concept B: Monolith`)

**Status:** Ratified (`Concept B: Monolith`, tracked in [#4](https://github.com/kmosoti/HexCore/issues/4)).

The canonical HexCore emblem adapts **Concept B (Monolith)** into crisp dark and light vector SVG lockups while retaining the original workshop concepts under `concepts/` for provenance.

## Geometric Semantics

The nested hexagonal silhouette maps directly onto HexCore's concentric architecture:

- **Solid Inner Kernel (`#C2410C` / `#EA580C`).** Represents `hexcore-kernel`: deterministic `#![no_std]` state transitions closed against ambient I/O.
- **Terracotta Boundary Ring.** Represents `hexcore-ports`: the explicit trait and proof-token boundary separating the pure kernel from outer adapters.
- **Segmented Outer Containment Ring (`#1E293B` / `#CBD5E1`).** Represents the split-trust supervisor, WebAssembly (WASM) script sandbox, and OS kernel confinement perimeter with gated port notches.

## Canonical Vector Assets

- [hexcore-mark.svg](hexcore-mark.svg): Square Monolith emblem for favicons, avatars, and badges (crisp at 16px, 32px, and large sizes).
- [hexcore-wordmark-light.svg](hexcore-wordmark-light.svg): Horizontal lockup for light backgrounds (`#F8FAFC` card, `#1E293B` containment rings, `#C2410C` kernel, `#0F172A` wordmark).
- [hexcore-wordmark-dark.svg](hexcore-wordmark-dark.svg): Horizontal lockup for dark backgrounds (`#0F172A` card, `#CBD5E1` containment rings, `#EA580C` kernel, `#F8FAFC` wordmark).

## Palette Tokens

| Token | Hex | Role |
| :--- | :--- | :--- |
| **Kernel Terracotta** | `#C2410C` / `#EA580C` | Pure Rust Sans-I/O kernel and ports ring |
| **Containment Slate** | `#1E293B` / `#CBD5E1` | Outer split-trust containment perimeter |
| **Backdrop Dark** | `#0F172A` | Dark-mode header backdrop |
| **Surface Paper** | `#F8FAFC` | Light-mode header backdrop |

## Archived Workshop Concepts

| Concept | File | Decision |
| :--- | :--- | :--- |
| **A: Prism** | [concept-a-prism.png](concepts/concept-a-prism.png) | Archived (higher stroke complexity at 16px icon scale) |
| **B: Monolith** | [concept-b-monolith.png](concepts/concept-b-monolith.png) | **Ratified** (clearest nested-boundary silhouette across monochrome and small icon sizes) |
| **C: Emblem** | [concept-c-emblem.png](concepts/concept-c-emblem.png) | Archived (reads more as a monogram than a concentric boundary) |

### Concept Previews

| Concept A (Prism) | Concept B (Monolith — Ratified) | Concept C (Emblem) |
| :---: | :---: | :---: |
| ![Concept A Prism](concepts/concept-a-prism.png) | ![Concept B Monolith](concepts/concept-b-monolith.png) | ![Concept C Emblem](concepts/concept-c-emblem.png) |
