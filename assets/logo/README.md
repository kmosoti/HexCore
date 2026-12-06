# HexCore Visual Identity (Canonical Port-Gate Hexagon)

**Status:** Canonicalized (tracked in [#4](https://github.com/kmosoti/HexCore/issues/4)).

The canonical HexCore emblem pairs a solid copper-terracotta hexagonal kernel with six cyan port channels and a segmented slate containment perimeter.

## Geometric Semantics

Each geometric layer maps directly onto HexCore's hexagonal runtime architecture:

- **Solid Inner Hexagon (`#EA580C` / `#C2410C` / `#B43B14`).** Represents `hexcore-kernel`: deterministic `#![no_std]` state transitions closed against ambient I/O.
- **Six Radial Port Channels & Gate Nodes (`#38BDF8` / `#0284C7`).** Represents `hexcore-ports`: explicit, proof-gated trait channels connecting the pure kernel to outer adapters.
- **Segmented Outer Hexagon (`#64748B` / `#334155`).** Represents the split-trust supervisor, WebAssembly (WASM) script sandbox, and OS kernel confinement perimeter.

## Canonical Vector Assets

- [hexcore-mark.svg](hexcore-mark.svg): Square geometric mark for favicons, avatars, and badges.
- [hexcore-wordmark-light.svg](hexcore-wordmark-light.svg): Horizontal lockup for light backgrounds (`#F8FAFC` card, `#334155` containment perimeter, `#0284C7` port gates, copper-terracotta kernel, `#0F172A` wordmark).
- [hexcore-wordmark-dark.svg](hexcore-wordmark-dark.svg): Horizontal lockup for dark backgrounds (`#0F172A` card, `#64748B` containment perimeter, `#38BDF8` port gates, copper-terracotta kernel, `#F8FAFC` wordmark).

## Palette Tokens

| Token | Hex | Role |
| :--- | :--- | :--- |
| **Kernel Copper** | `#EA580C` / `#C2410C` / `#B43B14` | Pure Rust Sans-I/O kernel core |
| **Port-Gate Cyan** | `#38BDF8` / `#0284C7` | Explicit hexagonal port channels and gate nodes |
| **Containment Slate** | `#64748B` / `#334155` | Outer split-trust containment perimeter |
| **Backdrop Dark** | `#0F172A` | Dark-mode header backdrop |
| **Surface Paper** | `#F8FAFC` | Light-mode header backdrop |

## Archived Exploration Concepts

Earlier visual exploration concepts remain under `concepts/` for historical provenance:

- [concept-a-prism.png](concepts/concept-a-prism.png)
- [concept-b-monolith.png](concepts/concept-b-monolith.png)
- [concept-c-emblem.png](concepts/concept-c-emblem.png)
