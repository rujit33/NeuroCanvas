# DESIGN.md — VisualML Studio

**Direction.** VisualML is styled as a *drafting instrument*, not a dashboard: a neutral graphite
chassis (`#0B0B0C` page, `#101012` chrome, `#08080A` canvas well) built from 1px hairlines
(`#212227`, `#2C2E34`) and density rather than floating cards, so the graph is the only thing that
glows and every surface shift means something.

**Colour.** One accent does all the interactive work — signal amber `#FFB02E` (wash
`rgba(255,176,46,.12)`, ink `#1A1200`) for focus, selection, active scope and the primary action —
supported by exactly two semantic hues, `#57C98A` for success and `#FF6B5E` for destruction; the
eight block kinds get a deliberately desaturated archival-ink set (`#6FA8C9` input, `#9B92D1` conv,
`#D4A659` activation, `#5FB3B3` pool, `#A3BC6B` flatten, `#5FBC8F` linear, `#D18B63` dropout,
`#D1789B` output, `#C081C4` group) that reads as annotation, never as a rainbow.

**Type.** Two self-hosted families, no Inter: **Space Grotesk** (400/500/600/700) carries the
chrome with a tight `-0.01em` tracking and small-caps-style uppercase micro-labels at 10.5px, while
**IBM Plex Mono** (400/600, `tabular-nums`) owns every identifier, tensor shape, parameter and log
line — so numbers align in columns and the interface reads like an instrument readout.

---

## Rules applied

- **Restraint & hierarchy** — no drop shadows on content; chunking comes from hairlines, a three-step
  surface ramp, and a sharp type scale (10.5 / 12 / 13 / 15 / 18px).
- **Tactile micro-interactions** — every control declares its own `transition` at `120ms
  cubic-bezier(.2,0,0,1)`, lifts 1px on hover, returns to 0 and darkens on `:active`, and shows a
  2px amber focus ring only on `:focus-visible`.
- **Icons** — a hand-drawn 16px inline-SVG set plus a distinct geometric glyph per block kind
  (kernel grid, activation curve, pooling chevrons, fan-out dots…). No emoji anywhere.
- **Edge cases** — real empty states for the inspector, the palette search, the training dock and
  the model summary; a skeleton for the diagram render; overflow handled with `min-width: 0`,
  scroll containers and ellipsis rather than clipping.
- **Mobile** — the three panes stack into a scrollable column, the palette becomes a snap-scrolling
  chip rail, the toolbar wraps into labelled groups, and every control keeps a 32px minimum hit
  target.
