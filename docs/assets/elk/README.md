---
orphan: true
---

# Diagram sources

These JSON files define flow diagrams rendered with the Eclipse Layout Kernel
through `elkjs`. Edit these definitions, then regenerate the SVG outputs.

Use per-diagram profiles instead of separate layout engines:

- `airy`: spread-out explanatory diagrams. Uses spline routing and relaxed
  ordering so edges can behave more like a clean Graphviz flow.
- `structured`: normal left-to-right process diagrams where model order should
  be mostly preserved.
- `balanced`: compact row/column explanatory diagrams. Prefer rounded
  orthogonal routing for simple flows without overlap.
- `dense`: compact lifecycle/state/decision diagrams. Uses orthogonal routing,
  explicit ports, and rounded rendered bends.

Regenerate the committed SVG outputs with:

```bash
npm ci
npm run render:elk-diagrams
```

Generated SVG diagrams are committed under `docs/_static/diagrams/`, so a local
Sphinx build can use them without Node. CI also regenerates them before building
the site.

Give each diagram a descriptive `title` and a `description` of its relationships.
The renderer uses them for accessible SVG text. Labels can use `titleSize` and
`subtitleSize` when they need more room, but remain readable at article width.

Airy diagrams may add numeric `lane` hints to keep related nodes horizontally
aligned. The renderer still uses ELK for layer placement, then aligns nodes
within each lane and draws one smooth connector per visible edge so architecture
diagrams do not accumulate unnecessary routing breakpoints.

When a cross-lane edge would pass through another block, add an explicit edge
`route`, such as `below`, to reserve a clear channel around the intermediate
nodes.
