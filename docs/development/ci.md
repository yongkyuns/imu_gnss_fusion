# CI And Pages Deployment

The CI workflows cover the following boundaries:

- Independent navigation validation: SymPy fixture reproduction, theoretical comparisons, actual `f32` Rust model checks and synthetic behavior tests. The mathematical report is retained as an artifact.
- Rust validation on Linux and macOS: format, clippy, workspace build, workspace tests, selected tools binary checks, and `cargo doc`.
- iOS adapter and application build/tests on macOS.
- Hosted generic dataset validation: manifest/schema/checksum validation plus smoke profiling.
- GitHub Pages artifact assembly: wasm visualizer build, Sphinx docs build, static artifact validation, and upload.

```{figure} ../_static/diagrams/pages-artifact.svg
:alt: GitHub Pages artifact layout showing visualizer root and docs subdirectory.
:class: framed

Pages deployment preserves the visualizer at `/` and publishes the documentation site under `/docs/`.
```

The Pages artifact keeps the visualizer at the root and copies generated Sphinx HTML to `/docs/`:

```text
target/pages-site/
  index.html
  pkg/
  datasets/
  docs/
```

The generated Pages artifact is not committed. CI validates it before upload so broken wasm paths, missing docs, unsafe dataset paths, or missing static files fail before deployment.

## Navigation validation workflow

`.github/workflows/navigation-validation.yml` runs on pull requests and pushes
to `main`. It installs the pinned host reference dependencies, reproduces the
committed numerical fixture with `verify.py --check`, runs `navigation_theory`
and the navigation crate tests, then uploads `navigation-validation.json`.
Python remains outside the production dependency graph.

The normal workspace jobs cover native compilation, linting, tests and Rust
API documentation. The Pages job builds the same runtime for WebAssembly and
builds this Sphinx site with warnings treated as errors. Passing these jobs does
not characterize physical noise or qualify MCU timing.
