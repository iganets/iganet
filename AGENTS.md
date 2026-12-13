# IGANet agent instructions

Follow [CODESTYLE.md](CODESTYLE.md) and the owning repository’s formatter. Use the same [review rules](.agents/conventions.md) for implementation and review, and the [target map](.agents/targets.md) to choose the smallest relevant test. For independent optional-module checkouts, keep a local entry point with valid links.

- Make a focused change in the owning module. Reuse an existing extension point before changing public APIs or defaults. Put design rationale in the report and code invariants in comments. Preserve unrelated edits and user build trees; do not commit, push or switch branches without explicit approval. Report denied actions or missing prerequisites without bypassing them.
- For numerical changes, define the reference, observable and tolerance before editing. If correctness depends on assertions firing, verify the actual compile definitions.
- Run the applicable format checks, `git diff --check`, and the named CPU build/test through `scripts/agent-check.sh`. No aggregate builds or incidental clean/reconfigure. Update examples or docs if behavior changes. Report the exact commands and results, separating **Ran**, **Inspected**, and **Not run**. Do not downgrade a failing test to build-only, or report build-only or zero tests as passed.

For a read-only review or draft request, do not edit the checkout; stop at the requested review boundary.
