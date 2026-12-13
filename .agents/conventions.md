# IGANet conventions for agent-assisted changes

Use this same list for implementation and review. For a finding, cite the rule
ID and a changed file/line. Clearly label proposed general improvements outside
the change as follow-up ideas, not blockers.

| ID | Rule | Verification | Default impact |
|---|---|---|---|
| STYLE-01 | Follow owning CODESTYLE: lowercase namespaces and enumerator values; PascalCase class and template parameter names; snake_case type aliases. Use repository formatter (core: 2 spaces, no tabs, attached braces, 80-column setting). Do not reformat unrelated code. | Pinned formatting hook, diff check, names reviewed against nearby code | Required |
| LAYOUT-01 | Put generic C++20 logic in the owning core header area under include/iganet; keep application code and tests in their appropriate modules. Existing consumers link iganet::core. Do not import G+Smo naming rules. | Paths and CMake diff | Required |
| API-01 | Preserve existing source/API behavior and default numerical results unless the task intentionally changes them. Document a breaking change and update relevant callers. | Diff, callers, focused regression | Required |
| TENSOR-01 | Preserve or explicitly document shape, axis order, dtype, device and autograd behavior affected by a change. Avoid silent device copies and unintended graph detachments. | Focused CPU test; backend test if touched; review of tensor operations | Required when applicable |
| NUM-01 | For changed numerical behavior, predefine a reference, observable and justified tolerance. For PDEs, test applicable initial/boundary conditions and a solution-level observable separately from training loss. Keep seeds and inputs reproducible; do not hide a regression by weakening the tolerance. | Analytical/manufactured solution or established independent reference | Required when applicable |
| BUILD-01 | Use CMake 3.24 or newer, LibTorch and an out-of-source build. Build only named targets through the helper, with at most two parallel jobs. Use a separate CPU-validation tree. | Wrapper output and selected CMake cache | Required |
| TEST-01 | Build and run the relevant named CPU test. For a changed backend, run its tests where available or report them as not run. An example build is not an example run; zero registered tests is not a pass. | Exact CTest result; explicit logs for example/backend runs | Required |
| DOC-01 | Explain invariants or surprising decisions in comments, not the edit history. Update public docs or examples when the interface or usage changes. | Diff review | Required when applicable |

## Evidence in the handoff

For each check, give the command, selected target and outcome. Use **Ran**
for executed checks, **Inspected** for conclusions from reading source, and
**Not run** for anything unverified. For numerical tests also name the reference
and tolerance. A useful review finding includes the rule ID, location, concrete
impact, and evidence.
