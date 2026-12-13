# IGANet target and validation map

Audited public main checkouts: [core 6e20c89](https://github.com/iganets/iganet/tree/6e20c894d2ca2e820d63ab1937f86244e96f9408), [examples 4a07e4d](https://github.com/iganets/iganet-examples/tree/4a07e4d52fb35b98f265a0f5e772571e4296cbc5) and [unittests 8e44340](https://github.com/iganets/iganet-unittests/tree/8e443406a8d8b6f993d9ef0b218e54d96a7ed045).
The optional modules follow their own branches. Record the resolved SHAs when reproducing a run.

| Change | Existing CMake target(s) | Validation |
|---|---|---|
| Core helpers | `unittest_core` | Exact CTest name |
| Spline evaluation | `unittest_uniform_bspline_eval2`, `unittest_nonuniform_bspline_eval2`, `unittest_nurbs` | Pick the affected basis and dimensional coverage. |
| Boundary handling or patch connectivity | `unittest_boundary`, `unittest_multipatch` | Build and run affected tests independently. |
| Collocation | `unittest_collocation` | Exact CTest name; exercises Greville and refined point sets. |
| Neural network or solver | `unittest_iganet`, `unittest_solver`, `unittest_optimizer` | Pick the target matching the changed layer. |
| Poisson examples | `iganet_poisson`, `iganet_poisson2` | Build and run the selected executable separately; these are not registered by the examples module as CTest tests. Start from the example's documented runtime settings. |
| Docs and tutorials | `docs`, `iganet_tutorials` | Available when configured with `IGANET_BUILD_DOCS=ON`; tutorials aggregate executable targets, so do not select the aggregate for routine code checks. |
| Core consumption | `iganet::core` | CMake INTERFACE alias, not a standalone compilation target. Compile a concrete consumer. `iganet_pch` is internal and conditional. |

Both optional modules derive executable targets from the basename of a top-level `src/*.cxx`; the unit-test module also registers an identical CTest name. A newly added file requires reconfiguration because the source glob does not use `CONFIGURE_DEPENDS`. This starter adds no CMake target.

## CPU validation from the core root

Set `Torch_DIR` to the directory containing `TorchConfig.cmake`. Use a fresh build directory; disabling OpenMP makes the baseline independent of an OpenMP installation. Re-enable the relevant options in separate integration builds when changing those paths.

```bash
cmake -S . -B build-agent-cpu \
  "-DTorch_DIR=${Torch_DIR:?set the directory containing TorchConfig.cmake}" \
  -DIGANET_BUILD_CPUONLY=ON -DIGANET_WITH_OPENMP=OFF \
  '-DIGANET_OPTIONAL=unittests[main];examples[main]' \
  -DCMAKE_BUILD_TYPE=Release
ctest --test-dir build-agent-cpu -N
bash scripts/agent-check.sh build-agent-cpu unittest_collocation
bash scripts/agent-check.sh build-agent-cpu iganet_poisson --build-only
```

With a multi-config generator, set `IGANET_AGENT_CONFIG=Release` for both build and test. Example output and runtime evaluation are separate from the build. Do not treat a Poisson build as a transient-heat regression. The proposed heat regression should observe a two-mode analytical solution at several times, checking the boundary values and the two decay rates independently of loss. No transient heat target is added by this draft.
