# Native binding comparison

This independent build compares pybind11 and nanobind on four serial deal.II
types in two dimensions. Each library exposes the same C++ operations from
`binding_probe.cc` and runs the same Python tests in a separate process.

The `DoFHandler` constructor keeps the triangulation alive for as long as
the Python handler owns its native object. After distributing DoFs, deal.II
owns the finite element in the handler's element collection. The test drops
both original Python names, checks the handler, distributes DoFs again with a
temporary `FE_Q`, and checks that deleting the handler releases the mesh.

## Build and test

Use Python 3.11 or newer, a C++ compiler compatible with the deal.II build,
and a complete deal.II CMake package. Use the same compiler, build type,
build parallelism and cache settings for both candidates.

```bash
python -m venv .venv
.venv/bin/python -m pip install pybind11==3.0.4 nanobind==2.13.0
export DEAL_II_DIR=/path/to/lib/cmake/deal.II

for binding in pybind11 nanobind; do
    case "$binding" in
      pybind11) binding_config=$(.venv/bin/python -m pybind11 --cmakedir) ;;
      nanobind) binding_config=$(.venv/bin/python -m nanobind --cmake_dir) ;;
    esac
    cmake -G Ninja -S runtime/cpp/discretization -B "build-$binding" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -Ddeal.II_DIR="$DEAL_II_DIR" -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
      "-D${binding}_DIR=$binding_config" -DPY_DEALII_BINDING="$binding"
    time env CCACHE_RECACHE=1 cmake --build "build-$binding" --parallel 6
    ctest --test-dir "build-$binding" --output-on-failure
    wc -c "build-$binding"/_binding_probe*.so
done
```

For repeated measurements, use `--clean-first` and the same cache setting.
The benchmark includes each library's required runtime in the build. Both
modules use the same release optimization, hidden symbol visibility, no LTO
and no stripping. This probe measures a small extension. Compile cost may
change as more types and dimensions are exposed.

## Results on Linux x86-64

Both candidates passed all three Python cases on both configurations. Each
line reports the wall times of two forced recompilations and the unstripped
extension sizes. The initial runs overlapped work on the same node. The
repeat runs reconfirmed the lifetime tests and built the candidates serially,
in reverse order.

| deal.II | Compiler | CPython | pybind11 3.0.4 | nanobind 2.13.0 |
| --- | --- | --- | --- | --- |
| 9.8.0 official Noble image | GCC 13.3.0 | 3.12.3 | 45.70 s, 24.14 s · 424,552 B | 17.96 s, 16.59 s · 287,128 B |
| 9.9.0-pre build-tree package | GCC 12.3.0 | 3.11.6 | 36.53 s, 29.58 s · 346,760 B | 30.63 s, 28.78 s · 346,176 B |

The second 9.8.0 run and the module sizes favor nanobind. The candidates were
close in the serial development comparison. The measured workload comprises
four 2D types and does not establish how either library scales to the full
runtime.
