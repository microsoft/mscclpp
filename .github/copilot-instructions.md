# Project Contribution Guidelines

This document outlines a few useful informations for contributing to this project.

## C/C++ Headers Layout
This project places public C/C++ API headers under `include/mscclpp/` and internal headers under `src/core/include/` and `src/ext/*/include/` (for example, `src/ext/collectives/include/` and `src/ext/ep/include/`). Headers in `include/mscclpp/` define the public API of the project; headers under `src/**/include/` are internal headers used only within the project.

When adding new headers, place them in the appropriate directory based on their intended usage (public API vs. internal use). To prevent confusion, do not use duplicate header names across public and internal include directories.

Symbols declared in public headers must be properly documented using Doxygen-style comments, except forward declarations and private class members. In a few cases, we may need to add declarations in public headers that are not intended for public use. In such cases, declare them under `mscclpp::detail` namespace, where we do not necessarily document every symbol.

## License Header
A license header must be included at the top of each source code file in the project.

For Python source code:
```python
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
```

For C/C++/CUDA source code:
```cpp
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.
```

## Formatting
If you have modified any code in the project, run `./tools/lint.sh` to automatically format the entire source code before finishing iterations. Note that this script formats only files that are tracked by git, so if you have added new files, make sure to `git add` them first.

## Building and Testing
The following commands are commonly used for building and testing the project. See `docs/quickstart.md` for more detailed instructions.

For building libraries and tests:
```bash
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DMSCCLPP_BUILD_TESTS=ON ..
make -j$(nproc)
cd ..
```

For testing after successful build:
```bash
# To run tests with two GPUs - two is enough for most tests
mpirun -np 2 ./build/bin/mp_unit_tests
# To run tests excluding IB-related ones (when IB is not available)
mpirun -np 2 ./build/bin/mp_unit_tests --filter=-Ib
```

For building a Python package (select the matching platform extra: `cuda12`, `cuda13`, `rocm6`, or `rocm7`):
```bash
python3 -m pip install -e ".[cuda12]"
```

For Python tests (build the native test extension with `MSCCLPP_BUILD_TESTS=ON`):
```bash
CMAKE_ARGS="-DMSCCLPP_BUILD_TESTS=ON" python3 -m pip install -e ".[cuda12,test]"
# Run tests with 8 GPUs - adjust the number as needed
mpirun -np 8 python3 -m pytest ./python/test/test_mscclpp.py -vx
```

For building documentation (see dependencies in `docs/requirements.txt`):
```bash
cd docs
doxygen
make html
cd ..
```
