## How to build docs

Run all commands below from the `docs/` directory.

1. Install `doxygen` and `graphviz`:

   ```bash
   sudo apt-get install doxygen graphviz
   ```

2. Create a Python virtual environment and install the documentation dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install -r ./requirements.txt
   ```

3. Generate Doxygen XML:

   ```bash
   doxygen
   ```

4. Build the Sphinx HTML documentation (`make html` also generates `python/mscclpp/_version.py` via `setuptools-scm`):

   ```bash
   make html
   ```

5. The built HTML files are written to `_build/html/`.
