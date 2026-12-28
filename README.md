# RAG against the machine

The `index` command builds a searchable TF-IDF index of vLLM's code and documentation.

## From raw files to the saved index

![Python and text files become chunks, tokens and TF-IDF weights linked to source locations](docs/indexing.svg)

## Commands

Run from the project root with uv installed and the vLLM repository under `data/raw/`.

| Make | Direct command | What it does |
|---|---|---|
| `make install` | `sh install.sh` | Install locked dependencies, preferring the current user's goinfre. |
| `make run` | `uv run python -m src` | List available commands. |
| `make run ARGS="index --help"` | `uv run python -m src index --help` | Show indexing options and defaults. |
| `make run ARGS="index"` | `uv run python -m src index` | Build or replace the default index. |
| `make debug` | `uv run python -m pdb -m src` | Start the CLI in the Python debugger. |
| `make debug ARGS="index"` | `uv run python -m pdb -m src index` | Debug indexing. Type `c` to continue or `q` to quit. |

For a standard uv setup, `uv sync` installs dependencies without running the goinfre setup script.

### Index options

| Option | Default | What it controls |
|---|---|---|
| `--max_chunk_size`, `-m` | `2000` | Maximum characters per chunk, from 1 to 2,000. |
| `--raw_dir`, `-r` | `data/raw` | Directory to scan for Python, Markdown and text files. |
| `--output_dir`, `-o` | `data/processed` | Directory where the command writes `index.joblib`. |

These equivalent commands build a separate index with smaller chunks. Run either one.

```sh
uv run python -m src index --max_chunk_size 1000 --raw_dir data/raw --output_dir data/processed/small
make run ARGS="index -m 1000 -r data/raw -o data/processed/small"
```

### Checks and cleanup

| Command | What it does |
|---|---|
| `make lint` | Check code style with flake8 and types with mypy. |
| `make clean` | Remove Python and test caches while keeping the environment and index. |
| `uv run python -m unittest discover -s tests -v` | Run the local tests if the untracked `tests/` directory and supplied files are present. |
