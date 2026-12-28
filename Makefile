.PHONY: install run debug lint clean

install:
	@echo "Installing project dependencies..."
	@sh install.sh

run:
	@echo "Starting the RAG CLI..."
	@uv run python -m src $(ARGS)

debug:
	@echo "Starting the Python debugger..."
	@uv run python -m pdb -m src $(ARGS)

lint: export PATH := $(CURDIR)/.venv/bin:$(PATH)
lint:
	@echo "Checking Python style and types..."
	@flake8 .
	@mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports \
		--disallow-untyped-defs --check-untyped-defs

clean:
	@echo "Cleaning Python caches..."
	@rm -rf .mypy_cache .pytest_cache __pycache__
	@for dir in src tests; do \
		if [ -d "$$dir" ]; then \
			find "$$dir" -type d -name __pycache__ -prune -exec rm -rf {} +; \
		fi; \
	done
