.PHONY: install lint clean

install:
	sh install.sh

lint: export PATH := $(CURDIR)/.venv/bin:$(PATH)
lint:
	flake8 .
	mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports \
		--disallow-untyped-defs --check-untyped-defs

clean:
	rm -rf .mypy_cache .pytest_cache __pycache__
	for dir in src tests; do \
		if [ -d "$$dir" ]; then \
			find "$$dir" -type d -name __pycache__ -prune -exec rm -rf {} +; \
		fi; \
	done
