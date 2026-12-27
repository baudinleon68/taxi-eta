.PHONY: setup data

setup:
	uv sync

data:
	./scripts/download_data.sh 2025 01
	./scripts/download_data.sh 2025 02
