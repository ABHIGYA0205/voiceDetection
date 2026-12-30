.PHONY: help setup lint format-check format typecheck test test-python test-web test-noise-robustness api api-product api-antideepfake api-mock web benchmark benchmark-quick validate-asvspoof5-rights check-all audit-license audit-python audit-npm package-check clean

UV ?= $(shell which uv 2>/dev/null || echo "$$HOME/.local/bin/uv")
PYTHON ?= $(shell command -v python3.11 2>/dev/null || echo "/opt/homebrew/bin/python3.11")

help:
	@echo "VoiceShield Monorepo Commands:"
	@echo "  make setup       - Create .venv and install all dependencies (python + web)"
	@echo "  make lint        - Run ruff linter on Python codebase"
	@echo "  make format      - Format Python source (mutating)"
	@echo "  make format-check - Check Python formatting (non-mutating)"
	@echo "  make typecheck   - Run mypy type checker on Python codebase"
	@echo "  make test        - Run Python and Web test suites"
	@echo "  make test-python - Run pytest suite"
	@echo "  make test-web    - Run React/TypeScript test suite"
	@echo "  make test-noise-robustness - Run procedural false-HIGH prevention tests"
	@echo "  make api         - Start FastAPI dev server (real mode; requires weights/AASIST-L.pth)"
	@echo "  make api-product - Start FastAPI dev server with configs/product.yaml (adaptive VAD + gain conditioning)"
	@echo "  make api-antideepfake - Start API with the NII AntiDeepfake detector (non-commercial licence)"
	@echo "  make api-mock    - Start FastAPI dev server with mock weights for test/UI demo"
	@echo "  make web         - Start React Vite frontend dev server"
	@echo "  make benchmark   - Run full M3 benchmark suite including 10-minute soak test"
	@echo "  make benchmark-quick - Run quick M3 benchmark suite (10s soak test)"
	@echo "  make validate-asvspoof5-rights - Validate non-authorizing C4-A packet"
	@echo "  make check-all   - Run the complete local quality and supply-chain gate"
	@echo "  make clean       - Remove caches, build artifacts, and test reports"

setup:
	@if [ ! -d ".venv" ]; then \
		$(UV) venv --python $(PYTHON) .venv; \
	fi
	$(UV) sync --frozen --all-groups
	@if [ -d "apps/web" ] && [ -f "apps/web/package.json" ]; then \
		echo "Installing web app dependencies..."; \
		cd apps/web && npm ci; \
	fi

lint:
	$(UV) run --frozen ruff check src services tests scripts/validate_asvspoof5_rights_clarification.py

format:
	$(UV) run ruff format src services tests scripts/validate_asvspoof5_rights_clarification.py

format-check:
	$(UV) run --frozen ruff format --check src services tests scripts/validate_asvspoof5_rights_clarification.py

typecheck:
	$(UV) run --frozen mypy src services tests scripts/validate_asvspoof5_rights_clarification.py

test-python:
	$(UV) run --frozen pytest tests \
		--cov=voiceshield \
		--cov=services/api \
		--cov-report=term-missing \
		--cov-fail-under=88 \
		-ra

test-web:
	@if [ -d "apps/web" ] && [ -f "apps/web/package.json" ]; then \
		cd apps/web && npm test -- --run; \
	fi

test: test-python test-web

test-noise-robustness:
	$(UV) run --frozen pytest tests/test_noise_robustness.py -q

api:
	$(UV) run uvicorn services.api.main:app --reload --host 127.0.0.1 --port 8000

api-product:
	VOICESHIELD_CONFIG_PATH=configs/product.yaml $(UV) run uvicorn services.api.main:app --reload --host 127.0.0.1 --port 8000

api-antideepfake:
	VOICESHIELD_CONFIG_PATH=configs/antideepfake.yaml $(UV) run uvicorn services.api.main:app --reload --host 127.0.0.1 --port 8000

api-mock:
	VOICESHIELD_MOCK_MODEL=true $(UV) run uvicorn services.api.main:app --reload --host 127.0.0.1 --port 8000

web:
	@cd apps/web && npm run dev

benchmark:
	$(UV) run python -m voiceshield.benchmark.cli --soak-duration 600

benchmark-quick:
	$(UV) run python -m voiceshield.benchmark.cli --soak-duration 10 --iterations 20 --warmup 3

validate-asvspoof5-rights:
	$(UV) run --frozen python scripts/validate_asvspoof5_rights_clarification.py

# CVE-2026-137940 (pillow ImageMath) has no fixed release and is unreachable; see ci.yml.
audit-python:
	$(UV) export --frozen --all-extras --all-groups --no-emit-project --output-file "$${TMPDIR:-/tmp}/voiceshield-requirements.txt"
	$(UV) run --frozen pip-audit --disable-pip --require-hashes --ignore-vuln CVE-2026-137940 --requirement "$${TMPDIR:-/tmp}/voiceshield-requirements.txt"

audit-npm:
	cd apps/web && npm audit --audit-level=low

audit-license:
	$(UV) run --frozen python scripts/check_licenses.py

package-check:
	rm -rf dist
	$(UV) build
	$(UV) run --frozen python scripts/check_package_metadata.py

check-all: setup lint format-check typecheck validate-asvspoof5-rights test-python audit-python audit-npm audit-license package-check
	cd apps/web && npm run build && npm test -- --run && npx playwright install chromium --with-deps && npm run test:e2e && npm run test:e2e:live
	@echo "All checks passed successfully."

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
