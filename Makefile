PYTHON ?= python3

.PHONY: help test test-3mode test-site selftest doctor site site-serve smoke clean

help:
	@echo "SiliStack targets:"
	@echo "  make test       Run pure-CPU unit test suite (0 PyTorch, 0 GPU)"
	@echo "  make test-3mode Run 3x -I isolated parity across tests, doctor, plan, clone-plan, smoke --offline, selftest"
	@echo "  make selftest   Run silistack CLI selftest in isolated CPU mode"
	@echo "  make doctor     Run silistack doctor manifest and environment verification"
	@echo "  make test-site  Check that the Pages site's browser planner reproduces the CLI digests (needs node >= 18)"
	@echo "  make site       Stage the GitHub Pages site into _site/ (docs/ + stack_manifest.json)"
	@echo "  make site-serve Stage the site and serve it on http://127.0.0.1:8000"
	@echo "  make smoke      Run silistack hardened offline smoke verification (0 network calls)"
	@echo "  make clean      Remove build artifacts and Python bytecode caches"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silistack_cpu.py

selftest:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B silistack/cli.py selftest --json

doctor:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B silistack/cli.py doctor --json

smoke:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B silistack/cli.py smoke --offline --json

test-site:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHON=$(PYTHON) node tests/site_parity.mjs

site:
	rm -rf _site && mkdir _site
	cp -R docs/. _site/
	cp stack_manifest.json _site/stack_manifest.json
	touch _site/.nojekyll

site-serve: site
	$(PYTHON) -I -B -m http.server 8000 --bind 127.0.0.1 --directory _site

test-3mode:
	@set -eu; \
	out_b="$$(mktemp)"; out_ob="$$(mktemp)"; out_we="$$(mktemp)"; \
	trap 'rm -f "$${out_b:?}" "$${out_ob:?}" "$${out_we:?}"' EXIT; \
	for pair in \
		"tests/test_silistack_cpu.py" \
		"silistack/cli.py selftest --json" \
		"silistack/cli.py doctor --json" \
		"silistack/cli.py plan --model siligemma --json" \
		"silistack/cli.py clone-plan --model siliqwen --json" \
		"silistack/cli.py smoke --offline --json"; do \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B $$pair > "$$out_b"; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B $$pair > "$$out_ob"; \
		CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error $$pair > "$$out_we"; \
		cmp -s "$$out_b" "$$out_ob"; \
		cmp -s "$$out_b" "$$out_we"; \
	done; \
	cat "$$out_b"; \
	echo "R4_3X_ISOLATED_PARITY_PASS=1"

clean:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c 'import pathlib, shutil; r = pathlib.Path("."); [shutil.rmtree(p, ignore_errors=True) for p in list(r.glob("*.egg-info")) + [r / "build", r / "dist", r / ".pytest_cache", r / "_site"] if p.exists()]; [shutil.rmtree(p, ignore_errors=True) for p in r.rglob("__pycache__") if ".git" not in p.parts]; [p.unlink(missing_ok=True) for ext in ("*.pyc", "*.pyo") for p in r.rglob(ext) if ".git" not in p.parts]'
