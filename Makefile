.DEFAULT_GOAL := check
export OMP_NUM_THREADS := 1
PYTHON ?= python3

include native/rules.mk

.PHONY: check certificates-check crosscheck mutations regenerate clean

# Keep the timed loop out of concurrent verification jobs even under make -j.
check: certificates-check crosscheck mutations
	$(MAKE) --no-print-directory benchmark

certificates-check:
	@set -eu; for mode in '-I -B' '-I -O -B' '-I -B -W error'; do \
		echo "Checking with $$mode"; \
		$(PYTHON) $$mode proofs/generate.py; \
		$(PYTHON) $$mode proofs/verify.py; \
	done
	sha256sum -c SHA256SUMS
	$(PYTHON) -I -B -W error tests/boundaries.py

regenerate:
	$(PYTHON) -I -B -W error proofs/generate.py --write .

crosscheck: native-check
	$(PYTHON) -I -B -W error tests/crosscheck.py

mutations: certificates-check native-check
	CC="$(CC)" HQQ_FLAGS="$(HQQ_FLAGS)" $(PYTHON) -I -B -W error tests/mutations.py

clean:
	rm -rf build
