export OMP_NUM_THREADS := 1
export LC_ALL := C

.NOTPARALLEL:
.PHONY: check proofs mutations native regen clean

check: proofs mutations native

proofs:
	python3 -I -B verify.py
	python3 -I -O -B verify.py
	python3 -I -B -W error verify.py
	sha256sum --strict --check SHA256SUMS

mutations:
	python3 -I -B -W error mutations.py

native:
	$(MAKE) -C native check
	python3 -I -B -W error conformance.py

regen:
	python3 -I -B -W error verify.py --write

clean:
	$(MAKE) -C native clean
