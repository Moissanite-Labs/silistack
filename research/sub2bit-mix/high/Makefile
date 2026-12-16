CC = gcc
PYTHON ?= python3
CFLAGS := -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -fopenmp
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OMP_WAIT_POLICY := PASSIVE
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1

../build/high.so: fit.c
	mkdir -p ../build
	$(CC) $(CFLAGS) -fPIC -shared $< -lm -o $@

.PHONY: fit
fit: ../build/high.so
	$(PYTHON) -I -B fit.py

.PHONY: check
check: ../build/high-check
	ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 $<

../build/high-check: check.c fit.c
	mkdir -p ../build
	$(CC) $(CFLAGS) -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie check.c -lm -o $@
