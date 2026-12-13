CC = gcc
PYTHON ?= python3
CFLAGS := -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror -fopenmp
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OMP_WAIT_POLICY := PASSIVE
export OMP_NUM_THREADS := 2
export OPENBLAS_NUM_THREADS := 1

.NOTPARALLEL:
.PHONY: all capture fit check kernels
all: capture fit

capture:
	OPENBLAS_NUM_THREADS=3 $(PYTHON) -I -B rebuild.py capture

fit: kernels
	$(PYTHON) -I -B rebuild.py fit

check: kernels
	$(PYTHON) -I -B -W error rebuild.py check

kernels: ../build/low.so
	$(MAKE) -C ../high ../build/high.so

../build/low.so: encode.c
	mkdir -p ../build
	$(CC) $(CFLAGS) -fPIC -shared $< -lm -o $@
