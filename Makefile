# int-llm-postscript — MicroGPT in pure PostScript, verified bit-exact
# against the int-llm C Q16.48 integer oracle.
# SPDX-License-Identifier: Apache-2.0
#
#   make verify            — wide-Q16.48 inference gate
#   make verify-f12        — uniform-F12 stored-weight inference gate
#   make verify-train      — wide-Q16.48 full training gate
#   make verify-train-f12  — Q16.48 training with F12-at-export gate

GS     ?= gs
CC     ?= cc
INTLLM ?= ../int-llm
CFLAGS ?= -O3 -fwrapv -std=c11 -DFP_MATH_WITH_STDIO
SHA256 ?= $(shell if command -v sha256sum >/dev/null 2>&1; then echo sha256sum; else echo shasum -a 256; fi)
F12_SHA = 742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4

all: verify

# The C oracle, built from the sibling int-llm checkout.
gpt_int: $(INTLLM)/microgpt_int.c $(INTLLM)/fp_math.h
	$(CC) $(CFLAGS) -I$(INTLLM) -o $@ $(INTLLM)/microgpt_int.c

# ------------------------------------------------------------------
# Inference gate: run BOTH implementations, require byte-identical stdout.
# ------------------------------------------------------------------
verify: gpt_int model.mgw microgpt_infer.ps
	./gpt_int --load model.mgw > out_c.txt
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_infer.ps > out_ps.txt
	cmp out_c.txt out_ps.txt
	cmp out_c.txt expected_output.txt
	@echo "BIT-EXACT: PASS — C oracle and PostScript agree byte-for-byte (20/20 samples)"

# Standalone gate: no C compiler needed, checks against the committed golden file.
verify-ps: model.mgw microgpt_infer.ps
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_infer.ps > out_ps.txt
	cmp expected_output.txt out_ps.txt
	@echo "BIT-EXACT: PASS — PostScript matches committed golden output (20/20 samples)"

run: model.mgw microgpt_infer.ps
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_infer.ps

# Same Q16.48 runtime, loading the canonical MGW v1/int64 uniform-F12 grid.
verify-f12: gpt_int uniform-f12.mgw microgpt_infer.ps microgpt_infer_f12.ps
	./gpt_int --load uniform-f12.mgw > out_f12_c.txt
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_infer_f12.ps > out_f12_ps.txt
	cmp out_f12_c.txt out_f12_ps.txt
	@test "$$($(SHA256) uniform-f12.mgw | cut -d ' ' -f 1)" = "$(F12_SHA)"
	@echo "BIT-EXACT F12: PASS — Q16.48 runtime agrees and checkpoint SHA-256 is pinned"

run-f12: uniform-f12.mgw microgpt_infer.ps microgpt_infer_f12.ps
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_infer_f12.ps

# ------------------------------------------------------------------
# Training gate: reproduce a fresh deterministic C training run.
# The C oracle runs inside oracle/ so both sides save the same filename
# "model_trained.mgw" — the "saved ..." stdout lines must match too.
# ------------------------------------------------------------------
input.txt:
	sh $(INTLLM)/scripts/download_input.sh $@

verify-train: gpt_int input.txt microgpt_train.ps
	mkdir -p oracle
	ln -sf ../input.txt oracle/input.txt
	cd oracle && ../gpt_int --save model_trained.mgw > ../out_train_c.txt
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_train.ps > out_train_ps.txt
	cmp out_train_c.txt out_train_ps.txt
	cmp oracle/model_trained.mgw model_trained.mgw
	@echo "BIT-EXACT TRAINING: PASS — 5000-step stdout and trained model byte-identical"

# Training and Adam remain Q16.48. Only the nine weight tensors are rounded
# to F12 while the completed checkpoint is serialized; tokenizer/RNG metadata
# stay byte-identical int64 values in the ordinary MGW v1 container.
verify-train-f12: gpt_int input.txt model.mgw uniform-f12.mgw microgpt_train.ps microgpt_train_f12.ps
	mkdir -p oracle-f12
	ln -sf ../input.txt oracle-f12/input.txt
	cd oracle-f12 && ../gpt_int --save model_trained_f12.mgw > ../out_train_f12_c.txt
	$(GS) -q -dBATCH -dNODISPLAY -dNOSAFER microgpt_train_f12.ps > out_train_f12_ps.txt
	cmp out_train_f12_c.txt out_train_f12_ps.txt
	cmp model.mgw oracle-f12/model_trained_f12.mgw
	cmp uniform-f12.mgw model_trained_f12.mgw
	@test "$$($(SHA256) model_trained_f12.mgw | cut -d ' ' -f 1)" = "$(F12_SHA)"
	@echo "BIT-EXACT F12 TRAINING: PASS — Q16.48 updates and uniform-F12 export verified"

clean:
	rm -f gpt_int out_c.txt out_ps.txt err_ps.txt
	rm -f out_train_c.txt out_train_ps.txt model_trained.mgw
	rm -f out_f12_c.txt out_f12_ps.txt
	rm -f out_train_f12_c.txt out_train_f12_ps.txt model_trained_f12.mgw
	rm -rf oracle oracle-f12

.PHONY: all verify verify-ps verify-f12 verify-train verify-train-f12
.PHONY: run run-f12 clean
