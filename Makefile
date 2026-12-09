METAL       ?= xcrun -sdk macosx metal
METALLIB    ?= xcrun -sdk macosx metallib
ifeq ($(origin CXX),default)
CXX         := xcrun -sdk macosx clang++
endif
MACOS_MIN   ?= 26.4

BUILD_DIR   := build
METALLIB_OUT := $(BUILD_DIR)/zen_qsa.metallib
TEST_BIN    := $(BUILD_DIR)/test_qsa_metal
BENCH_BIN   := $(BUILD_DIR)/bench_qsa_metal

METAL_FLAGS := -std=metal4.0 -O3 -Wall -Wextra -Werror -mmacosx-version-min=$(MACOS_MIN) -I kernels
CXX_FLAGS   := -std=c++20 -O2 -Wall -Wextra -Werror -mmacosx-version-min=$(MACOS_MIN) -fobjc-arc -I kernels
LDFLAGS     := -framework Foundation -framework Metal

METAL_SRCS  := kernels/qsa_sparse_attention.metal kernels/qsa_block_indexer.metal
METAL_AIRS  := $(BUILD_DIR)/qsa_sparse_attention.air $(BUILD_DIR)/qsa_block_indexer.air

.PHONY: all test bench clean

all: $(METALLIB_OUT) $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.air: kernels/%.metal kernels/qsa_types.h | $(BUILD_DIR)
	$(METAL) $(METAL_FLAGS) -c $< -o $@

$(METALLIB_OUT): $(METAL_AIRS)
	$(METALLIB) $(METAL_AIRS) -o $@

$(TEST_BIN): src/test_qsa_metal.mm src/qsa_host_common.h kernels/qsa_types.h | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@ $(LDFLAGS)

$(BENCH_BIN): src/bench_qsa_metal.mm src/qsa_host_common.h kernels/qsa_types.h | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) $< -o $@ $(LDFLAGS)

test: $(METALLIB_OUT) $(TEST_BIN)
	./$(TEST_BIN) $(METALLIB_OUT)

bench: $(METALLIB_OUT) $(BENCH_BIN)
	./$(BENCH_BIN) $(METALLIB_OUT) $(BENCH_ARGS)

clean:
	rm -rf $(BUILD_DIR)
