CXX ?= g++
# ARCH=-march=native tunes the binary for this machine; `make ARCH=` builds a portable binary.
ARCH ?= -march=native
CXXFLAGS ?= -std=c++17 -O3 $(ARCH) -Wall -Wextra -Isrc
LDFLAGS ?= -fopenmp
CXXFLAGS += -fopenmp -MMD -MP

BUILD := build
LIB_SRC := src/json.cpp src/sha256.cpp src/vic.cpp src/tokenizer.cpp src/model.cpp src/convert.cpp
LIB_OBJ := $(LIB_SRC:src/%.cpp=$(BUILD)/%.o)

all: $(BUILD)/vic

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/tests.o: tests/tests.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/vic: $(LIB_OBJ) $(BUILD)/main.o
	$(CXX) $^ -o $@ $(LDFLAGS)

$(BUILD)/tests: $(LIB_OBJ) $(BUILD)/tests.o
	$(CXX) $^ -o $@ $(LDFLAGS)

-include $(LIB_OBJ:.o=.d) $(BUILD)/main.d $(BUILD)/tests.d

test: $(BUILD)/tests
	./$(BUILD)/tests

clean:
	rm -rf $(BUILD) *.vic

.PHONY: all test clean
