CXX ?= g++
CC ?= gcc
CXXFLAGS ?= -O2 -Wall -Wextra -Werror
.PHONY: all test clean
all: build/libspcuda.so
build/libinference_engine.so: src/link_stub.c
	mkdir -p build
	$(CC) -shared -fPIC -Wl,-soname,libinference_engine.so -o $@ $<
build/libspcuda.so: src/bridge.cpp build/libinference_engine.so
	$(CXX) $(CXXFLAGS) -std=c++14 -shared -fPIC -fvisibility=hidden -Wl,-z,relro,-z,now -Wl,-soname,libspcuda.so -Wl,-rpath,'$$ORIGIN' -Wl,--no-as-needed -Lbuild -linference_engine -Wl,--as-needed -ldl -o $@ $<
test: all
	python3 -m unittest discover -s tests -v
clean:
	rm -rf build
