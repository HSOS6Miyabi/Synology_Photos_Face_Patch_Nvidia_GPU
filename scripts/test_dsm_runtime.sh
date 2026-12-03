#!/usr/bin/env bash
set -euo pipefail
toolchain=$1
photos_lib=$2
program=$3
shift 3
sysroot=$(find "$toolchain" -type d -name sys-root -print -quit)
test -n "$sysroot"
loader=$(find "$sysroot" -name ld-linux-x86-64.so.2 -print -quit)
test -n "$loader"
libs=$(find "$sysroot" \( -name libc.so.6 -o -name libstdc++.so.6 -o -name libgcc_s.so.1 -o -name libpthread.so.0 -o -name libdl.so.2 -o -name libm.so.6 \) -printf '%h\n' | sort -u | paste -sd:)
test -n "$libs"
# Invoke the target loader itself, using the official target runtime libraries.
unset LD_LIBRARY_PATH
paths="$libs:$photos_lib"
"$loader" --inhibit-cache --library-path "$paths" --list "$program" | tee /tmp/dsm-runtime-libraries.txt
grep -E "libc\\.so\\.6 => $sysroot/" /tmp/dsm-runtime-libraries.txt
grep -E "libstdc\\+\\+\\.so\\.6 => $sysroot/" /tmp/dsm-runtime-libraries.txt
"$loader" --inhibit-cache --library-path "$paths" "$program" "$@"
echo 'PASS official DSM 7.2 runtime loader and C++ ABI'
