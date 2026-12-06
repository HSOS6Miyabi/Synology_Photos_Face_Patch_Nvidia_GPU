#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Patch only the known ELF64 x86-64 Photos ABI, including sectionless ELF."""
import argparse
import pathlib
import struct

IE_LOAD = b"_ZN15InferenceEngine4Core11LoadNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE"
CUDA_LOAD = IE_LOAD.replace(b"LoadNetwork", b"CudaNetwork")
IE_LIB = b"libinference_engine.so"
SHIM = b"libspcuda.so"
PLATFORM = {
    b"_ZN9synophoto6plugin8platform20IsSupportedIENetworkEv": 1,
    b"_ZN9synophoto6plugin8platform23IsSupportedIENetworkGpuEv": 0,
    b"_ZN9synophoto6plugin8platform18IsSupportedConceptEv": 1,
}
LEGACY = b"_ZN9synophoto6plugin7network9IeNetwork11IsSupportedEv"


class ELF:
    def __init__(self, data):
        self.data = bytearray(data)
        if len(data) < 64 or data[:6] != b"\x7fELF\x02\x01" or self.unpack("HH", 16) != (3, 62):
            raise ValueError("expected little-endian x86-64 ELF shared library")
        phoff, = self.unpack("Q", 32)
        phentsize, phnum = self.unpack("HH", 54)
        if phentsize != 56 or not 0 < phnum < 1024:
            raise ValueError("invalid program header table")
        self.loads = []
        dynamic = None
        for i in range(phnum):
            typ, flags, off, addr, _, size, mem, _ = self.unpack("IIQQQQQQ", phoff + i * phentsize)
            if off + size > len(data):
                raise ValueError("invalid segment bounds")
            if typ == 1:
                self.loads.append((off, addr, size, flags))
            if typ == 2:
                dynamic = (off, size)
        if dynamic is None:
            raise ValueError("missing PT_DYNAMIC")
        self.tags = {}
        off, size = dynamic
        for pos in range(off, off + size, 16):
            tag, val = self.unpack("QQ", pos)
            if tag == 0:
                break
            self.tags.setdefault(tag, []).append(val)
        self.strtab = self.offset(self.tag(5), self.tag(10))
        self.strsize = self.tag(10)
        self.symtab = self.offset(self.tag(6), 24)
        if self.tag(11) != 24:
            raise ValueError("unsupported ELF symbol entry size")
        if 4 in self.tags:
            self.count = self.unpack("II", self.offset(self.tag(4), 8))[1]
        elif 0x6ffffef5 in self.tags:
            self.count = self.gnu_count()
        else:
            raise ValueError("missing symbol hash table")
        if not 0 < self.count < 1000000:
            raise ValueError("invalid dynamic symbol count")
        self.offset(self.tag(6), 24 * self.count)
        self.symbols = {}
        for i in range(self.count):
            name, info, other, shndx, value, size = self.unpack("IBBHQQ", self.symtab + 24*i)
            self.symbols.setdefault(self.string(name), []).append((name, info, shndx, value, size))

    def unpack(self, fmt, pos):
        if pos < 0 or pos + struct.calcsize("<" + fmt) > len(self.data):
            raise ValueError("ELF data out of bounds")
        return struct.unpack_from("<" + fmt, self.data, pos)

    def tag(self, tag):
        if len(self.tags.get(tag, [])) != 1:
            raise ValueError("missing or duplicate ELF tag %d" % tag)
        return self.tags[tag][0]

    def offset(self, address, size, executable=False):
        for off, addr, length, flags in self.loads:
            if addr <= address and address + size <= addr + length and (not executable or flags & 1):
                return off + address - addr
        raise ValueError("ELF virtual address outside file segment")

    def string(self, offset):
        if not 0 <= offset < self.strsize:
            raise ValueError("invalid dynamic string offset")
        start = self.strtab + offset
        end = self.data.find(b"\0", start, self.strtab + self.strsize)
        if end < 0:
            raise ValueError("unterminated dynamic string")
        return bytes(self.data[start:end])

    def gnu_count(self):
        address = self.tag(0x6ffffef5)
        off = self.offset(address, 16)
        buckets, start, bloom, shift = self.unpack("IIII", off)
        if not 0 < buckets < 1000000 or not 0 < bloom < 1000000:
            raise ValueError("invalid GNU hash header")
        table = address + 16 + bloom*8
        base = self.offset(table, buckets*4)
        maximum = max(self.unpack("I", base+4*i)[0] for i in range(buckets))
        if maximum == 0:
            return start
        if maximum < start or maximum > 1000000:
            raise ValueError("invalid GNU hash bucket")
        chain = table + buckets*4 + 4*(maximum-start)
        for i in range(1000000-maximum):
            word, = self.unpack("I", self.offset(chain+4*i, 4))
            if word & 1:
                return maximum+i+1
        raise ValueError("unterminated GNU hash chain")

    def symbol(self, name, defined):
        entries = [x for x in self.symbols.get(name, []) if bool(x[2]) == defined]
        if len(entries) != 1:
            raise ValueError("missing or ambiguous symbol: " + name.decode())
        return entries[0]

    def replace_string(self, index, old, new):
        if self.string(index) != old or len(new) > len(old):
            raise ValueError("invalid dynamic string replacement")
        # A suffix can be shared by the linker with another symbol.
        for entries in self.symbols.values():
            for other, *_ in entries:
                if index < other < index + len(old):
                    raise ValueError("shared dynamic string suffix")
        self.data[self.strtab+index:self.strtab+index+len(old)] = new.ljust(len(old), b"\0")

    def return_bool(self, name, value):
        _, info, _, addr, length = self.symbol(name, True)
        if info & 15 != 2:
            raise ValueError("expected a function: " + name.decode())
        code = b"\x31\xc0" + (b"\xff\xc0" if value else b"") + b"\xc3"
        pos = self.offset(addr, min(length, 10), True)
        prefix = 4 if self.data[pos:pos+4] == b"\xf3\x0f\x1e\xfa" else 0
        if length < prefix + len(code):
            raise ValueError("function too short: " + name.decode())
        self.data[pos+prefix:pos+prefix+len(code)] = code

    def patch_model(self, engine_names):
        name, info, _, _, _ = self.symbol(IE_LOAD, False)
        if info & 15 not in (0, 2):
            raise ValueError("unsupported LoadNetwork symbol type")
        for symbol, entries in self.symbols.items():
            if (symbol != IE_LOAD and symbol.startswith(b"_ZN15InferenceEngine4Core11LoadNetwork")
                    and any(entry[2] == 0 for entry in entries)):
                raise ValueError("model library imports another LoadNetwork overload: " + symbol.decode())
        needed = [i for i in self.tags.get(1, []) if self.string(i) in engine_names]
        if len(needed) != 1:
            raise ValueError("missing unique original inference engine dependency")
        if 0x6ffffffe in self.tags:
            addr = self.tag(0x6ffffffe)
            for _ in range(self.tag(0x6fffffff)):
                _, _, filename, _, next_offset = self.unpack("HHIII", self.offset(addr, 16))
                if filename == needed[0]:
                    raise ValueError("versioned inference-engine dependency is unsupported")
                if not next_offset:
                    break
                addr += next_offset
        self.replace_string(name, IE_LOAD, CUDA_LOAD)
        self.replace_string(needed[0], self.string(needed[0]), SHIM)
        return bytes(self.data)


def platform_patch(data):
    elf = ELF(data)
    for name, value in PLATFORM.items():
        elf.return_bool(name, value)
    return bytes(elf.data)


def model_patch(data, legacy=False, engine_names=(IE_LIB,)):
    elf = ELF(data)
    if legacy:
        elf.return_bool(LEGACY, 1)
    return elf.patch_model(engine_names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["platform", "model", "legacy-model", "inspect"])
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path, nargs="?")
    args = parser.parse_args()
    data = args.source.read_bytes()
    if args.kind == "inspect":
        elf = ELF(data)
        for name in elf.symbols:
            if b"IeNetwork" in name or b"IsSupported" in name or b"LoadNetwork" in name:
                print(name.decode())
        return
    if args.output is None or args.output.resolve() == args.source.resolve():
        parser.error("provide a separate output file")
    out = platform_patch(data) if args.kind == "platform" else model_patch(data, args.kind == "legacy-model")
    args.output.write_bytes(out)


if __name__ == "__main__":
    main()
