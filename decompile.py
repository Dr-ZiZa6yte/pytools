#!/usr/bin/env python3
"""
Internal utility to disassemble CPython .pyc files.
"""

from __future__ import annotations

import argparse
import dataclasses
import dis
import io
import logging
import marshal
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Iterable, Optional, Tuple

MAGIC_NUMBERS = {
    3394: "3.12",
    3375: "3.11",
    3360: "3.10",
    3351: "3.9",
    3339: "3.8",
    3290: "3.7",
    3250: "3.6",
    3180: "3.5",
    3130: "3.4",
}


@dataclasses.dataclass(frozen=True)
class PycHeader:
    magic_raw: bytes
    magic_lo16: int
    version_hint: str
    bitfield: int
    is_hash_based: bool
    source_stamp_or_hash: bytes
    extra: bytes = b""

    def pretty(self) -> str:
        return (
            f"# magic=0x{int.from_bytes(self.magic_raw, 'little'):08x} "
            f"(lo16={self.magic_lo16}) -> Python {self.version_hint}\n"
            f"# bitfield={self.bitfield} "
            f"({'hash-based' if self.is_hash_based else 'timestamp-based'})"
        )


class PycError(Exception):
    pass


def _detect_version(magic_raw: bytes) -> Tuple[int, str]:
    if len(magic_raw) != 4:
        raise PycError("invalid magic length")
    lo16 = struct.unpack("<H", magic_raw[:2])[0]
    return lo16, MAGIC_NUMBERS.get(lo16, f"unknown (magic={lo16})")


def _read_exact(f: BinaryIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise PycError("unexpected EOF")
    return b


def read_pyc_header(f: BinaryIO) -> PycHeader:
    """
    Layout (PEP 552):
      - 4 bytes: magic (LE)
      - 4 bytes: bitfield (0 => timestamp-based; else hash-based)
      - 8 bytes: timestamp+size (timestamp-based)/(if hash-based)
    """
    magic = _read_exact(f, 4)
    lo16, version_hint = _detect_version(magic)
    bitfield_bytes = _read_exact(f, 4)
    bitfield = struct.unpack("<I", bitfield_bytes)[0]
    payload = _read_exact(f, 8)
    return PycHeader(
        magic_raw=magic,
        magic_lo16=lo16,
        version_hint=version_hint,
        bitfield=bitfield,
        is_hash_based=bitfield != 0,
        source_stamp_or_hash=payload,
    )


def load_code_object(path: Path) -> Tuple[Optional[object], PycHeader, Optional[Exception]]:
    with path.open("rb") as f:
        header = read_pyc_header(f)
        try:
            code_obj = marshal.load(f)
            return code_obj, header, None
        except Exception as e:
            return None, header, e


def _iter_instructions_safely(code_obj) -> Iterable[dis.Instruction]:
    try:
        yield from dis.get_instructions(code_obj, show_caches=True, adaptive=False)  # type: ignore
    except TypeError:
        yield from dis.get_instructions(code_obj)


def disassemble(
    code_obj,
    stream: io.TextIOBase,
    indent: str = "    ",
    depth: int = 0,
    max_depth: Optional[int] = None,
) -> None:
    pad = indent * depth
    for instr in _iter_instructions_safely(code_obj):
        try:
            print(f"{pad}{instr.offset:4}  {instr.opname:<28} {instr.argrepr}", file=stream)
        except Exception as e:
            print(f"{pad}# FAILED TO FORMAT at {instr.offset}: {e}", file=stream)

    if max_depth is None or depth < max_depth:
        for const in getattr(code_obj, "co_consts", ()):
            if type(const) is type(code_obj):
                print(f"\n{pad}# nested code: {const.co_name}", file=stream)
                disassemble(const, stream, indent=indent, depth=depth + 1, max_depth=max_depth)


def write_disassembly(input_path: Path, output: io.TextIOBase, max_depth: Optional[int] = None) -> int:
    code_obj, header, err = load_code_object(input_path)
    print(f"# File: {input_path}", file=output)
    print(header.pretty(), file=output)

    if code_obj is None:
        print(f"# FAILED TO LOAD CODE OBJECT: {err}", file=output)
        return 1

    print("", file=output)
    disassemble(code_obj, output, max_depth=max_depth)
    return 0


def _resolve_output_target(base: Path, out_arg: str | None) -> Tuple[io.TextIOBase, Optional[Path]]:
    if out_arg == "-":
        return sys.stdout, None
    if out_arg is None:
        target = base.with_suffix(base.suffix + ".dis.txt")
        return target.open("w", encoding="utf-8"), target
    out_path = Path(out_arg)
    if out_path.exists() and out_path.is_dir():
        target = out_path / (base.name + ".dis.txt")
        return target.open("w", encoding="utf-8"), target
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path.open("w", encoding="utf-8"), out_path


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Disassemble CPython .pyc files.")
    p.add_argument("inputs", nargs="+", help=".pyc files")
    p.add_argument("-o", "--output", help="'-' for stdout, dir for multiple, or explicit file for single input")
    p.add_argument("--max-depth", type=int, default=None, help="limit nested disassembly depth")
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p.parse_args(argv)


def configure_logging(verbosity: int) -> None:
    if verbosity >= 2:
        level = logging.DEBUG
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    inputs = [Path(p) for p in args.inputs]
    if args.output and args.output != "-" and len(inputs) > 1:
        Path(args.output).mkdir(parents=True, exist_ok=True)

    exit_code = 0
    for inp in inputs:
        if not inp.exists():
            logging.error("File not found: %s", inp)
            exit_code = 2
            continue
        stream, created_path = _resolve_output_target(inp, args.output)
        try:
            rc = write_disassembly(inp, stream, max_depth=args.max_depth)
            exit_code = max(exit_code, rc)
            if created_path:
                print(f"[+] {created_path}")
        finally:
            if created_path is not None:
                stream.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
