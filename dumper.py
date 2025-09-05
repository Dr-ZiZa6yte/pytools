#!/usr/bin/env python3
"""
Internal: extract .pyc files from a PyInstaller archive (exe/PKG).
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import marshal
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import BinaryIO, Dict, Iterable, List, Optional, Tuple, Union
from uuid import uuid4 as _uuid4


# ------------------------------ data -----------------------------------------

MAGIC = b"MEI\014\013\012\013\016"     # PyInstaller cookie
HDR_V20_SIZE = 24
HDR_V21_SIZE = 88

# TOC entry: position, compr size, uncompr size, compressed?, type, name
@dataclasses.dataclass(frozen=True)
class TOCEntry:
    pos: int
    csize: int
    usize: int
    is_compressed: bool  # cf==1
    type_code: bytes     # b's', b'M', b'm', b'z', b'Z', ...
    name: str


class ArchiveError(Exception):
    pass


# ----------------------------- helpers ---------------------------------------

def _read_exact(f: BinaryIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise ArchiveError("unexpected EOF")
    return b


def _decode_utf8(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except Exception:
        return str(_uuid4())


def _safe_name(s: str) -> str:
    s = s.lstrip("/").strip()
    return s or str(_uuid4())


# ---------------------------- main archive -----------------------------------

class PyInstArchive:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._f: Optional[BinaryIO] = None
        self.size: int = 0
        self.cookie_off: int = -1
        self.ver: int = 0  # 20 or 21
        self.pyc_magic: bytes = b"\0" * 4
        self.pymaj: int = 0
        self.pymin: int = 0

        self.overlay_size: int = 0
        self.overlay_pos: int = 0
        self.toc_pos: int = 0
        self.toc_size: int = 0

        self.toc: List[TOCEntry] = []
        self._bare_paths: List[Path] = []

    # --- lifecycle ---

    def open(self) -> None:
        try:
            self._f = self.path.open("rb")
            self.size = self.path.stat().st_size
        except Exception as e:
            raise ArchiveError(f"open failed: {e}") from e

    def close(self) -> None:
        try:
            if self._f:
                self._f.close()
        finally:
            self._f = None

    #//--- parsing ---//

    def _seek(self, off: int) -> None:
        assert self._f is not None
        self._f.seek(off, os.SEEK_SET)

    def _read(self, n: int) -> bytes:
        assert self._f is not None
        return _read_exact(self._f, n)

    def locate_cookie(self) -> None:
        """
        Search backwards for MAGIC and set self.cookie_off.
        """
        if self.size < len(MAGIC):
            raise ArchiveError("file too small")

        step = 8192
        end = self.size
        while True:
            start = max(0, end - step)
            chunk = end - start
            if chunk < len(MAGIC):
                break
            self._seek(start)
            data = self._read(chunk)
            off = data.rfind(MAGIC)
            if off != -1:
                self.cookie_off = start + off
                break
            if start == 0:
                break
            end = start + len(MAGIC) - 1

        if self.cookie_off == -1:
            raise ArchiveError("cookie not found")

        #//--- sniff v20 vs v21 ---//
        self._seek(self.cookie_off + HDR_V20_SIZE)
        self.ver = 21 if b"python" in self._read(64).lower() else 20

    def read_header(self) -> None:
        """
        Layout (big-endian):
          v20: 8s i i i i          -> magic, pkg_len, toc_off, toc_len, pyver
          v21: 8s I I i i 64s      -> magic, pkg_len, toc_off, toc_len, pyver, name
        """

        self._seek(self.cookie_off)
        if self.ver == 20:
            magic, pkg_len, toc_off, toc_len, pyver = struct.unpack(
                "!8siiii", self._read(HDR_V20_SIZE)
            )
        else:
            magic, pkg_len, toc_off, toc_len, pyver, _name = struct.unpack(
                "!8sIIii64s", self._read(HDR_V21_SIZE)
            )

        if magic != MAGIC:
            raise ArchiveError("invalid magic")

        if pyver >= 100:
            self.pymaj, self.pymin = divmod(pyver, 100)
        else:
            self.pymaj, self.pymin = divmod(pyver, 10)

        tail = self.size - self.cookie_off - (HDR_V21_SIZE if self.ver == 21 else HDR_V20_SIZE)
        self.overlay_size = pkg_len + tail
        self.overlay_pos = self.size - self.overlay_size
        self.toc_pos = self.overlay_pos + toc_off
        self.toc_size = toc_len

    def read_toc(self) -> None:
        """
        TOC stream:
          [entry_size:i][off:I][csize:I][usize:I][cf:B][tf:c][name:bytes]
        """

        self._seek(self.toc_pos)
        end = self.toc_pos + self.toc_size
        self.toc.clear()

        while self._f and self._f.tell() < end:
            (entry_size,) = struct.unpack("!i", self._read(4))
            base = struct.calcsize("!iIIIBc")
            off, csize, usize, cf, tf, name_raw = struct.unpack(
                f"!IIIBc{entry_size - base}s", self._read(entry_size - 4)
            )
            name = _safe_name(_decode_utf8(name_raw).rstrip("\0"))
            self.toc.append(
                TOCEntry(
                    pos=self.overlay_pos + off,
                    csize=csize,
                    usize=usize,
                    is_compressed=(cf == 1),
                    type_code=tf,
                    name=name,
                )
            )

    #//--- extraction ---//

    def _write_pyc(self, path: Path, payload: bytes) -> None:
        """
        Writes a .pyc with the known magic and a zeroed header appropriate to CPython.
        PEP 552: 3.7+ requires 12 bytes after magic for timestamp/hash fields.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(self.pyc_magic)
            if (self.pymaj, self.pymin) >= (3, 7):
                f.write(b"\0" * 12)
            else:
                f.write(b"\0" * 4)
                if (self.pymaj, self.pymin) >= (3, 3):
                    f.write(b"\0" * 4)
            f.write(payload)

    def _finalize_bare_headers(self) -> None:
        """
        Backfill magic into files that were written before pyc_magic was known.
        """
        for p in self._bare_paths:
            try:
                with p.open("r+b") as f:
                    f.write(self.pyc_magic)
            except Exception as e:
                logging.warning("failed to finalize %s: %s", p, e)

    def _extract_member(self, e: TOCEntry, outdir: Path) -> None:
        self._seek(e.pos)
        data = self._read(e.csize)

        if e.is_compressed:
            try:
                data = zlib.decompress(data)
            except zlib.error:
                return

        #//--- 's' -> raw marshalled code, 'M'/'m' -> full pyc blob, 'z'/'Z' -> PYZ ---//
        if e.type_code == b"s":
            target = outdir / f"{e.name}.pyc"
            if self.pyc_magic == b"\0" * 4:
                self._bare_paths.append(target)
            self._write_pyc(target, data)

        elif e.type_code in (b"M", b"m"):
            target = outdir / f"{e.name}.pyc"
            if data[2:4] == b"\r\n":  #//--- looks like full pyc ---//
                if self.pyc_magic == b"\0" * 4:
                    self.pyc_magic = data[0:4]
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("wb") as f:
                    f.write(data)
            else:
                if self.pyc_magic == b"\0" * 4:
                    self._bare_paths.append(target)
                self._write_pyc(target, data)

        elif e.type_code in (b"z", b"Z"):
            self._extract_pyz_only(e.name, data, outdir)

    def _extract_pyz_only(self, name: str, blob: Optional[bytes], outdir: Path) -> None:
        """
        PYZ format:
          0..3   b'PYZ\0'
          4..7   pyc magic
          8..11  toc offset (i, BE)
          rest   marshalled TOC -> {module_name: (ispkg, pos, length)}
        """
        data = blob if blob is not None else (outdir / name).read_bytes()
        if data[:4] != b"PYZ\0":
            return

        magic = data[4:8]
        if self.pyc_magic == b"\0" * 4:
            self.pyc_magic = magic

        toc_off = struct.unpack("!i", data[8:12])[0]
        try:
            toc_obj = marshal.loads(data[toc_off:])
        except Exception:
            return

        if isinstance(toc_obj, list):
            toc: Dict[bytes, Tuple[int, int, int]] = dict(toc_obj)
        else:
            toc = toc_obj  #//--- type: ignore[assignment] ---//

        for k, (ispkg, pos, length) in toc.items():
            key = _decode_utf8(k) if isinstance(k, (bytes, bytearray)) else str(k)
            key = key.replace("..", "__")
            path_part = key.replace(".", os.path.sep)

            out_base = outdir / f"{name}_extracted" / path_part
            out_path = out_base / "__init__.pyc" if ispkg == 1 else out_base.with_suffix(".pyc")

            block = data[pos : pos + length]
            try:
                payload = zlib.decompress(block)
            except Exception:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                (out_path.with_suffix(out_path.suffix + ".encrypted")).write_bytes(block)
                continue

            self._write_pyc(out_path, payload)

    #//--- public ---//

    def extract_pyc_only(self, output_dir: Optional[Union[str, Path]] = None) -> Path:
        """
        Extracts only .pyc content into <archive>_extracted/ or given output_dir.
        """
        outdir = Path(output_dir) if output_dir else Path.cwd() / f"{self.path.name}_extracted"
        outdir.mkdir(parents=True, exist_ok=True)

        for e in self.toc:
            self._extract_member(e, outdir)

        self._finalize_bare_headers()
        return outdir


#//------------------------------- CLI -----------------------------------------//

def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract .pyc from a PyInstaller archive.")
    p.add_argument("archive", help="PyInstaller executable or PKG")
    p.add_argument("-o", "--out", help="output directory (default: <archive>_extracted)")
    p.add_argument("-v", "--verbose", action="count", default=0)
    return p.parse_args(argv)


def configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity == 0 else (logging.INFO if verbosity == 1 else logging.DEBUG)
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)

    a = PyInstArchive(args.archive)
    try:
        a.open()
        a.locate_cookie()
        a.read_header()
        a.read_toc()
        outdir = a.extract_pyc_only(args.out)
    except ArchiveError as e:
        logging.error("failed: %s", e)
        return 1
    finally:
        a.close()

    print(f"[+] extracted .pyc -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
