#!/usr/bin/env python3
"""
pack_sf2.py — Reproducible SoundFont 2 (.sf2) packer, merger, and SFZ-to-SF2 compiler.

Features:
- Cherry-picks specific presets OR entire banks from source .sf2 files
- Compiles .sfz + .wav instruments (e.g. VSCO 2 CE CC0) directly into SF2 presets
- Deduplicates instruments & samples, preserves stereo sampleLink pairs and 46-sample zero padding
- Stamps clean INFO metadata (INAM, IENG, ICOP, ICMT)

Usage:
    python pack_sf2.py list <file.sf2>
    python pack_sf2.py build <recipe.json>
"""

import hashlib
import json
import math
import os
import re
import struct
import sys
import wave
from datetime import date


GEN_START_ADDRS_OFFSET = 0
GEN_END_ADDRS_OFFSET = 1
GEN_START_ADDRS_COARSE = 4
GEN_END_ADDRS_COARSE = 12
GEN_PAN = 17
GEN_ATTACK_VOL_ENV = 34
GEN_HOLD_VOL_ENV = 35
GEN_DECAY_VOL_ENV = 36
GEN_SUSTAIN_VOL_ENV = 37
GEN_RELEASE_VOL_ENV = 38
GEN_INSTRUMENT = 41
GEN_KEY_RANGE = 43
GEN_VEL_RANGE = 44
GEN_INIT_ATTENUATION = 48
GEN_COARSE_TUNE = 51
GEN_FINE_TUNE = 52
GEN_SAMPLE_ID = 53
GEN_SAMPLE_MODES = 54
GEN_OVERRIDING_ROOT_KEY = 58


NOTE_MAP = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}


def parse_note(val: str) -> int:
    s = val.strip().lower()
    if re.fullmatch(r"-?\d+", s):
        return max(0, min(127, int(s)))
    m = re.fullmatch(r"([a-g])([#b]?)(-?\d+)", s)
    if not m:
        return 60
    semi = NOTE_MAP[m.group(1)]
    if m.group(2) == "#":
        semi += 1
    elif m.group(2) == "b":
        semi -= 1
    octave = int(m.group(3))
    return max(0, min(127, (octave + 1) * 12 + semi))


def read_wav_smpl_loop(wav_path: str):
    """Read embedded WAV 'smpl' chunk loop points if present; returns (start, end) or (0, 0)."""
    if not wav_path.lower().endswith(".wav"):
        return (0, 0)
    try:
        with open(wav_path, "rb") as f:
            data = f.read()
        idx = data.find(b"smpl")
        if idx >= 0 and idx + 8 + 36 + 16 <= len(data):
            nloops = struct.unpack_from("<I", data, idx + 8 + 28)[0]
            if nloops > 0:
                ls, le = struct.unpack_from("<II", data, idx + 8 + 36 + 8)
                if le > ls:
                    return (ls, le)
    except Exception:
        pass
    return (0, 0)


def sec_to_timecents(sec: float) -> int:
    if sec <= 0.0001:
        return -12000
    tc = int(round(1200.0 * math.log2(sec)))
    return max(-12000, min(8000, tc))


def u16(val: int) -> int:
    return val & 0xFFFF


def read_wav_pcm16(path: str):
    """Return (sample_rate, num_channels, left_bytes_16, right_bytes_16_or_None).
    Supports .wav (16/24/32-bit), .flac, .ogg via soundfile with stdlib wave fallback.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext != ".wav":
        import soundfile as sf
        data, rate = sf.read(path, dtype="int16", always_2d=True)
        ch = data.shape[1]
        if ch == 1:
            return rate, 1, data[:, 0].tobytes(), None
        return rate, 2, data[:, 0].tobytes(), data[:, 1].tobytes()

    try:
        with wave.open(path, "rb") as w:
            ch = w.getnchannels()
            sw = w.getsampwidth()
            rate = w.getframerate()
            nframes = w.getnframes()
            raw = w.readframes(nframes)
    except Exception:
        import soundfile as sf
        data, rate = sf.read(path, dtype="int16", always_2d=True)
        ch = data.shape[1]
        if ch == 1:
            return rate, 1, data[:, 0].tobytes(), None
        return rate, 2, data[:, 0].tobytes(), data[:, 1].tobytes()

    if sw == 2:
        if ch == 1:
            return rate, 1, raw, None
        left = bytearray(nframes * 2)
        right = bytearray(nframes * 2)
        mv = memoryview(raw)
        left[0::2] = mv[0::4]
        left[1::2] = mv[1::4]
        right[0::2] = mv[2::4]
        right[1::2] = mv[3::4]
        return rate, 2, bytes(left), bytes(right)
    elif sw == 3:
        mv = memoryview(raw)
        if ch == 1:
            out = bytearray(nframes * 2)
            out[0::2] = mv[1::3]
            out[1::2] = mv[2::3]
            return rate, 1, bytes(out), None
        left = bytearray(nframes * 2)
        right = bytearray(nframes * 2)
        left[0::2] = mv[1::6]
        left[1::2] = mv[2::6]
        right[0::2] = mv[4::6]
        right[1::2] = mv[5::6]
        return rate, 2, bytes(left), bytes(right)
    else:
        import soundfile as sf
        data, rate = sf.read(path, dtype="int16", always_2d=True)
        ch = data.shape[1]
        if ch == 1:
            return rate, 1, data[:, 0].tobytes(), None
        return rate, 2, data[:, 0].tobytes(), data[:, 1].tobytes()


def parse_sfz_regions(sfz_path: str):
    """Parse an SFZ file into a list of region dicts (inheriting global + group)."""
    base_dir = os.path.dirname(os.path.abspath(sfz_path))
    with open(sfz_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    # Strip // comments
    lines = []
    for line in text.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    clean = "\n".join(lines)

    # Expand simple #include "..." and #define $VAR value
    def _inc(m):
        inc_path = os.path.join(base_dir, m.group(1).replace("\\", os.sep).replace("/", os.sep))
        if os.path.exists(inc_path):
            return open(inc_path, "r", encoding="utf-8", errors="replace").read()
        return ""

    clean = re.sub(r'#include\s+"([^"]+)"', _inc, clean)

    defines = {}
    def _def(m):
        defines[m.group(1)] = m.group(2).strip()
        return ""
    clean = re.sub(r'#define\s+(\$[A-Za-z0-9_]+)\s+([^\r\n]+)', _def, clean)
    for k, v in sorted(defines.items(), key=lambda kv: -len(kv[0])):
        clean = clean.replace(k, v)

    # Tokenize headers (<global>, <control>, <group>, <region>) and opcode=value pairs
    # Note: sample= paths can contain spaces, so parse by locating headers & known opcode keys!
    header_pat = re.compile(r"<(control|global|group|region|master|curve|effect|midi)>", re.IGNORECASE)
    opcode_pat = re.compile(r"([a-zA-Z0-9_]+)\s*=")

    sections = []
    pos = 0
    cur_header = None
    for m in header_pat.finditer(clean):
        if cur_header is not None:
            sections.append((cur_header, clean[pos : m.start()]))
        cur_header = m.group(1).lower()
        pos = m.end()
    if cur_header is not None:
        sections.append((cur_header, clean[pos:]))

    def parse_opcodes(body: str):
        ops = {}
        matches = list(opcode_pat.finditer(body))
        for i, m in enumerate(matches):
            k = m.group(1).lower()
            v_start = m.end()
            v_end = matches[i + 1].start() if (i + 1 < len(matches)) else len(body)
            v = body[v_start:v_end].strip()
            ops[k] = v
        return ops

    default_path = ""
    global_ops = {}
    group_ops = {}
    regions = []

    for hdr, body in sections:
        ops = parse_opcodes(body)
        if hdr == "control":
            if "default_path" in ops:
                default_path = ops["default_path"]
        elif hdr == "global":
            global_ops.update(ops)
        elif hdr == "master":
            global_ops.update(ops)
        elif hdr == "group":
            group_ops = dict(global_ops)
            group_ops.update(ops)
        elif hdr == "region":
            reg = dict(group_ops if group_ops else global_ops)
            reg.update(ops)
            if "sample" in reg and reg["sample"]:
                rel = (default_path + reg["sample"]).replace("\\", os.sep).replace("/", os.sep)
                reg["_sample_path"] = os.path.normpath(os.path.join(base_dir, rel))
                regions.append(reg)

    return regions


class SF2File:
    def __init__(self, path, load_samples=True):
        self.path = path
        self.load_samples = load_samples
        self.info = {}
        self.smpl = b""
        self.sm24 = b""
        self.phdr = []
        self.pbag = []
        self.pmod = []
        self.pgen = []
        self.inst = []
        self.ibag = []
        self.imod = []
        self.igen = []
        self.shdr = []
        self._load()

    def _load(self):
        with open(self.path, "rb") as f:
            riff, _, form = struct.unpack("<4sI4s", f.read(12))
            if riff != b"RIFF" or form != b"sfbk":
                raise ValueError(f"{self.path} is not a valid SF2 (RIFF/sfbk) file")
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid, csize = struct.unpack("<4sI", hdr)
                if cid == b"LIST":
                    ltype = f.read(4)
                    end = f.tell() + csize - 4
                    if ltype == b"INFO":
                        self._read_info(f, end)
                    elif ltype == b"sdta":
                        if self.load_samples:
                            self._read_sdta(f, end)
                        else:
                            f.seek(end)
                    elif ltype == b"pdta":
                        self._read_pdta(f, end)
                    else:
                        f.seek(end)
                    if csize % 2 == 1:
                        f.read(1)
                else:
                    f.seek(csize + (csize % 2), 1)

    def _read_info(self, f, end):
        while f.tell() < end:
            sid, ssize = struct.unpack("<4sI", f.read(8))
            data = f.read(ssize)
            if ssize % 2 == 1:
                f.read(1)
            self.info[sid.decode("latin1")] = data

    def _read_sdta(self, f, end):
        while f.tell() < end:
            sid, ssize = struct.unpack("<4sI", f.read(8))
            data = f.read(ssize)
            if ssize % 2 == 1:
                f.read(1)
            if sid == b"smpl":
                self.smpl = data
            elif sid == b"sm24":
                self.sm24 = data

    def _read_pdta(self, f, end):
        while f.tell() < end:
            sid, ssize = struct.unpack("<4sI", f.read(8))
            data = f.read(ssize)
            if ssize % 2 == 1:
                f.read(1)
            if sid == b"phdr":
                for i in range(0, len(data), 38):
                    name, preset, bank, pbag, lib, genre, morph = struct.unpack(
                        "<20sHHHIII", data[i : i + 38]
                    )
                    self.phdr.append(
                        (name.rstrip(b"\x00").decode("latin1"), preset, bank, pbag, lib, genre, morph)
                    )
            elif sid == b"pbag":
                for i in range(0, len(data), 4):
                    self.pbag.append(struct.unpack("<HH", data[i : i + 4]))
            elif sid == b"pmod":
                for i in range(0, len(data), 10):
                    self.pmod.append(data[i : i + 10])
            elif sid == b"pgen":
                for i in range(0, len(data), 4):
                    self.pgen.append(struct.unpack("<HH", data[i : i + 4]))
            elif sid == b"inst":
                for i in range(0, len(data), 22):
                    name, ibag = struct.unpack("<20sH", data[i : i + 22])
                    self.inst.append((name.rstrip(b"\x00").decode("latin1"), ibag))
            elif sid == b"ibag":
                for i in range(0, len(data), 4):
                    self.ibag.append(struct.unpack("<HH", data[i : i + 4]))
            elif sid == b"imod":
                for i in range(0, len(data), 10):
                    self.imod.append(data[i : i + 10])
            elif sid == b"igen":
                for i in range(0, len(data), 4):
                    self.igen.append(struct.unpack("<HH", data[i : i + 4]))
            elif sid == b"shdr":
                for i in range(0, len(data), 46):
                    fields = struct.unpack("<20sIIIIIBbHH", data[i : i + 46])
                    self.shdr.append(fields)

    def find_preset_index(self, bank, preset):
        for idx in range(len(self.phdr) - 1):
            _, p, b, _, _, _, _ = self.phdr[idx]
            if b == bank and p == preset:
                return idx
        return -1

    def list_presets(self):
        out = []
        for idx in range(len(self.phdr) - 1):
            name, p, b, _, _, _, _ = self.phdr[idx]
            out.append((b, p, name.strip()))
        out.sort()
        return out


class SF2Builder:
    def __init__(self, name, comment, copyright_str, engineer="Fanfare Sound Library"):
        self.name = name
        self.comment = comment
        self.copyright = copyright_str
        self.engineer = engineer
        self.smpl_chunks = []
        self.smpl_len_samples = 0
        self.phdr = []
        self.pbag = []
        self.pmod = []
        self.pgen = []
        self.inst = []
        self.ibag = []
        self.imod = []
        self.igen = []
        self.shdr = []
        self._inst_map = {}
        self._sample_map = {}
        self._wav_cache = {}  # (wav_path, loop_start, loop_end, pitch) -> (left_idx, right_idx_or_None)

    def _append_raw_sample(self, name: str, pcm16: bytes, rate: int, pitch: int,
                           loop_start: int, loop_end: int, stype: int, link: int = 0) -> int:
        nframes = len(pcm16) // 2
        start = self.smpl_len_samples
        end = start + nframes
        lstart = start + max(0, min(nframes, loop_start))
        lend = start + max(0, min(nframes, loop_end))
        if lend <= lstart:
            lstart = start
            lend = end

        self.smpl_chunks.append(pcm16)
        self.smpl_chunks.append(b"\x00" * (46 * 2))
        self.smpl_len_samples += nframes + 46

        dst_idx = len(self.shdr)
        self.shdr.append([
            self._fixed20(name),
            start,
            end,
            lstart,
            lend,
            rate,
            max(0, min(127, pitch)),
            0,
            link,
            stype,
        ])
        return dst_idx

    def _ensure_sample(self, src: SF2File, src_idx: int, extra_before=0, extra_after=0) -> int:
        key = (id(src), src_idx)
        if key in self._sample_map:
            return self._sample_map[key]

        raw_name, start, end, lstart, lend, rate, pitch, corr, link, stype = src.shdr[src_idx]
        total_src_samples = len(src.smpl) // 2
        slice_start = max(0, min(start, lstart) - extra_before)
        slice_end = min(total_src_samples, max(end, lend) + extra_after)
        if slice_end < slice_start:
            slice_end = slice_start

        dst_offset = self.smpl_len_samples
        pcm = src.smpl[slice_start * 2 : slice_end * 2]
        pad = b"\x00" * (46 * 2)
        self.smpl_chunks.append(pcm)
        self.smpl_chunks.append(pad)
        self.smpl_len_samples += (len(pcm) // 2) + 46

        delta = dst_offset - slice_start
        dst_idx = len(self.shdr)
        self._sample_map[key] = dst_idx
        self.shdr.append(
            [
                raw_name,
                start + delta,
                end + delta,
                lstart + delta,
                lend + delta,
                rate,
                pitch,
                corr,
                0,
                stype,
            ]
        )

        if (stype & 0x000E) != 0 and link < len(src.shdr) - 1 and link != src_idx:
            partner_dst = self._ensure_sample(src, link)
            self.shdr[dst_idx][8] = partner_dst
            if src.shdr[link][8] == src_idx:
                self.shdr[partner_dst][8] = dst_idx

        return dst_idx

    def _ensure_instrument(self, src: SF2File, src_inst_idx: int, max_vel_layers: int = 0) -> int:
        key = (id(src), src_inst_idx, max_vel_layers)
        if key in self._inst_map:
            return self._inst_map[key]

        inst_name, bag_start = src.inst[src_inst_idx]
        _, bag_end = src.inst[src_inst_idx + 1]

        # Optional velocity-layer thinning (e.g. 16-layer Salamander -> 6 evenly spaced layers)
        vel_remap = None
        if max_vel_layers > 0:
            distinct_vels = set()
            for bi in range(bag_start, bag_end):
                g_start, _ = src.ibag[bi]
                g_end, _ = src.ibag[bi + 1]
                for oper, amt in src.igen[g_start:g_end]:
                    if oper == GEN_VEL_RANGE:
                        distinct_vels.add((amt & 0xFF, (amt >> 8) & 0xFF))
            sorted_vels = sorted(distinct_vels)
            if len(sorted_vels) > max_vel_layers:
                # Pick evenly spaced layers always including softest (0) and loudest (-1)
                n = len(sorted_vels)
                picked_indices = sorted(
                    {int(round(i * (n - 1) / (max_vel_layers - 1))) for i in range(max_vel_layers)}
                )
                picked = [sorted_vels[i] for i in picked_indices]
                vel_remap = {}
                for idx, vr in enumerate(picked):
                    new_lo = 0 if idx == 0 else (picked[idx - 1][1] + vr[0]) // 2 + 1
                    new_hi = 127 if idx == len(picked) - 1 else (vr[1] + picked[idx + 1][0]) // 2
                    vel_remap[vr] = (new_lo, new_hi)

        dst_inst_idx = len(self.inst)
        self._inst_map[key] = dst_inst_idx
        self.inst.append((inst_name, len(self.ibag)))

        for bi in range(bag_start, bag_end):
            g_start, m_start = src.ibag[bi]
            g_end, m_end = src.ibag[bi + 1]
            zone_gens = src.igen[g_start:g_end]

            # If thinning velocity layers, drop zones whose velRange wasn't selected
            remapped_vel = None
            if vel_remap is not None:
                zone_vr = None
                for oper, amt in zone_gens:
                    if oper == GEN_VEL_RANGE:
                        zone_vr = (amt & 0xFF, (amt >> 8) & 0xFF)
                        break
                if zone_vr is not None:
                    if zone_vr not in vel_remap:
                        continue
                    remapped_vel = vel_remap[zone_vr]

            self.ibag.append((len(self.igen), len(self.imod)))

            for mi in range(m_start, m_end):
                self.imod.append(src.imod[mi])

            start_off = 0
            end_off = 0
            for oper, amt in zone_gens:
                signed_amt = amt if amt < 32768 else amt - 65536
                if oper == GEN_START_ADDRS_OFFSET:
                    start_off += signed_amt
                elif oper == GEN_START_ADDRS_COARSE:
                    start_off += signed_amt * 32768
                elif oper == GEN_END_ADDRS_OFFSET:
                    end_off += signed_amt
                elif oper == GEN_END_ADDRS_COARSE:
                    end_off += signed_amt * 32768

            extra_before = max(0, -start_off)
            extra_after = max(0, end_off)

            for oper, amt in zone_gens:
                if oper == GEN_SAMPLE_ID:
                    dst_s = self._ensure_sample(src, amt, extra_before, extra_after)
                    self.igen.append((oper, dst_s))
                elif oper == GEN_VEL_RANGE and remapped_vel is not None:
                    self.igen.append((oper, (remapped_vel[1] << 8) | remapped_vel[0]))
                else:
                    self.igen.append((oper, amt))

        return dst_inst_idx

    def add_preset(self, src: SF2File, src_bank: int, src_preset: int,
                   dst_bank: int, dst_preset: int, dst_name: str = None,
                   max_vel_layers: int = 0):
        pidx = src.find_preset_index(src_bank, src_preset)
        if pidx < 0:
            raise ValueError(f"Preset B{src_bank}:P{src_preset} not found in {src.path}")

        orig_name, _, _, bag_start, lib, genre, morph = src.phdr[pidx]
        _, _, _, bag_end, _, _, _ = src.phdr[pidx + 1]
        final_name = (dst_name or orig_name).strip()[:20]

        pbag_idx = len(self.pbag)
        self.phdr.append((final_name, dst_preset, dst_bank, pbag_idx, lib, genre, morph))

        for bi in range(bag_start, bag_end):
            g_start, m_start = src.pbag[bi]
            g_end, m_end = src.pbag[bi + 1]
            self.pbag.append((len(self.pgen), len(self.pmod)))

            for mi in range(m_start, m_end):
                self.pmod.append(src.pmod[mi])

            for gi in range(g_start, g_end):
                oper, amt = src.pgen[gi]
                if oper == GEN_INSTRUMENT:
                    dst_inst = self._ensure_instrument(src, amt, max_vel_layers=max_vel_layers)
                    self.pgen.append((oper, dst_inst))
                else:
                    self.pgen.append((oper, amt))

    def add_sfz_preset(self, sfz_path: str, dst_bank: int, dst_preset: int,
                       dst_name: str, default_release: float = 0.45,
                       default_attack: float = 0.005, gain_db: float = 0.0,
                       balance_vel_layers: bool = True):
        regions = parse_sfz_regions(sfz_path)
        if not regions:
            raise ValueError(f"No regions parsed from SFZ: {sfz_path}")

        # Filter usable regions first so we can measure per-velocity-layer RMS
        usable = []
        for reg in regions:
            if "seq_position" in reg and int(float(reg["seq_position"])) > 1:
                continue
            if "lorand" in reg and float(reg["lorand"]) > 0.001:
                continue
            if "sw_lokey" in reg or "sw_last" in reg:
                continue
            wav_path = reg["_sample_path"]
            if not os.path.exists(wav_path):
                continue
            usable.append(reg)

        if not usable:
            raise ValueError(f"No usable WAV zones found in SFZ: {sfz_path}")

        # Measure per-velocity-layer RMS and compute a clean PCM gain boost for softer layers
        # so SF2's built-in velocity curve doesn't double-attenuate already-quiet pp recordings.
        vel_layer_gain = {}
        if balance_vel_layers:
            import numpy as np
            layer_rms = {}
            for reg in usable:
                lovel = max(0, min(127, int(float(reg.get("lovel", "0")))))
                hivel = max(0, min(127, int(float(reg.get("hivel", "127")))))
                vr = (lovel, hivel)
                rate, ch, l_pcm, r_pcm = read_wav_pcm16(reg["_sample_path"])
                arr = np.frombuffer(l_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                if len(arr) > 0:
                    rms = float(np.sqrt(np.mean(arr * arr)))
                    layer_rms.setdefault(vr, []).append(rms)
            if len(layer_rms) > 1:
                avg_rms = {vr: sum(vals) / len(vals) for vr, vals in layer_rms.items() if vals}
                target_rms = max(avg_rms.values())
                for vr, r in avg_rms.items():
                    if r > 1e-6 and target_rms > r:
                        # Cap boost at +14 dB (5x) so noise floor never blows up
                        vel_layer_gain[vr] = min(5.0, target_rms / r)

        inst_idx = len(self.inst)
        final_name = dst_name.strip()[:20]
        self.inst.append((final_name, len(self.ibag)))

        added_zones = 0
        for reg in usable:
            wav_path = reg["_sample_path"]

            if "key" in reg:
                lokey = hikey = root = parse_note(reg["key"])
            else:
                lokey = parse_note(reg.get("lokey", "0"))
                hikey = parse_note(reg.get("hikey", "127"))
                root = parse_note(reg.get("pitch_keycenter", str(lokey)))

            lovel = max(0, min(127, int(float(reg.get("lovel", "0")))))
            hivel = max(0, min(127, int(float(reg.get("hivel", "127")))))

            lmode_str = reg.get("loop_mode", "").lower()
            lstart = int(float(reg.get("loop_start", "0")))
            lend = int(float(reg.get("loop_end", "0")))
            sf2_loop_mode = 0
            if lstart == 0 and lend == 0 and lmode_str != "one_shot":
                wl_s, wl_e = read_wav_smpl_loop(wav_path)
                if wl_e > wl_s:
                    lstart, lend = wl_s, wl_e
                    sf2_loop_mode = 1
            if lmode_str in ("loop_continuous", "loop_sustain") and lend > lstart:
                sf2_loop_mode = 1 if lmode_str == "loop_continuous" else 3

            vol_db = float(reg.get("volume", "0")) + gain_db
            pos_gain = (10.0 ** (vol_db / 20.0)) if vol_db > 0.0 else 1.0
            layer_boost = vel_layer_gain.get((lovel, hivel), 1.0)
            pcm_scale = round(pos_gain * layer_boost, 4)

            wkey = (wav_path, lstart, lend, root, pcm_scale)
            if wkey not in self._wav_cache:
                rate, ch, left_pcm, right_pcm = read_wav_pcm16(wav_path)
                if pcm_scale != 1.0:
                    import numpy as np
                    def scale_pcm(raw_b: bytes, scale: float) -> bytes:
                        a = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32)
                        peak = float(np.max(np.abs(a))) if len(a) > 0 else 0.0
                        safe_scale = min(scale, 31000.0 / peak) if peak > 1.0 else scale
                        return np.clip(a * safe_scale, -32768.0, 32767.0).astype(np.int16).tobytes()
                    left_pcm = scale_pcm(left_pcm, pcm_scale)
                    if right_pcm is not None:
                        right_pcm = scale_pcm(right_pcm, pcm_scale)
                base_sname = os.path.splitext(os.path.basename(wav_path))[0][:18]
                if ch == 1:
                    s_l = self._append_raw_sample(base_sname, left_pcm, rate, root, lstart, lend, 1, 0)
                    self._wav_cache[wkey] = (s_l, None)
                else:
                    s_l = self._append_raw_sample(base_sname + "_L", left_pcm, rate, root, lstart, lend, 4, 0)
                    s_r = self._append_raw_sample(base_sname + "_R", right_pcm, rate, root, lstart, lend, 2, s_l)
                    self.shdr[s_l][8] = s_r
                    self._wav_cache[wkey] = (s_l, s_r)

            s_l, s_r = self._wav_cache[wkey]

            atk = float(reg.get("ampeg_attack", str(default_attack)))
            rel = float(reg.get("ampeg_release", str(default_release)))
            atten_cb = max(0, min(1440, int(round(-vol_db * 10.0)))) if vol_db < 0.0 else 0
            tune_cents = int(round(float(reg.get("tune", "0"))))
            transpose = int(round(float(reg.get("transpose", "0"))))
            pan_sfz = float(reg.get("pan", "0"))

            def emit_zone(sample_id: int, pan_val: int):
                self.ibag.append((len(self.igen), len(self.imod)))
                self.igen.append((GEN_KEY_RANGE, (hikey << 8) | lokey))
                if lovel > 0 or hivel < 127:
                    self.igen.append((GEN_VEL_RANGE, (hivel << 8) | lovel))
                self.igen.append((GEN_PAN, u16(pan_val)))
                self.igen.append((GEN_ATTACK_VOL_ENV, u16(sec_to_timecents(atk))))
                self.igen.append((GEN_RELEASE_VOL_ENV, u16(sec_to_timecents(rel))))
                if atten_cb > 0:
                    self.igen.append((GEN_INIT_ATTENUATION, u16(atten_cb)))
                if transpose != 0:
                    self.igen.append((GEN_COARSE_TUNE, u16(transpose)))
                if tune_cents != 0:
                    self.igen.append((GEN_FINE_TUNE, u16(tune_cents)))
                if sf2_loop_mode != 0:
                    self.igen.append((GEN_SAMPLE_MODES, sf2_loop_mode))
                self.igen.append((GEN_OVERRIDING_ROOT_KEY, root))
                self.igen.append((GEN_SAMPLE_ID, sample_id))

            if s_r is None:
                emit_zone(s_l, max(-500, min(500, int(round(pan_sfz * 5.0)))))
            else:
                emit_zone(s_l, -500)
                emit_zone(s_r, 500)
            added_zones += 1

        if added_zones == 0:
            raise ValueError(f"No usable WAV zones found in SFZ: {sfz_path}")

        pbag_idx = len(self.pbag)
        self.phdr.append((final_name, dst_preset, dst_bank, pbag_idx, 0, 0, 0))
        self.pbag.append((len(self.pgen), len(self.pmod)))
        self.pgen.append((GEN_INSTRUMENT, inst_idx))

    def add_composite_sfz_preset(self, layers: list, dst_bank: int, dst_preset: int,
                                 dst_name: str, base_dir: str):
        """Combine multiple SFZ instruments into one layered/split SF2 preset with
        optional velocity-layer selection ('low'/'high'/'all'), key range clamping,
        custom attack/release envelopes, and orchestral stereo panning."""
        inst_idx = len(self.inst)
        final_name = dst_name.strip()[:20]
        self.inst.append((final_name, len(self.ibag)))

        total_zones = 0
        for layer in layers:
            sfz_rel = layer["sfz"]
            sfz_path = sfz_rel if os.path.isabs(sfz_rel) else os.path.normpath(os.path.join(base_dir, sfz_rel))
            regions = parse_sfz_regions(sfz_path)
            usable = []
            for reg in regions:
                if "seq_position" in reg and int(float(reg["seq_position"])) > 1:
                    continue
                if "lorand" in reg and float(reg["lorand"]) > 0.001:
                    continue
                if "sw_lokey" in reg or "sw_last" in reg:
                    continue
                if not os.path.exists(reg["_sample_path"]):
                    continue
                usable.append(reg)
            if not usable:
                continue

            vel_select = layer.get("velSelect", "all").lower()
            distinct_vels = sorted({
                (max(0, min(127, int(float(r.get("lovel", "0"))))),
                 max(0, min(127, int(float(r.get("hivel", "127"))))))
                for r in usable
            })

            if vel_select == "low" and len(distinct_vels) > 1:
                keep_vr = distinct_vels[0]
                usable = [
                    r for r in usable
                    if (max(0, min(127, int(float(r.get("lovel", "0"))))),
                        max(0, min(127, int(float(r.get("hivel", "127")))))) == keep_vr
                ]
            elif vel_select == "high" and len(distinct_vels) > 1:
                keep_vr = distinct_vels[-1]
                usable = [
                    r for r in usable
                    if (max(0, min(127, int(float(r.get("lovel", "0"))))),
                        max(0, min(127, int(float(r.get("hivel", "127")))))) == keep_vr
                ]

            # Per-velocity-layer RMS balancing when keeping multiple velocity layers
            vel_layer_gain = {}
            if vel_select == "all" and len(distinct_vels) > 1:
                import numpy as np
                layer_rms = {}
                for reg in usable:
                    vr = (max(0, min(127, int(float(reg.get("lovel", "0"))))),
                          max(0, min(127, int(float(reg.get("hivel", "127"))))))
                    _, _, l_pcm, _ = read_wav_pcm16(reg["_sample_path"])
                    arr = np.frombuffer(l_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    if len(arr) > 0:
                        layer_rms.setdefault(vr, []).append(float(np.sqrt(np.mean(arr * arr))))
                if len(layer_rms) > 1:
                    avg_rms = {vr: sum(vals) / len(vals) for vr, vals in layer_rms.items() if vals}
                    target_rms = max(avg_rms.values())
                    for vr, r in avg_rms.items():
                        if r > 1e-6 and target_rms > r:
                            vel_layer_gain[vr] = min(5.0, target_rms / r)

            clamp_lo = layer.get("lokey", 0)
            clamp_hi = layer.get("hikey", 127)
            vel_split = layer.get("velSplit", None)  # Optional custom velocity crossover for 2-layer instruments
            pan_offset = max(-450, min(450, int(layer.get("panOffset", 0))))
            layer_atk = layer.get("attack", 0.08)
            layer_rel = layer.get("release", 0.65)
            layer_gain_db = float(layer.get("gainDb", 12.0))

            # Gentle stereo balance attenuation when panning stereo samples (-450..+450)
            # pan_offset < 0 shifts left (attenuates right slightly); > 0 shifts right (attenuates left slightly)
            pan_frac = pan_offset / 500.0  # -0.9..+0.9
            left_pan_cb = int(round(max(0.0, pan_frac) * 35.0))   # up to ~3.5 dB on opposite side
            right_pan_cb = int(round(max(0.0, -pan_frac) * 35.0))

            for reg in usable:
                wav_path = reg["_sample_path"]
                if "key" in reg:
                    lokey = hikey = root = parse_note(reg["key"])
                else:
                    lokey = parse_note(reg.get("lokey", "0"))
                    hikey = parse_note(reg.get("hikey", "127"))
                    root = parse_note(reg.get("pitch_keycenter", str(lokey)))

                # Clamp to layer key window
                lokey = max(lokey, clamp_lo)
                hikey = min(hikey, clamp_hi)
                if lokey > hikey:
                    continue

                if vel_select in ("low", "high"):
                    lovel, hivel = 0, 127
                else:
                    lovel = max(0, min(127, int(float(reg.get("lovel", "0")))))
                    hivel = max(0, min(127, int(float(reg.get("hivel", "127")))))
                    if vel_split is not None and len(distinct_vels) == 2:
                        if (lovel, hivel) == distinct_vels[0]:
                            lovel, hivel = 0, int(vel_split)
                        elif (lovel, hivel) == distinct_vels[1]:
                            lovel, hivel = int(vel_split) + 1, 127

                lmode_str = reg.get("loop_mode", "").lower()
                lstart = int(float(reg.get("loop_start", "0")))
                lend = int(float(reg.get("loop_end", "0")))
                sf2_loop_mode = 0
                if lstart == 0 and lend == 0 and lmode_str != "one_shot":
                    wl_s, wl_e = read_wav_smpl_loop(wav_path)
                    if wl_e > wl_s:
                        lstart, lend = wl_s, wl_e
                        sf2_loop_mode = 1
                if lmode_str in ("loop_continuous", "loop_sustain") and lend > lstart:
                    sf2_loop_mode = 1 if lmode_str == "loop_continuous" else 3

                vol_db = float(reg.get("volume", "0")) + layer_gain_db
                pos_gain = (10.0 ** (vol_db / 20.0)) if vol_db > 0.0 else 1.0
                orig_vr = (max(0, min(127, int(float(reg.get("lovel", "0"))))),
                           max(0, min(127, int(float(reg.get("hivel", "127"))))))
                layer_boost = vel_layer_gain.get(orig_vr, 1.0)
                pcm_scale = round(pos_gain * layer_boost, 4)

                wkey = (wav_path, lstart, lend, root, pcm_scale)
                if wkey not in self._wav_cache:
                    rate, ch, left_pcm, right_pcm = read_wav_pcm16(wav_path)
                    if pcm_scale != 1.0:
                        import numpy as np
                        def scale_pcm(raw_b: bytes, scale: float) -> bytes:
                            a = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32)
                            peak = float(np.max(np.abs(a))) if len(a) > 0 else 0.0
                            safe_scale = min(scale, 31000.0 / peak) if peak > 1.0 else scale
                            return np.clip(a * safe_scale, -32768.0, 32767.0).astype(np.int16).tobytes()
                        left_pcm = scale_pcm(left_pcm, pcm_scale)
                        if right_pcm is not None:
                            right_pcm = scale_pcm(right_pcm, pcm_scale)
                    base_sname = os.path.splitext(os.path.basename(wav_path))[0][:18]
                    if ch == 1:
                        s_l = self._append_raw_sample(base_sname, left_pcm, rate, root, lstart, lend, 1, 0)
                        self._wav_cache[wkey] = (s_l, None)
                    else:
                        s_l = self._append_raw_sample(base_sname + "_L", left_pcm, rate, root, lstart, lend, 4, 0)
                        s_r = self._append_raw_sample(base_sname + "_R", right_pcm, rate, root, lstart, lend, 2, s_l)
                        self.shdr[s_l][8] = s_r
                        self._wav_cache[wkey] = (s_l, s_r)

                s_l, s_r = self._wav_cache[wkey]
                base_atten = max(0, min(1440, int(round(-vol_db * 10.0)))) if vol_db < 0.0 else 0
                tune_cents = int(round(float(reg.get("tune", "0"))))
                transpose = int(round(float(reg.get("transpose", "0"))))

                def emit_zone(sample_id: int, pan_val: int, extra_atten_cb: int = 0):
                    self.ibag.append((len(self.igen), len(self.imod)))
                    self.igen.append((GEN_KEY_RANGE, (hikey << 8) | lokey))
                    if lovel > 0 or hivel < 127:
                        self.igen.append((GEN_VEL_RANGE, (hivel << 8) | lovel))
                    self.igen.append((GEN_PAN, u16(max(-500, min(500, pan_val)))))
                    self.igen.append((GEN_ATTACK_VOL_ENV, u16(sec_to_timecents(layer_atk))))
                    self.igen.append((GEN_RELEASE_VOL_ENV, u16(sec_to_timecents(layer_rel))))
                    att = min(1440, base_atten + extra_atten_cb)
                    if att > 0:
                        self.igen.append((GEN_INIT_ATTENUATION, u16(att)))
                    if transpose != 0:
                        self.igen.append((GEN_COARSE_TUNE, u16(transpose)))
                    if tune_cents != 0:
                        self.igen.append((GEN_FINE_TUNE, u16(tune_cents)))
                    if sf2_loop_mode != 0:
                        self.igen.append((GEN_SAMPLE_MODES, sf2_loop_mode))
                    self.igen.append((GEN_OVERRIDING_ROOT_KEY, root))
                    self.igen.append((GEN_SAMPLE_ID, sample_id))

                if s_r is None:
                    emit_zone(s_l, pan_offset, 0)
                else:
                    emit_zone(s_l, max(-500, -500 + pan_offset // 2), left_pan_cb)
                    emit_zone(s_r, min(500, 500 + pan_offset // 2), right_pan_cb)
                total_zones += 1

        if total_zones == 0:
            raise ValueError(f"Composite preset '{dst_name}' produced 0 zones")

        pbag_idx = len(self.pbag)
        self.phdr.append((final_name, dst_preset, dst_bank, pbag_idx, 0, 0, 0))
        self.pbag.append((len(self.pgen), len(self.pmod)))
        self.pgen.append((GEN_INSTRUMENT, inst_idx))

    @staticmethod
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) % 2 == 1) else b""
        return tag + struct.pack("<I", len(payload)) + payload + pad

    @staticmethod
    def _zstr(s: str) -> bytes:
        b = s.encode("utf-8") + b"\x00"
        if len(b) % 2 == 1:
            b += b"\x00"
        return b

    @staticmethod
    def _fixed20(s) -> bytes:
        if isinstance(s, str):
            b = s.encode("latin1", errors="replace")[:20]
        else:
            b = s[:20]
        return b.ljust(20, b"\x00")

    def write(self, out_path: str):
        order = [(b, p) for (_, p, b, _, _, _, _) in self.phdr]
        if order != sorted(order):
            raise ValueError("Presets must be added in sorted (dst_bank, dst_preset) order")

        info_chunks = [
            self._chunk(b"ifil", struct.pack("<HH", 2, 1)),
            self._chunk(b"isng", self._zstr("EMU8000")),
            self._chunk(b"INAM", self._zstr(self.name)),
            self._chunk(b"ICRD", self._zstr(date.today().isoformat())),
            self._chunk(b"IENG", self._zstr(self.engineer)),
            self._chunk(b"ICOP", self._zstr(self.copyright)),
            self._chunk(b"ICMT", self._zstr(self.comment)),
            self._chunk(b"ISFT", self._zstr("Fanfare SF2 Packer")),
        ]
        info_list = self._chunk(b"LIST", b"INFO" + b"".join(info_chunks))

        smpl_bytes = b"".join(self.smpl_chunks)
        sdta_list = self._chunk(b"LIST", b"sdta" + self._chunk(b"smpl", smpl_bytes))

        phdr_bytes = bytearray()
        for name, preset, bank, pbag, lib, genre, morph in self.phdr:
            phdr_bytes += struct.pack("<20sHHHIII", self._fixed20(name), preset, bank, pbag, lib, genre, morph)
        phdr_bytes += struct.pack("<20sHHHIII", self._fixed20("EOP"), 0, 0, len(self.pbag), 0, 0, 0)

        pbag_bytes = bytearray()
        for g, m in self.pbag:
            pbag_bytes += struct.pack("<HH", g, m)
        pbag_bytes += struct.pack("<HH", len(self.pgen), len(self.pmod))

        pmod_bytes = b"".join(self.pmod) + (b"\x00" * 10)

        pgen_bytes = bytearray()
        for oper, amt in self.pgen:
            pgen_bytes += struct.pack("<HH", oper, amt)
        pgen_bytes += struct.pack("<HH", 0, 0)

        inst_bytes = bytearray()
        for name, ibag in self.inst:
            inst_bytes += struct.pack("<20sH", self._fixed20(name), ibag)
        inst_bytes += struct.pack("<20sH", self._fixed20("EOI"), len(self.ibag))

        ibag_bytes = bytearray()
        for g, m in self.ibag:
            ibag_bytes += struct.pack("<HH", g, m)
        ibag_bytes += struct.pack("<HH", len(self.igen), len(self.imod))

        imod_bytes = b"".join(self.imod) + (b"\x00" * 10)

        igen_bytes = bytearray()
        for oper, amt in self.igen:
            igen_bytes += struct.pack("<HH", oper, amt)
        igen_bytes += struct.pack("<HH", 0, 0)

        shdr_bytes = bytearray()
        for name, start, end, lstart, lend, rate, pitch, corr, link, stype in self.shdr:
            shdr_bytes += struct.pack(
                "<20sIIIIIBbHH",
                self._fixed20(name),
                start,
                end,
                lstart,
                lend,
                rate,
                pitch,
                corr,
                link,
                stype,
            )
        shdr_bytes += struct.pack("<20sIIIIIBbHH", self._fixed20("EOS"), 0, 0, 0, 0, 0, 0, 0, 0, 0)

        pdta_payload = (
            b"pdta"
            + self._chunk(b"phdr", bytes(phdr_bytes))
            + self._chunk(b"pbag", bytes(pbag_bytes))
            + self._chunk(b"pmod", pmod_bytes)
            + self._chunk(b"pgen", bytes(pgen_bytes))
            + self._chunk(b"inst", bytes(inst_bytes))
            + self._chunk(b"ibag", bytes(ibag_bytes))
            + self._chunk(b"imod", imod_bytes)
            + self._chunk(b"igen", bytes(igen_bytes))
            + self._chunk(b"shdr", bytes(shdr_bytes))
        )
        pdta_list = self._chunk(b"LIST", pdta_payload)

        body = b"sfbk" + info_list + sdta_list + pdta_list
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", len(body)) + body)

        sha = hashlib.sha256()
        with open(out_path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                sha.update(blk)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(
            f"Wrote {out_path} ({size_mb:.1f} MB) | "
            f"{len(self.phdr)} presets, {len(self.inst)} instruments, {len(self.shdr)} samples | "
            f"SHA-256: {sha.hexdigest()}"
        )


def main():
    if len(sys.argv) < 3:
        print("Usage: pack_sf2.py list <file.sf2> | pack_sf2.py build <recipe.json>")
        sys.exit(2)
    cmd = sys.argv[1]
    if cmd == "list":
        sf = SF2File(sys.argv[2], load_samples=False)
        for b, p, name in sf.list_presets():
            print(f"B{b:03d}:P{p:03d}  {name}")
    elif cmd == "build":
        recipe_path = os.path.abspath(sys.argv[2])
        base_dir = os.path.dirname(recipe_path)
        recipe = json.load(open(recipe_path, "r", encoding="utf-8"))
        sources = {}
        for key, rel in recipe.get("sources", {}).items():
            full = rel if os.path.isabs(rel) else os.path.normpath(os.path.join(base_dir, rel))
            print(f"Loading SF2 source '{key}': {full}")
            sources[key] = SF2File(full)

        # Expand any bulk bank imports (e.g. includeAllFrom) into concrete preset entries
        all_entries = []
        occupied = set()

        for e in recipe.get("presets", []):
            all_entries.append(e)
            occupied.add((e["dstBank"], e["dstPreset"]))

        for blk in recipe.get("bulkImports", []):
            src = sources[blk["source"]]
            allow_banks = set(blk.get("banks", []))
            bank_offset = blk.get("dstBankOffset", 0)
            for b, p, name in src.list_presets():
                if allow_banks and b not in allow_banks:
                    continue
                dst_b = b + bank_offset
                if (dst_b, p) in occupied:
                    continue
                all_entries.append({
                    "source": blk["source"],
                    "srcBank": b,
                    "srcPreset": p,
                    "dstBank": dst_b,
                    "dstPreset": p,
                    "name": name,
                })
                occupied.add((dst_b, p))

        builder = SF2Builder(
            name=recipe["name"],
            comment=recipe["comment"],
            copyright_str=recipe["copyright"],
            engineer=recipe.get("engineer", "Fanfare Sound Library"),
        )
        all_entries.sort(key=lambda e: (e["dstBank"], e["dstPreset"]))
        for e in all_entries:
            if "composite" in e:
                builder.add_composite_sfz_preset(
                    layers=e["composite"],
                    dst_bank=e["dstBank"],
                    dst_preset=e["dstPreset"],
                    dst_name=e["name"],
                    base_dir=base_dir,
                )
            elif "sfz" in e:
                sfz_rel = e["sfz"]
                sfz_full = sfz_rel if os.path.isabs(sfz_rel) else os.path.normpath(os.path.join(base_dir, sfz_rel))
                builder.add_sfz_preset(
                    sfz_path=sfz_full,
                    dst_bank=e["dstBank"],
                    dst_preset=e["dstPreset"],
                    dst_name=e["name"],
                    default_release=e.get("release", 0.45),
                    default_attack=e.get("attack", 0.005),
                    gain_db=e.get("gainDb", 0.0),
                )
            else:
                builder.add_preset(
                    src=sources[e["source"]],
                    src_bank=e["srcBank"],
                    src_preset=e["srcPreset"],
                    dst_bank=e["dstBank"],
                    dst_preset=e["dstPreset"],
                    dst_name=e.get("name"),
                    max_vel_layers=e.get("maxVelLayers", 0),
                )

        out_rel = recipe["output"]
        out_path = out_rel if os.path.isabs(out_rel) else os.path.normpath(os.path.join(base_dir, out_rel))
        builder.write(out_path)
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(2)


if __name__ == "__main__":
    main()
