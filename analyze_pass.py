#!/usr/bin/env python3
"""Correlate METEOR M2-3 LRPT baseband SNR with SGP4 orbital geometry.

Reads a SatDump .ziq (ZIQ_ v1, zstd-compressed int8 I/Q) recording, locks the
recording timestamp to UTC via carrier Doppler fitting (iq^2 and iq^4 recovery),
computes FSPL-normalized relative antenna gain vs elevation and azimuth, exports
a correlation CSV, and generates a 4-panel summary plot.
"""

import argparse
import csv
import datetime
import json
import math
import os
import re
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import numpy as np
from scipy.signal import butter, filtfilt

# ---------------------------------------------------------------------------
# Configuration (override via CLI flags or site_config.json)
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ZIQ_PATH = os.path.join(ROOT_DIR, "recording.ziq")
OUT_CSV = os.path.join(ROOT_DIR, "pass_correlation.csv")
OUT_PNG = os.path.join(ROOT_DIR, "pass_analysis.png")

# METEOR M2-3 TLE (NORAD 57166)
TLE_LINE1 = "1 57166U 23091A   26354.64403669 -.00000021  00000-0  94129-5 0  9992"
TLE_LINE2 = "2 57166  98.5847  45.5593 0003806   4.9774 355.1442 14.24058771181055"

SITE_NAME = "Ground Station"
OBS_LAT_DEG = 40.0
OBS_LON_DEG = -88.0
OBS_ALT_KM = 0.215

CENTER_FREQ_HZ = 137.9e6
NOMINAL_FILE_TS_UTC = datetime.datetime(2026, 12, 21, 1, 40, 22, tzinfo=datetime.timezone.utc)
SPEED_OF_LIGHT_KMS = 299792.458


# ---------------------------------------------------------------------------
# TLE Parsing & WGS72 Near-Earth SGP4 Propagator
# ---------------------------------------------------------------------------
def parse_tle_exponent(field: str) -> float:
    """Parse TLE implicit-decimal scientific notation like ' 94129-5' or '-12345-4'."""
    s = field.strip()
    if not s:
        return 0.0
    m = re.match(r"^([+-]?)(\d+)([+-]\d+)$", s)
    if not m:
        raise ValueError(f"Unrecognized TLE exponent field: {field!r}")
    sign_str, mant, exp_str = m.groups()
    val = float("0." + mant) * (10.0 ** int(exp_str))
    return -val if sign_str == "-" else val


def parse_tle(line1: str, line2: str) -> dict:
    """Parse TLE fields cleanly, tolerating non-numeric ephemeris type char (e.g. 'p')."""
    # Sanitize ephemeris type column (index 62) if non-digit
    l1 = line1
    epoch_yr = int(l1[18:20])
    epoch_doy = float(l1[20:32])
    bstar = parse_tle_exponent(l1[53:61])

    incl_deg = float(line2[8:16])
    raan_deg = float(line2[17:25])
    ecco = float("0." + line2[26:33].strip())
    argp_deg = float(line2[34:42])
    mo_deg = float(line2[43:51])
    no_rev_day = float(line2[52:63])

    return {
        "epoch_yr": epoch_yr,
        "epoch_doy": epoch_doy,
        "bstar": bstar,
        "incl_deg": incl_deg,
        "raan_deg": raan_deg,
        "ecco": ecco,
        "argp_deg": argp_deg,
        "mo_deg": mo_deg,
        "no_rev_day": no_rev_day,
    }


def datetime_to_jd(dt: datetime.datetime) -> float:
    y, m, d = dt.year, dt.month, dt.day
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    frac = (dt.hour + dt.minute / 60.0 + (dt.second + dt.microsecond / 1e6) / 3600.0) / 24.0
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + frac + b - 1524.5


def gstime(jdut1: float) -> float:
    tut1 = (jdut1 - 2451545.0) / 36525.0
    temp = (
        -6.2e-6 * tut1**3
        + 0.093104 * tut1**2
        + (876600.0 * 3600.0 + 8640184.812866) * tut1
        + 67310.54841
    )
    temp = math.fmod(math.radians(temp / 240.0), 2.0 * math.pi)
    return temp + 2.0 * math.pi if temp < 0.0 else temp


class SGP4NearEarth:
    """Self-contained WGS72 near-earth SGP4 propagator (Vallado / Spacetrack #3)."""

    def __init__(self, epoch_yr, epoch_doy, bstar, incl_deg, raan_deg, ecco, argp_deg, mo_deg, no_rev_day):
        self.mu = 398600.8
        self.re = 6378.135
        self.xke = 60.0 / math.sqrt(self.re**3 / self.mu)
        self.j2 = 0.001082616
        self.j3 = -0.00000253881
        self.j4 = -0.00000165597
        self.j3oj2 = self.j3 / self.j2

        year = 2000 + epoch_yr if epoch_yr < 57 else 1900 + epoch_yr
        self.epoch_dt = datetime.datetime(year, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(
            days=epoch_doy - 1.0
        )
        self.jdsatepoch = datetime_to_jd(self.epoch_dt)
        self.bstar = bstar
        self.inclo = math.radians(incl_deg)
        self.nodeo = math.radians(raan_deg)
        self.ecco = ecco
        self.argpo = math.radians(argp_deg)
        self.mo = math.radians(mo_deg)
        self.no_kozai = no_rev_day * 2.0 * math.pi / 1440.0

        # Un-Kozai mean motion
        a1 = (self.xke / self.no_kozai) ** (2.0 / 3.0)
        cosio = math.cos(self.inclo)
        cosio2 = cosio * cosio
        x3thm1 = 3.0 * cosio2 - 1.0
        omeosq = 1.0 - ecco * ecco
        rteosq = math.sqrt(omeosq)
        d1 = 0.75 * self.j2 * x3thm1 / (rteosq * omeosq)
        del_ = d1 / (a1 * a1)
        adel = a1 * (1.0 - del_ * del_ - del_ * (1.0 / 3.0 + 134.0 * del_ * del_ / 81.0))
        del_ = d1 / (adel * adel)
        self.no_unkozai = self.no_kozai / (1.0 + del_)
        self.ao = (self.xke / self.no_unkozai) ** (2.0 / 3.0)

        self.sinio = math.sin(self.inclo)
        self.cosio = cosio
        self.cosio2 = cosio2
        self.x3thm1 = x3thm1
        self.x1mth2 = 1.0 - cosio2
        self.x7thm1 = 7.0 * cosio2 - 1.0

        perige_km = (self.ao * (1.0 - self.ecco) - 1.0) * self.re
        if perige_km < 156.0:
            raise ValueError(f"Low perigee ({perige_km:.1f} km) not supported.")

        s = 78.0 / self.re + 1.0
        qzms2t = ((120.0 - 78.0) / self.re) ** 4
        pinvsq = 1.0 / (self.ao * self.ao * omeosq * omeosq)
        tsi = 1.0 / (self.ao - s)
        self.eta = self.ao * ecco * tsi
        etasq = self.eta * self.eta
        eeta = ecco * self.eta
        psisq = abs(1.0 - etasq)
        coef = qzms2t * (tsi**4)
        coef1 = coef / (psisq**3.5)
        cc2 = coef1 * self.no_unkozai * (
            self.ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
            + 0.375 * self.j2 * tsi / psisq * x3thm1 * (8.0 + 3.0 * etasq * (8.0 + etasq))
        )
        self.cc1 = bstar * cc2
        cc3 = -2.0 * coef * tsi * self.j3oj2 * self.no_unkozai * self.sinio / ecco if ecco > 1e-4 else 0.0
        self.cc4 = 2.0 * self.no_unkozai * coef1 * self.ao * omeosq * (
            self.eta * (2.0 + 0.5 * etasq)
            + ecco * (0.5 + 2.0 * etasq)
            - self.j2 * tsi / (self.ao * psisq) * (
                -3.0 * x3thm1 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
                + 0.75 * self.x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq)) * math.cos(2.0 * self.argpo)
            )
        )
        self.cc5 = 2.0 * coef1 * self.ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq)

        cosio4 = cosio2 * cosio2
        temp1 = 1.5 * self.j2 * pinvsq * self.no_unkozai
        temp2 = 0.5 * temp1 * self.j2 * pinvsq
        temp3 = -0.46875 * self.j4 * pinvsq * pinvsq * self.no_unkozai
        self.mdot = (
            self.no_unkozai
            + 0.5 * temp1 * rteosq * x3thm1
            + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4)
        )
        self.argpdot = (
            -0.5 * temp1 * (1.0 - 5.0 * cosio2)
            + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4)
            + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4)
        )
        xhdot1 = -temp1 * cosio
        self.nodedot = xhdot1 + (0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2)) * cosio
        self.omgcof = bstar * cc3 * math.cos(self.argpo)
        self.xmcof = -2.0 / 3.0 * coef * bstar / eeta if ecco > 1e-4 else 0.0
        self.nodecf = 3.5 * omeosq * xhdot1 * self.cc1
        self.t2cof = 1.5 * self.cc1
        self.xlcof = -0.25 * self.j3oj2 * self.sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio)
        self.aycof = -0.5 * self.j3oj2 * self.sinio
        self.delmo = (1.0 + self.eta * math.cos(self.mo)) ** 3
        self.sinmao = math.sin(self.mo)
        self.d2 = 4.0 * self.ao * tsi * self.cc1 * self.cc1
        temp = self.d2 * tsi * self.cc1 / 3.0
        self.d3 = (17.0 * self.ao + s) * temp
        self.d4 = 0.5 * temp * self.ao * tsi * (221.0 * self.ao + 31.0 * s) * self.cc1
        self.t3cof = self.d2 + 2.0 * self.cc1 * self.cc1
        self.t4cof = 0.25 * (3.0 * self.d3 + self.cc1 * (12.0 * self.d2 + 10.0 * self.cc1 * self.cc1))
        self.t5cof = 0.2 * (
            3.0 * self.d4
            + 12.0 * self.cc1 * self.d3
            + 6.0 * self.d2 * self.d2
            + 15.0 * self.cc1 * self.cc1 * (2.0 * self.d2 + self.cc1 * self.cc1)
        )

    def az_el_range_doppler(self, dt_utc, lat_deg, lon_deg, alt_km, freq_hz=CENTER_FREQ_HZ):
        jd = datetime_to_jd(dt_utc)
        tsince = (jd - self.jdsatepoch) * 1440.0
        xmdf = self.mo + self.mdot * tsince
        argpdf = self.argpo + self.argpdot * tsince
        nodedf = self.nodeo + self.nodedot * tsince
        t2 = tsince * tsince
        nodem = nodedf + self.nodecf * t2
        tempa = 1.0 - self.cc1 * tsince
        tempe = self.bstar * self.cc4 * tsince
        templ = self.t2cof * t2
        temp = self.omgcof * tsince + self.xmcof * ((1.0 + self.eta * math.cos(xmdf)) ** 3 - self.delmo)
        mm = xmdf + temp
        argpm = argpdf - temp
        t3 = t2 * tsince
        t4 = t2 * t2
        tempa -= self.d2 * t2 + self.d3 * t3 + self.d4 * t4
        tempe += self.bstar * self.cc5 * (math.sin(mm) - self.sinmao)
        templ += self.t3cof * t3 + t4 * (self.t4cof + tsince * self.t5cof)

        am = (self.xke / self.no_unkozai) ** (2.0 / 3.0) * tempa * tempa
        em = self.ecco - tempe
        xlm = mm + argpm + nodem + self.no_unkozai * templ
        axnl = em * math.cos(argpm)
        temp = 1.0 / (am * (1.0 - em * em))
        aynl = em * math.sin(argpm) + temp * self.aycof
        xl = xlm + temp * self.xlcof * axnl

        u = math.fmod(xl - nodem, 2.0 * math.pi)
        if u < 0.0:
            u += 2.0 * math.pi
        eo1 = u
        for _ in range(10):
            se, ce = math.sin(eo1), math.cos(eo1)
            d = (u - aynl * ce + axnl * se - eo1) / (1.0 - ce * axnl - se * aynl)
            eo1 += max(-0.95, min(0.95, d))
            if abs(d) < 1e-12:
                break

        ecose = axnl * ce + aynl * se
        esine = axnl * se - aynl * ce
        el2 = axnl * axnl + aynl * aynl
        pl = am * (1.0 - el2)
        rl = am * (1.0 - ecose)
        rdotl = math.sqrt(am) * esine / rl
        rvdotl = math.sqrt(pl) / rl
        betal = math.sqrt(1.0 - el2)
        temp = esine / (1.0 + betal)
        sinu = am / rl * (se - aynl - axnl * temp)
        cosu = am / rl * (ce - axnl + aynl * temp)
        su = math.atan2(sinu, cosu)
        sin2u = 2.0 * cosu * sinu
        cos2u = 1.0 - 2.0 * sinu * sinu
        temp = 1.0 / pl
        temp1 = 0.5 * self.j2 * temp
        temp2 = temp1 * temp

        rk = rl * (1.0 - 1.5 * temp2 * betal * self.x3thm1) + 0.5 * temp1 * self.x1mth2 * cos2u
        uk = su - 0.25 * temp2 * self.x7thm1 * sin2u
        xnodek = nodem + 1.5 * temp2 * self.cosio * sin2u
        xinck = self.inclo + 1.5 * temp2 * self.cosio * self.sinio * cos2u
        rdotk = rdotl - self.no_unkozai * temp1 * self.x1mth2 * sin2u / self.xke
        rvdotk = rvdotl + self.no_unkozai * temp1 * (self.x1mth2 * cos2u + 1.5 * self.x3thm1) / self.xke

        suk, cuk = math.sin(uk), math.cos(uk)
        sik, cik = math.sin(xinck), math.cos(xinck)
        snk, cnk = math.sin(xnodek), math.cos(xnodek)
        xmx, xmy = -snk * cik, cnk * cik
        ux, uy, uz = xmx * suk + cnk * cuk, xmy * suk + snk * cuk, sik * suk
        vx, vy, vz = xmx * cuk - cnk * suk, xmy * cuk - snk * suk, sik * cuk
        vscale = self.re * self.xke / 60.0
        r = (rk * self.re * ux, rk * self.re * uy, rk * self.re * uz)
        v = (
            (rdotk * ux + rvdotk * vx) * vscale,
            (rdotk * uy + rvdotk * vy) * vscale,
            (rdotk * uz + rvdotk * vz) * vscale,
        )

        # TEME -> ECEF via GMST
        gmst = gstime(jd)
        cg, sg = math.cos(gmst), math.sin(gmst)
        we = 7.2921151467e-5
        rx = cg * r[0] + sg * r[1]
        ry = -sg * r[0] + cg * r[1]
        rz = r[2]
        vx_e = cg * v[0] + sg * v[1] + we * ry
        vy_e = -sg * v[0] + cg * v[1] - we * rx
        vz_e = v[2]

        # WGS84 Observer ECEF
        a, f = 6378.137, 1.0 / 298.257223563
        e2 = f * (2.0 - f)
        lat, lon = math.radians(lat_deg), math.radians(lon_deg)
        slat, clat = math.sin(lat), math.cos(lat)
        slon, clon = math.sin(lon), math.cos(lon)
        n_val = a / math.sqrt(1.0 - e2 * slat * slat)
        ox = (n_val + alt_km) * clat * clon
        oy = (n_val + alt_km) * clat * slon
        oz = (n_val * (1.0 - e2) + alt_km) * slat

        dx, dy, dz = rx - ox, ry - oy, rz - oz
        east = -slon * dx + clon * dy
        north = -slat * clon * dx - slat * slon * dy + clat * dz
        up = clat * clon * dx + clat * slon * dy + slat * dz

        rng_km = math.sqrt(dx * dx + dy * dy + dz * dz)
        el_deg = math.degrees(math.asin(up / rng_km))
        az_deg = math.degrees(math.atan2(east, north)) % 360.0
        range_rate_kms = (dx * vx_e + dy * vy_e + dz * vz_e) / rng_km
        doppler_hz = -range_rate_kms / SPEED_OF_LIGHT_KMS * freq_hz
        return az_deg, el_deg, rng_km, doppler_hz


# ---------------------------------------------------------------------------
# IQ Recording Reader (ZIQ & WAV) & Signal Processing
# ---------------------------------------------------------------------------
def parse_filename_utc(filename: str) -> datetime.datetime:
    """Parse UTC recording start timestamp from common SDR filename formats.

    Supports:
      - SatDump / ISO: YYYY-MM-DD_HH-MM-SS (or T/space and :/_/- separators)
      - SDR++:         HH-MM-SS_DD-MM-YYYY
      - SDR# / GQRX:   YYYYMMDD_HHMMSS[Z]
    """
    base = os.path.basename(filename)

    # SatDump / ISO-like: YYYY-MM-DD_HH-MM-SS
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[T_ ](\d{2})[:_-](\d{2})[:_-](\d{2})", base)
    if m:
        y, mo, d, h, mi, s = [int(x) for x in m.groups()]
        return datetime.datetime(y, mo, d, h, mi, s, tzinfo=datetime.timezone.utc)

    # SDR++: HH-MM-SS_DD-MM-YYYY
    m = re.search(r"(\d{2})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{4})", base)
    if m:
        h, mi, s, d, mo, y = [int(x) for x in m.groups()]
        return datetime.datetime(y, mo, d, h, mi, s, tzinfo=datetime.timezone.utc)

    # SDR# / GQRX / Airspy: YYYYMMDD_HHMMSS[Z]
    m = re.search(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})Z?(?!\d)", base)
    if m:
        y, mo, d, h, mi, s = [int(x) for x in m.groups()]
        return datetime.datetime(y, mo, d, h, mi, s, tzinfo=datetime.timezone.utc)

    raise ValueError(
        f"Could not parse UTC timestamp from filename '{base}'. "
        "Supported formats: YYYY-MM-DD_HH-MM-SS (SatDump), "
        "HH-MM-SS_DD-MM-YYYY (SDR++), or YYYYMMDD_HHMMSS[Z] (SDR#/GQRX). "
        "You can also enter a Start UTC override."
    )


def read_ziq_header(f):
    hdr = f.read(22)
    if len(hdr) < 22:
        raise ValueError("Truncated ZIQ header.")
    magic = hdr[:4]
    if magic != b"ZIQ_":
        raise ValueError(f"Unexpected ZIQ magic: {magic!r}")
    comp = hdr[4]
    bits = hdr[5]
    sr = int.from_bytes(hdr[6:14], "little")
    ann = int.from_bytes(hdr[14:22], "little")
    return {"format": "ziq", "magic": magic, "comp": comp, "bits": bits, "sample_rate": sr, "annotation_len": ann}


def read_wav_iq_header(f):
    """Parse a 2-channel I/Q WAV header, including IEEE float32 (format 3)."""
    riff = f.read(12)
    if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
        raise ValueError("Not a valid RIFF/WAVE file.")

    audio_format = None
    channels = None
    sr = None
    bits = None
    data_offset = None
    data_size = None

    while True:
        ch = f.read(8)
        if len(ch) < 8:
            break
        chunk_id, chunk_size = struct.unpack("<4sI", ch)
        if chunk_id == b"fmt ":
            fmt_bytes = f.read(chunk_size)
            if len(fmt_bytes) < 16:
                raise ValueError("Truncated WAV fmt chunk.")
            audio_format, channels, sr, _byte_rate, _block_align, bits = struct.unpack("<HHIIHH", fmt_bytes[:16])
            if chunk_size & 1:
                f.seek(1, os.SEEK_CUR)
        elif chunk_id == b"data":
            data_offset = f.tell()
            data_size = chunk_size
            break
        else:
            f.seek(chunk_size + (chunk_size & 1), os.SEEK_CUR)

    if audio_format is None or data_offset is None:
        raise ValueError("WAV file is missing required 'fmt ' or 'data' chunk.")
    if channels != 2:
        raise ValueError(f"Expected 2-channel I/Q WAV file, got {channels} channel(s).")
    if audio_format not in (1, 3):
        raise ValueError(f"Unsupported WAV audio format {audio_format} (supported: PCM=1, IEEE float=3).")
    if (audio_format == 1 and bits not in (8, 16, 32)) or (audio_format == 3 and bits != 32):
        raise ValueError(f"Unsupported WAV sample format: format={audio_format}, bits={bits}.")

    return {
        "format": "wav",
        "audio_format": audio_format,
        "channels": channels,
        "bits": bits,
        "sample_rate": sr,
        "data_offset": data_offset,
        "data_size": data_size,
    }


def _decode_iq_bytes(raw: bytes, hdr: dict):
    """Convert raw interleaved I/Q bytes to (complex64 iq, float clip_frac)."""
    fmt = hdr.get("format", "ziq")
    bits = hdr["bits"]
    if fmt == "wav":
        af = hdr["audio_format"]
        if af == 1 and bits == 8:
            arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
            clip_frac = float(np.mean(np.abs(arr) >= 126.0))
        elif af == 1 and bits == 16:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 32500.0))
        elif af == 1 and bits == 32:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 2.1e9))
        elif af == 3 and bits == 32:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 0.99))
        else:
            raise ValueError(f"Unsupported WAV format: {hdr}")
    else:
        if bits == 8:
            arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 126.0))
        elif bits == 16:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 32500.0))
        elif bits == 32:
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            clip_frac = float(np.mean(np.abs(arr) >= 0.99))
        else:
            raise ValueError(f"Unsupported ZIQ bit depth: {bits}")
    return (arr[0::2] + 1j * arr[1::2]).astype(np.complex64, copy=False), clip_frac


def scan_iq_recording(path: str, mode: str = "meteor_lrpt"):
    """Read a .ziq (raw/zstd int8/int16/float32) or 2-ch .wav IQ recording.

    Computes 1s averaged PSDs, clipping fractions, and mode-specific 5s carrier
    frequency estimates ('meteor_lrpt', 'noaa_apt', or 'generic_nb').
    """
    mode = (mode or "meteor_lrpt").strip().lower()
    if mode not in ("meteor_lrpt", "noaa_apt", "generic_nb"):
        raise ValueError(f"Unsupported signal mode: {mode!r}")

    psds = []
    clip_fracs = []
    carrier_records = []  # (sec, f_primary, f_aux, snr_metric, rsym)
    total_bytes = 0

    with open(path, "rb") as f:
        magic = f.read(4)
        f.seek(0)
        if magic == b"ZIQ_":
            hdr = read_ziq_header(f)
            if hdr["comp"] not in (0, 1):
                raise ValueError(f"Unsupported ZIQ compression mode: {hdr['comp']} (expected 0=raw or 1=zstd).")
            if hdr["bits"] not in (8, 16, 32):
                raise ValueError(f"Unsupported ZIQ bit depth: {hdr['bits']} (expected 8, 16, or 32).")
            if hdr["annotation_len"] > 0:
                f.read(hdr["annotation_len"])
            bytes_per_sample = hdr["bits"] // 8
            max_bytes = None
            use_zstd = hdr["comp"] == 1
        elif magic == b"RIFF":
            hdr = read_wav_iq_header(f)
            f.seek(hdr["data_offset"], os.SEEK_SET)
            bytes_per_sample = hdr["bits"] // 8
            max_bytes = hdr["data_size"]
            use_zstd = False
        else:
            raise ValueError(f"Unrecognized IQ file format (magic={magic!r}). Expected .ziq (ZIQ_) or .wav (RIFF).")

        sr = int(hdr["sample_rate"])
        if sr <= 0:
            raise ValueError(f"Invalid sample rate: {sr}")
        bytes_per_sec = sr * 2 * bytes_per_sample

        if sr >= 65536:
            nfft = 4096
        else:
            nfft = max(256, 1 << int(math.floor(math.log2(max(256, sr // 8)))))
        nfft = min(nfft, sr)
        nblocks = max(1, min(64, sr // nfft))
        win = np.hanning(nfft).astype(np.float32)

        # Precompute mode-specific carrier estimator parameters
        lrpt_enabled = mode == "meteor_lrpt" and sr >= 200000
        if lrpt_enabled:
            decim = 4 if sr >= 720000 else (2 if sr >= 360000 else 1)
            blk_len = (min(sr, 262144) // decim) * decim
            b_lp, a_lp = butter(5, min(70000.0, 0.42 * sr) / (sr / 2.0))
            fs_dec = sr / float(decim)
            n_dec = blk_len // decim
            fp_dec = np.fft.fftshift(np.fft.fftfreq(n_dec, d=1.0 / fs_dec))
            m4 = np.abs(fp_dec) <= 40000.0
            mp = (fp_dec >= 60000.0) & (fp_dec <= 84000.0)
            mn = (fp_dec >= -84000.0) & (fp_dec <= -60000.0)

        apt_enabled = mode == "noaa_apt"
        if apt_enabled:
            apt_n = min(sr, 65536)
            apt_win = np.hanning(apt_n).astype(np.float32)
            fp_apt = np.fft.fftshift(np.fft.fftfreq(apt_n, d=1.0 / sr))
            m_apt = (np.abs(fp_apt) >= 250.0) & (np.abs(fp_apt) <= min(10000.0, 0.42 * sr))

        def _process_stream(reader, limit_bytes):
            nonlocal total_bytes
            buf = bytearray()
            sec_idx = 0
            remaining = limit_bytes
            while True:
                if remaining is not None:
                    if remaining <= 0:
                        break
                    to_read = min(bytes_per_sec, remaining)
                else:
                    to_read = bytes_per_sec
                chunk = reader.read(to_read)
                if not chunk:
                    break
                if remaining is not None:
                    remaining -= len(chunk)
                total_bytes += len(chunk)
                buf.extend(chunk)
                while len(buf) >= bytes_per_sec:
                    sec = bytes(buf[:bytes_per_sec])
                    del buf[:bytes_per_sec]
                    iq, clip_f = _decode_iq_bytes(sec, hdr)
                    clip_fracs.append(clip_f)

                    # 1s averaged Hann PSD (DC-removed per block)
                    blocks = iq[: nblocks * nfft].reshape(nblocks, nfft)
                    blocks = blocks - np.mean(blocks, axis=1, keepdims=True)
                    spec = np.fft.fftshift(np.fft.fft(blocks * win, axis=1), axes=1)
                    psds.append(np.mean(np.abs(spec) ** 2, axis=0))

                    # Carrier frequency recovery every 5 s
                    if lrpt_enabled and sec_idx >= 15 and sec_idx % 5 == 0:
                        blk = iq[:blk_len] - np.mean(iq[:blk_len])
                        iqf = filtfilt(b_lp, a_lp, blk)[::decim]
                        std = float(np.std(iqf))
                        if std > 0.0:
                            iqf_n = iqf / std
                        else:
                            iqf_n = iqf

                        sp4 = np.abs(np.fft.fftshift(np.fft.fft(iqf_n**4)))
                        sp4_m = sp4[m4]
                        i4 = int(np.argmax(sp4_m))
                        f_iq4 = float(fp_dec[m4][i4] / 4.0)
                        snr_iq4 = float(sp4_m[i4] / max(float(np.median(sp4_m)), 1e-12))

                        sp2 = np.abs(np.fft.fftshift(np.fft.fft(iqf_n**2)))
                        f2p = float(fp_dec[mp][int(np.argmax(sp2[mp]))])
                        f2n = float(fp_dec[mn][int(np.argmax(sp2[mn]))])
                        f_iq2 = 0.25 * (f2p + f2n)
                        rsym = 0.5 * (f2p - f2n)
                        carrier_records.append((sec_idx, f_iq2, f_iq4, snr_iq4, rsym))
                    elif apt_enabled and sec_idx % 5 == 0 and np.any(m_apt):
                        blk = iq[:apt_n] - np.mean(iq[:apt_n])
                        sp = np.abs(np.fft.fftshift(np.fft.fft(blk * apt_win)))
                        sp_m = sp[m_apt]
                        idx = int(np.argmax(sp_m))
                        f_peak = float(fp_apt[m_apt][idx])
                        peak_snr = float(sp_m[idx] / max(float(np.median(sp_m)), 1e-12))
                        carrier_records.append((sec_idx, f_peak, f_peak, peak_snr, 0.0))

                    sec_idx += 1

        if use_zstd:
            import zstandard as zstd
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(f, read_size=1024 * 1024) as reader:
                _process_stream(reader, max_bytes)
        else:
            _process_stream(f, max_bytes)

    if not psds:
        raise ValueError("Recording is shorter than 1 second.")

    dur_s = total_bytes / float(sr * 2 * bytes_per_sample)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sr))
    return hdr, dur_s, freqs, np.array(psds), np.array(clip_fracs), carrier_records


def scan_ziq(path: str):
    """Backwards-compatible wrapper for scanning a METEOR LRPT .ziq recording."""
    return scan_iq_recording(path, mode="meteor_lrpt")


def compute_pass_snr(freqs: np.ndarray, psds: np.ndarray, dop_shifted: np.ndarray, mode: str = "meteor_lrpt"):
    """Adaptively pick out-of-band noise bins and compute per-second SNR (dB)."""
    mode = (mode or "meteor_lrpt").strip().lower()
    f_nyq = float(np.max(np.abs(freqs)))

    if mode == "noaa_apt":
        sig_bw = min(18000.0, 0.30 * f_nyq)
        dc_notch = 400.0
    elif mode == "generic_nb":
        sig_bw = min(25000.0, 0.30 * f_nyq)
        dc_notch = 1000.0
    else:
        sig_bw = min(30000.0, 0.30 * f_nyq)
        dc_notch = 1500.0

    if f_nyq >= 350000.0:
        noise_m = ((freqs >= -320000.0) & (freqs <= -230000.0)) | ((freqs >= 200000.0) & (freqs <= 320000.0))
    else:
        noise_m = (np.abs(freqs) >= max(sig_bw + 6000.0, 0.55 * f_nyq)) & (np.abs(freqs) <= 0.92 * f_nyq)
        if int(np.sum(noise_m)) < 4:
            noise_m = np.abs(freqs) >= 0.70 * f_nyq

    n_est = np.maximum(np.median(psds[:, noise_m], axis=1), 1e-12)
    noise_db = 10.0 * np.log10(n_est)
    n_sec = len(psds)
    s_only = np.zeros(n_sec)
    for i in range(n_sec):
        fc = float(dop_shifted[i])
        sig_m = (np.abs(freqs - fc) <= sig_bw) & (np.abs(freqs) >= dc_notch)
        if not np.any(sig_m):
            sig_m = np.abs(freqs - fc) <= sig_bw
        if not np.any(sig_m):
            sig_m = np.ones_like(freqs, dtype=bool)
        s_only[i] = max(float(np.mean(psds[i, sig_m])) - float(n_est[i]), 1e-3)
    snr_db = 10.0 * np.log10(s_only / n_est)
    return n_est, noise_db, snr_db


def fit_doppler_time_offset(sat: SGP4NearEarth, carrier_records, mode: str = "meteor_lrpt", allow_fallback: bool = True):
    """Fit (dt_off, df_osc) locking recording start time to UTC."""
    mode = (mode or "meteor_lrpt").strip().lower()
    if mode == "meteor_lrpt":
        valid = [r for r in carrier_records if 71900.0 <= r[4] <= 72100.0]
    elif mode == "noaa_apt":
        valid = [r for r in carrier_records if r[3] >= 6.0]
    else:
        valid = []

    if mode == "generic_nb" or len(valid) < 5:
        if allow_fallback:
            return {
                "ts": np.array([], dtype=float),
                "f_iq2": np.array([], dtype=float),
                "f_iq4": np.array([], dtype=float),
                "snr4": np.array([], dtype=float),
                "dt_off_s": 0.0,
                "df_osc_hz": 0.0,
                "rms_hz": None,
                "iq2_iq4_diff_rms_hz": float("nan"),
                "n_points": len(valid),
                "n_strong_iq4": 0,
                "doppler_locked": False,
            }
        raise ValueError("Insufficient carrier detections in recording to lock Doppler.")

    ts = np.array([r[0] for r in valid], dtype=float)
    f_iq2 = np.array([r[1] for r in valid], dtype=float)
    f_iq4 = np.array([r[2] for r in valid], dtype=float)
    snr4 = np.array([r[3] for r in valid], dtype=float)

    strong = snr4 >= 10.0
    if mode == "meteor_lrpt" and np.any(strong):
        iq2_iq4_diff_rms = float(np.sqrt(np.mean((f_iq2[strong] - f_iq4[strong]) ** 2)))
    else:
        iq2_iq4_diff_rms = float("nan")

    def make_eval(t_arr, f_arr):
        def eval_offset(dt_off):
            dops = np.array([
                sat.az_el_range_doppler(
                    NOMINAL_FILE_TS_UTC + datetime.timedelta(seconds=float(t + dt_off)),
                    OBS_LAT_DEG, OBS_LON_DEG, OBS_ALT_KM, CENTER_FREQ_HZ,
                )[3]
                for t in t_arr
            ])
            df = float(np.mean(f_arr - dops))
            rms = float(np.sqrt(np.mean((f_arr - dops - df) ** 2)))
            return rms, df, dops
        return eval_offset

    eval_offset = make_eval(ts, f_iq2)

    # Coarse grid search (-600..+600 s, 1 s step)
    best = (1e18, 0.0, 0.0)
    for dt_off in np.linspace(-600.0, 600.0, 1201):
        rms, df, _ = eval_offset(dt_off)
        if rms < best[0]:
            best = (rms, float(dt_off), df)

    # Fine grid search (+/- 5 s around coarse best, 0.01 s step)
    c_off = best[1]
    best_fine = (1e18, c_off, best[2])
    for dt_off in np.linspace(c_off - 5.0, c_off + 5.0, 1001):
        rms, df, _ = eval_offset(dt_off)
        if rms < best_fine[0]:
            best_fine = (rms, float(dt_off), df)

    rms, dt_off, df_osc = best_fine

    # Single outlier-rejection pass for FM carrier peak detection (NOAA APT)
    if mode == "noaa_apt" and len(ts) >= 8:
        _, df0, dops0 = eval_offset(dt_off)
        resid = f_iq2 - dops0 - df0
        mad = float(np.median(np.abs(resid - np.median(resid))))
        keep = np.abs(resid) <= max(350.0, 3.0 * 1.4826 * mad)
        if int(np.sum(keep)) >= 5 and int(np.sum(keep)) < len(ts):
            ts, f_iq2, f_iq4, snr4 = ts[keep], f_iq2[keep], f_iq4[keep], snr4[keep]
            strong = snr4 >= 10.0
            eval_offset = make_eval(ts, f_iq2)
            c_off = dt_off
            best_fine = (1e18, c_off, df_osc)
            for dt_cand in np.linspace(c_off - 5.0, c_off + 5.0, 1001):
                r_c, df_c, _ = eval_offset(dt_cand)
                if r_c < best_fine[0]:
                    best_fine = (r_c, float(dt_cand), df_c)
            rms, dt_off, df_osc = best_fine

    return {
        "ts": ts,
        "f_iq2": f_iq2,
        "f_iq4": f_iq4,
        "snr4": snr4,
        "dt_off_s": dt_off,
        "df_osc_hz": df_osc,
        "rms_hz": rms,
        "iq2_iq4_diff_rms_hz": iq2_iq4_diff_rms,
        "n_points": len(ts),
        "n_strong_iq4": int(np.sum(strong)),
        "doppler_locked": True,
    }


def smooth_median(x: np.ndarray, half_win: int = 2) -> np.ndarray:
    out = np.empty_like(x)
    n = len(x)
    for i in range(n):
        out[i] = np.median(x[max(0, i - half_win) : min(n, i + half_win + 1)])
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_plot(data: dict, fit: dict, t_start: datetime.datetime, tca_idx: int, peak_idx: int,
              site_name: str = SITE_NAME, out_png: str = OUT_PNG, freq_hz: float = CENTER_FREQ_HZ):
    t = data["sec"]
    az = data["az_deg"]
    el = data["el_deg"]
    snr = data["snr_db"]
    noise = data["noise_db"]
    rel_gain = data["rel_gain_db"]
    rel_gain_raw = data["rel_gain_raw_db"]
    snr_s = smooth_median(snr, half_win=2)
    rel_gain_s = smooth_median(rel_gain, half_win=2)
    freq_mhz = freq_hz / 1e6

    fig = plt.figure(figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Satellite Pass Analysis — {site_name} @ {freq_mhz:.3f} MHz\n"
        f"Doppler-Locked UTC Start: {t_start.strftime('%Y-%m-%d %H:%M:%S.%f')[:-4]} UTC "
        f"(filename {fit['dt_off_s']:+.2f} s)  |  Duration: {len(t)} s  |  LO Offset: {fit['df_osc_hz']:+.0f} Hz ({fit['df_osc_hz']/freq_mhz:.1f} ppm)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # --- Panel 1: Doppler Verification ---
    ax1 = fig.add_subplot(2, 2, 1)
    pred_curve = data["doppler_hz"] + fit["df_osc_hz"]
    ax1.plot(t, pred_curve, color="#1f77b4", lw=2.0, label="SGP4 predicted + LO offset")
    ax1.scatter(fit["ts"], fit["f_iq2"], s=22, color="#d62728", alpha=0.85, zorder=4, label="Measured iq² sideband midpoint")
    strong = fit["snr4"] >= 10.0
    ax1.scatter(
        fit["ts"][strong], fit["f_iq4"][strong], s=14, marker="x", color="#2ca02c", alpha=0.9, zorder=5,
        label="Measured iq⁴/4 (SNR≥10)"
    )
    ax1.axvline(tca_idx, color="#555555", ls="--", lw=1.0, alpha=0.7)
    ax1.text(tca_idx + 8, -1150, f"TCA\nt={tca_idx}s\nEl={el[tca_idx]:.1f}°", fontsize=8, color="#444444", va="center",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.88))

    stats_txt = (
        f"t_start = {t_start.strftime('%H:%M:%S.%f')[:-4]} UTC\n"
        f"Δt from filename = {fit['dt_off_s']:+.2f} s\n"
        f"LO offset = {fit['df_osc_hz']:+.1f} Hz ({fit['df_osc_hz']/freq_mhz:.2f} ppm)\n"
        f"RMS residual = {fit['rms_hz']:.2f} Hz (N={fit['n_points']})\n"
        f"iq² vs iq⁴ RMS = {fit['iq2_iq4_diff_rms_hz']:.2f} Hz"
    )
    ax1.text(
        0.03, 0.05, stats_txt, transform=ax1.transAxes, fontsize=8.5,
        family="monospace", va="bottom",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f9fc", edgecolor="#b0bec5", alpha=0.95),
    )
    ax1.set_title("1. Doppler Verification (Time-Lock Proof)", fontweight="bold")
    ax1.set_xlabel("Recording Elapsed Time (s)")
    ax1.set_ylabel("Carrier Frequency Offset (Hz)")
    ax1.set_xlim(0, len(t) - 1)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8)

    # --- Panel 2: In-Band LRPT SNR & Noise Floor vs Time ---
    ax2 = fig.add_subplot(2, 2, 2)
    l1, = ax2.plot(t, snr, color="#9ecae1", lw=0.8, alpha=0.85, label="In-band SNR (1 s raw)")
    l2, = ax2.plot(t, snr_s, color="#08519c", lw=2.0, label="In-band SNR (5 s median)")
    ax2.axvline(peak_idx, color="#2ca02c", ls="--", lw=1.2, alpha=0.85)
    ax2.axvline(tca_idx, color="#555555", ls="--", lw=1.2, alpha=0.85)
    pk_off_x = max(10, peak_idx - 108) if peak_idx > len(t) * 0.4 else min(len(t) - 60, peak_idx + 20)
    ax2.annotate(
        f"Peak\nt={peak_idx}s\nEl={el[peak_idx]:.1f}°, Az={az[peak_idx]:.0f}°\n{snr[peak_idx]:+.1f} dB",
        xy=(peak_idx, snr_s[peak_idx]), xytext=(pk_off_x, min(20.0, float(np.max(snr_s)) + 1.0)),
        fontsize=8, color="#1b5e20", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#2ca02c", alpha=0.9),
    )
    ax2.annotate(
        f"TCA\nt={tca_idx}s\nEl={el[tca_idx]:.1f}°, Az={az[tca_idx]:.0f}°",
        xy=(tca_idx, snr_s[tca_idx]), xytext=(min(len(t) - 55, tca_idx + 18), float(np.max(snr_s)) - 0.5),
        fontsize=8, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#888888", alpha=0.9),
    )

    ax2r = ax2.twinx()
    noise_rel = noise - np.median(noise)
    l3, = ax2r.plot(t, noise_rel, color="#ff7f0e", lw=1.1, alpha=0.8, label="Noise floor Δ (dB, right axis)")
    ax2r.set_ylabel("Relative Noise Floor Δ (dB)", color="#c85a00")
    ax2r.tick_params(axis="y", labelcolor="#c85a00")
    ax2r.set_ylim(-2.0, 4.0)

    ax2.set_title("2. In-Band SNR & Noise Floor", fontweight="bold")
    ax2.set_xlabel("Recording Elapsed Time (s)")
    ax2.set_ylabel("In-Band SNR (dB)")
    ax2.set_xlim(0, len(t) - 1)
    ax2.set_ylim(min(-6.0, float(np.min(snr)) - 1.5), max(21.5, float(np.max(snr)) + 3.0))
    ax2.grid(True, alpha=0.3)
    handles = [l1, l2, l3]
    ax2.legend(handles=handles, labels=[h.get_label() for h in handles], loc="lower left", fontsize=7.8, framealpha=0.92)

    # --- Panel 3: FSPL-Normalized Relative Gain vs Elevation ---
    ax3 = fig.add_subplot(2, 2, 3)
    asc = np.arange(len(t)) <= tca_idx
    desc = np.arange(len(t)) >= tca_idx

    ax3.plot(el[asc], rel_gain[asc], color="#9ecae1", lw=0.7, alpha=0.55)
    ax3.plot(el[asc], rel_gain_s[asc], color="#1f77b4", lw=2.2, label=f"Ascending (Az {az[0]:.0f}°→{az[tca_idx]:.0f}°)")
    ax3.plot(el[desc], rel_gain[desc], color="#fcae91", lw=0.7, alpha=0.55)
    ax3.plot(el[desc], rel_gain_s[desc], color="#d62728", lw=2.2, label=f"Descending (Az {az[tca_idx]:.0f}°→{az[-1]:.0f}°)")
    early = np.arange(len(t)) <= min(len(t) - 1, 105)
    ax3.plot(el[early], smooth_median(rel_gain_raw[early], 2), color="#17becf", lw=1.2, ls=":", label="Excess S+FSPL check")

    # Theoretical RHCP turnstile elevation reference curves anchored near peak elevation
    el_max = max(42.0, float(np.max(el)) + 3.0)
    el_grid = np.linspace(1.0, el_max, 400)
    sin_el = np.sin(np.radians(el_grid))
    anchor_el = float(np.clip(el[peak_idx], 15.0, float(np.max(el)) - 1.0))
    anchor_sel = np.abs(el - anchor_el) < 1.2
    anchor_val = float(np.median(rel_gain_s[anchor_sel])) if np.any(anchor_sel) else float(np.percentile(rel_gain_s, 90))
    sin_a = math.sin(math.radians(anchor_el))

    def norm_curve(pattern_vals, p_anchor):
        return 20.0 * np.log10(np.maximum(pattern_vals, 1e-4) / p_anchor) + anchor_val

    rhcp_free = (1.0 + sin_el) / 2.0
    rhcp_free_a = (1.0 + sin_a) / 2.0
    rhcp_refl = rhcp_free * np.sin(0.5 * math.pi * sin_el)
    rhcp_refl_a = rhcp_free_a * math.sin(0.5 * math.pi * sin_a)
    rhcp_gnd = rhcp_free * np.abs(np.sin(2.0 * math.pi * 1.40 * sin_el))
    rhcp_gnd_db = np.clip(norm_curve(rhcp_gnd, rhcp_free_a), -25.0, 22.0)

    ax3.plot(el_grid, norm_curve(rhcp_free, rhcp_free_a), color="#2ca02c", ls="--", lw=1.4, label="Ideal RHCP (free space)")
    ax3.plot(el_grid, norm_curve(rhcp_refl, rhcp_refl_a), color="#9467bd", ls="-.", lw=1.4, label="Ideal RHCP + λ/4 reflector")
    ax3.plot(el_grid, rhcp_gnd_db, color="#8c564b", ls=":", lw=1.3, alpha=0.85, label="Ground-bounce ref (h=1.40λ)")

    ax3.set_title("3. FSPL-Normalized Relative Antenna Gain vs Elevation", fontweight="bold")
    ax3.set_xlabel("Elevation Angle (deg)")
    ax3.set_ylabel("Relative Gain Proxy: SNR + FSPL_rel (dB)")
    ax3.set_xlim(0, el_max)
    ax3.set_ylim(min(-5.0, float(np.min(rel_gain)) - 2.0), max(21.5, float(np.max(rel_gain)) + 2.5))
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower right", fontsize=7.2, ncol=1, framealpha=0.92)

    # --- Panel 4: Polar Skyplot ---
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")
    ax4.set_theta_zero_location("N")
    ax4.set_theta_direction(-1)

    theta = np.radians(az)
    r = 90.0 - el
    pts = np.array([theta, r]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    norm = mcolors.Normalize(vmin=0.0, vmax=18.0)
    lc = LineCollection(segs, cmap="viridis", norm=norm, linewidth=4.5, zorder=3)
    lc.set_array(rel_gain_s[:-1])
    ax4.add_collection(lc)

    # Dynamic time ticks every 60 s
    tick_secs = list(range(0, len(t), 60))
    for s in tick_secs:
        ax4.scatter(theta[s], r[s], color="black", s=22, zorder=5)
        lr = min(87.0, r[s] + 5.0)
        ax4.text(theta[s], lr, f"{s}s", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=6)

    # Highlight Peak and TCA
    ax4.scatter(theta[peak_idx], r[peak_idx], marker="D", s=70, color="#00e676", edgecolor="black", lw=0.8, zorder=7, label=f"Peak (Az {az[peak_idx]:.0f}°, El {el[peak_idx]:.1f}°)")
    ax4.scatter(theta[tca_idx], r[tca_idx], marker="*", s=160, color="#ff5252", edgecolor="black", lw=0.7, zorder=7, label=f"TCA (Az {az[tca_idx]:.0f}°, El {el[tca_idx]:.1f}°)")

    ax4.set_ylim(0, 90)
    ax4.set_yticks([0, 30, 60, 90])
    ax4.set_yticklabels(["90°", "60°", "30°", "0°"], fontsize=8)
    ax4.set_rlabel_position(225)
    ax4.grid(True, alpha=0.35)
    ax4.set_title("4. Polar Skyplot Colored by Relative Gain (dB)", fontweight="bold", pad=16)

    cbar = fig.colorbar(lc, ax=ax4, pad=0.10, shrink=0.82)
    cbar.set_label("RelGain = SNR + FSPL_rel (dB)", fontsize=9)
    ax4.legend(loc="lower left", bbox_to_anchor=(-0.22, -0.14), fontsize=7.5, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.0, 1, 0.93])
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _load_config(config_path: str) -> dict:
    if not config_path or not os.path.isfile(config_path):
        return {}
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)


def _load_tle_file(tle_file: str):
    with open(tle_file, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
        return lines[1], lines[2]
    if len(lines) >= 2 and lines[0].startswith("1 ") and lines[1].startswith("2 "):
        return lines[0], lines[1]
    raise ValueError(f"TLE file {tle_file} must contain lines starting with '1 ' and '2 '.")


def main():
    global ZIQ_PATH, OUT_CSV, OUT_PNG, SITE_NAME, OBS_LAT_DEG, OBS_LON_DEG, OBS_ALT_KM
    global CENTER_FREQ_HZ, NOMINAL_FILE_TS_UTC

    ap = argparse.ArgumentParser(description="Analyze a SatDump .ziq satellite pass recording.")
    ap.add_argument("--ziq", default=None, help="Path to SatDump .ziq recording")
    ap.add_argument("--config", default=None, help="Path to site_config.json")
    ap.add_argument("--lat", type=float, default=None, help="Observer latitude (deg)")
    ap.add_argument("--lon", type=float, default=None, help="Observer longitude (deg)")
    ap.add_argument("--alt-km", type=float, default=None, help="Observer altitude above sea level (km)")
    ap.add_argument("--freq-mhz", type=float, default=None, help="Center RF frequency (MHz)")
    ap.add_argument("--site-name", default=None, help="Display name for plots")
    ap.add_argument("--tle-file", default=None, help="Path to text file containing TLE")
    ap.add_argument("--out-csv", default=OUT_CSV, help="Output CSV path")
    ap.add_argument("--out-png", default=OUT_PNG, help="Output PNG plot path")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    ziq_path = args.ziq or ZIQ_PATH
    out_csv = args.out_csv
    out_png = args.out_png

    SITE_NAME = args.site_name or cfg.get("site_name", SITE_NAME)
    OBS_LAT_DEG = args.lat if args.lat is not None else float(cfg.get("lat_deg", OBS_LAT_DEG))
    OBS_LON_DEG = args.lon if args.lon is not None else float(cfg.get("lon_deg", OBS_LON_DEG))
    if args.alt_km is not None:
        OBS_ALT_KM = args.alt_km
    elif "ground_elev_ft" in cfg:
        alt_ft = float(cfg["ground_elev_ft"]) + float(cfg.get("ant_agl_ft", 10.0))
        OBS_ALT_KM = alt_ft / 3.280839895013123 / 1000.0
    if args.freq_mhz is not None:
        CENTER_FREQ_HZ = args.freq_mhz * 1e6
    elif "freq_hz" in cfg:
        CENTER_FREQ_HZ = float(cfg["freq_hz"])

    if not os.path.isfile(ziq_path):
        raise FileNotFoundError(f"ZIQ recording not found: {ziq_path}. Pass --ziq /path/to/file.ziq")

    NOMINAL_FILE_TS_UTC = parse_filename_utc(ziq_path)
    l1, l2 = _load_tle_file(args.tle_file) if args.tle_file else (TLE_LINE1, TLE_LINE2)

    tle = parse_tle(l1, l2)
    sat = SGP4NearEarth(**tle)
    print(f"Satellite epoch UTC : {sat.epoch_dt}")

    hdr, dur_s, freqs, psds, clip_fracs, carrier_records = scan_ziq(ziq_path)
    n_sec = len(psds)
    print(f"ZIQ header          : {hdr}")
    print(f"Duration            : {dur_s:.3f} s ({dur_s/60.0:.2f} min), full secs={n_sec}")
    print(f"Max ADC clip frac   : {np.max(clip_fracs):.2e}")

    fit = fit_doppler_time_offset(sat, carrier_records)
    t_start = NOMINAL_FILE_TS_UTC + datetime.timedelta(seconds=fit["dt_off_s"])
    t_end = t_start + datetime.timedelta(seconds=dur_s)
    print(f"\n=== Doppler Time-Lock Fit (N={fit['n_points']}) ===")
    print(f"Fitted t_start UTC  : {t_start}")
    print(f"Fitted t_end   UTC  : {t_end}")
    print(f"dt_off from name    : {fit['dt_off_s']:+.2f} s")
    print(f"LO offset (df_osc)  : {fit['df_osc_hz']:+.1f} Hz ({fit['df_osc_hz']/(CENTER_FREQ_HZ/1e6):.2f} ppm)")
    print(f"RMS residual (iq^2) : {fit['rms_hz']:.2f} Hz")
    print(f"iq^2 vs iq^4 RMS    : {fit['iq2_iq4_diff_rms_hz']:.2f} Hz (N_strong={fit['n_strong_iq4']})")

    # Compute orbital geometry per second
    secs = np.arange(n_sec)
    utcs = [t_start + datetime.timedelta(seconds=int(s)) for s in secs]
    az = np.zeros(n_sec)
    el = np.zeros(n_sec)
    rng = np.zeros(n_sec)
    dop = np.zeros(n_sec)
    for i, dt in enumerate(utcs):
        az[i], el[i], rng[i], dop[i] = sat.az_el_range_doppler(
            dt, OBS_LAT_DEG, OBS_LON_DEG, OBS_ALT_KM, CENTER_FREQ_HZ
        )

    tca_idx = int(np.argmin(rng))
    r_tca = float(rng[tca_idx])
    fspl_rel = 20.0 * np.log10(rng / r_tca)

    # Clean noise floor bands (avoiding RFI spurs at -187, +111, +368 kHz)
    noise_m = ((freqs >= -320000.0) & (freqs <= -230000.0)) | ((freqs >= 200000.0) & (freqs <= 320000.0))
    n_est = np.median(psds[:, noise_m], axis=1)
    noise_db = 10.0 * np.log10(n_est)

    # Doppler-tracked flat-top LRPT in-band power (|f - f_c| <= 30 kHz, excluding |f| < 1.5 kHz DC spike)
    s_only = np.zeros(n_sec)
    for i in range(n_sec):
        fc = dop[i] + fit["df_osc_hz"]
        sig_m = (np.abs(freqs - fc) <= 30000.0) & (np.abs(freqs) >= 1500.0)
        s_plus_n = float(np.mean(psds[i, sig_m]))
        s_only[i] = max(s_plus_n - n_est[i], 1e-3)

    snr_db = 10.0 * np.log10(s_only / n_est)
    rel_gain_db = snr_db + fspl_rel

    # Raw excess signal power cross-check (shifted so median near TCA matches rel_gain_db)
    s_db_raw = 10.0 * np.log10(s_only) + fspl_rel
    tca_sl = slice(max(0, tca_idx - 10), min(n_sec, tca_idx + 11))
    s_db_raw_shift = s_db_raw + (np.median(rel_gain_db[tca_sl]) - np.median(s_db_raw[tca_sl]))

    peak_idx = int(np.argmax(snr_db))
    peak_rg_idx = int(np.argmax(rel_gain_db))

    # Write CSV
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "sec", "utc_iso", "az_deg", "el_deg", "range_km",
            "doppler_pred_hz", "fspl_rel_db", "snr_inband_db",
            "noise_floor_db", "rel_gain_db",
        ])
        for i in range(n_sec):
            w.writerow([
                int(secs[i]),
                utcs[i].isoformat(),
                f"{az[i]:.3f}",
                f"{el[i]:.3f}",
                f"{rng[i]:.2f}",
                f"{dop[i]:.2f}",
                f"{fspl_rel[i]:.3f}",
                f"{snr_db[i]:.3f}",
                f"{noise_db[i]:.3f}",
                f"{rel_gain_db[i]:.3f}",
            ])

    data = {
        "sec": secs,
        "az_deg": az,
        "el_deg": el,
        "range_km": rng,
        "doppler_hz": dop,
        "fspl_rel_db": fspl_rel,
        "snr_db": snr_db,
        "noise_db": noise_db,
        "rel_gain_db": rel_gain_db,
        "rel_gain_raw_db": s_db_raw_shift,
    }
    make_plot(data, fit, t_start, tca_idx, peak_idx, site_name=SITE_NAME, out_png=out_png, freq_hz=CENTER_FREQ_HZ)

    # Print Summary Metrics
    print("\n=== Key Pass Points ===")
    print(f"Pass start  (t=0s)     : Az={az[0]:.1f}°, El={el[0]:.1f}°, R={rng[0]:.1f} km, SNR={snr_db[0]:+.2f} dB, RelGain={rel_gain_db[0]:+.2f} dB")
    print(f"Peak SNR    (t={peak_idx}s)   : Az={az[peak_idx]:.1f}°, El={el[peak_idx]:.1f}°, R={rng[peak_idx]:.1f} km, SNR={snr_db[peak_idx]:+.2f} dB, RelGain={rel_gain_db[peak_idx]:+.2f} dB")
    print(f"Peak Gain   (t={peak_rg_idx}s)   : Az={az[peak_rg_idx]:.1f}°, El={el[peak_rg_idx]:.1f}°, R={rng[peak_rg_idx]:.1f} km, SNR={snr_db[peak_rg_idx]:+.2f} dB, RelGain={rel_gain_db[peak_rg_idx]:+.2f} dB")
    print(f"TCA         (t={tca_idx}s)   : Az={az[tca_idx]:.1f}°, El={el[tca_idx]:.1f}°, R={rng[tca_idx]:.1f} km, SNR={snr_db[tca_idx]:+.2f} dB, RelGain={rel_gain_db[tca_idx]:+.2f} dB")
    print(f"Pass end    (t={n_sec-1}s)   : Az={az[-1]:.1f}°, El={el[-1]:.1f}°, R={rng[-1]:.1f} km, SNR={snr_db[-1]:+.2f} dB, RelGain={rel_gain_db[-1]:+.2f} dB")

    print("\n=== Noise Floor Stability ===")
    print(f"t=0..90s median    : {np.median(noise_db[:91]):.2f} dB (min={np.min(noise_db[:91]):.2f}, max={np.max(noise_db[:91]):.2f})")
    print(f"t=105..586s median : {np.median(noise_db[105:]):.2f} dB (std={np.std(noise_db[105:]):.2f})")

    print("\n=== Early Pass Cross-Check (SNR+FSPL vs Raw Excess S+FSPL) ===")
    for t_chk in [0, 15, 30, 45, 60, 75, 90, 105, 120]:
        print(f"  t={t_chk:3d}s (El={el[t_chk]:4.1f}°, Az={az[t_chk]:5.1f}°): RelGain_SNR={rel_gain_db[t_chk]:+5.2f} dB | RawExcess={s_db_raw_shift[t_chk]:+5.2f} dB | NoiseΔ={noise_db[t_chk]-np.median(noise_db[105:]):+4.2f} dB")

    print("\n=== Matched-Elevation Comparison (Ascending vs Descending) ===")
    print("  El   | Asc t(s)  Az°    RelGain | Desc t(s)  Az°    RelGain | Desc - Asc")
    asc_idx = np.arange(tca_idx + 1)
    desc_idx = np.arange(tca_idx, n_sec)
    for target_el in [38.0, 34.0, 30.0, 26.0, 22.0]:
        ia = int(asc_idx[np.argmin(np.abs(el[asc_idx] - target_el))])
        id_ = int(desc_idx[np.argmin(np.abs(el[desc_idx] - target_el))])
        ga = float(np.median(rel_gain_db[max(0, ia - 2) : min(n_sec, ia + 3)]))
        gd = float(np.median(rel_gain_db[max(0, id_ - 2) : min(n_sec, id_ + 3)]))
        print(f"  {target_el:4.1f}° |  {ia:3d}s   {az[ia]:5.1f}°   {ga:+6.2f} dB |   {id_:3d}s   {az[id_]:5.1f}°   {gd:+6.2f} dB | {gd - ga:+6.2f} dB")

    print(f"\nSaved CSV : {out_csv} ({n_sec} rows)")
    print(f"Saved PNG : {out_png} ({os.path.getsize(out_png):,} bytes)")


if __name__ == "__main__":
    main()
