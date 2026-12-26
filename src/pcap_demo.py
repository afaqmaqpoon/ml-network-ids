import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_PCAP = DATA_DIR / "sample_traffic.pcap"

PCAP_GLOBAL_HDR = "<IHHiIII"
PCAP_PKT_HDR = "<IIII"


def _eth_ipv4_tcp_packet(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    flags: int,
    payload_len: int,
    window: int = 8192,
) -> bytes:
    eth = b"\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb\x08\x00"
    tcp_hdr = struct.pack(
        "!HHIIBBHHH",
        src_port,
        dst_port,
        1000,
        2000,
        (5 << 4),
        flags,
        window,
        0,
        0,
    )
    payload = b"A" * payload_len
    total_len = 20 + len(tcp_hdr) + len(payload)
    src_b = bytes(int(x) for x in src_ip.split("."))
    dst_b = bytes(int(x) for x in dst_ip.split("."))
    ip_hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 0, 0, 64, 6, 0, src_b, dst_b)
    return eth + ip_hdr + tcp_hdr + payload


def generate_sample_pcap(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packets: list[tuple[float, bytes]] = []
    t = 1700000000.0

    # Flow 1: Normal HTTPS web session
    for i in range(6):
        packets.append((t + i * 0.08, _eth_ipv4_tcp_packet("192.168.1.10", "93.184.216.34", 51500, 443, 0x18 if i > 0 else 0x02, 120 if i > 0 else 0, 64240)))
        packets.append((t + i * 0.08 + 0.02, _eth_ipv4_tcp_packet("93.184.216.34", "192.168.1.10", 443, 51500, 0x18 if i > 0 else 0x12, 480 if i > 0 else 0, 29200)))

    # Flow 2: High-rate HTTP flood-like burst (DoS-shaped)
    t2 = t + 2.0
    for i in range(40):
        packets.append((t2 + i * 0.0008, _eth_ipv4_tcp_packet("10.0.0.55", "192.168.1.20", 40001, 80, 0x18 if i > 0 else 0x02, 340, 256)))
        if i % 4 == 0:
            packets.append((t2 + i * 0.0008 + 0.0003, _eth_ipv4_tcp_packet("192.168.1.20", "10.0.0.55", 80, 40001, 0x12, 1460, 0)))

    # Flow 3: Small SYN probe packets (scan-shaped)
    t3 = t + 5.0
    for i, dport in enumerate([22, 23, 80, 445, 3389]):
        packets.append((t3 + i * 0.01, _eth_ipv4_tcp_packet("10.0.0.99", "192.168.1.20", 55000 + i, dport, 0x02, 0, 1024)))
        packets.append((t3 + i * 0.01 + 0.001, _eth_ipv4_tcp_packet("192.168.1.20", "10.0.0.99", dport, 55000 + i, 0x14, 0, 0)))

    packets.sort(key=lambda item: item[0])
    with open(out_path, "wb") as f:
        f.write(struct.pack(PCAP_GLOBAL_HDR, 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, pkt in packets:
            sec = int(ts)
            usec = int((ts - sec) * 1_000_000)
            f.write(struct.pack(PCAP_PKT_HDR, sec, usec, len(pkt), len(pkt)))
            f.write(pkt)


def parse_pcap_flows(pcap_path: Path) -> list[dict]:
    with open(pcap_path, "rb") as f:
        ghdr = f.read(24)
        if len(ghdr) < 24:
            raise ValueError("Invalid pcap header")
        magic = struct.unpack("<I", ghdr[:4])[0]
        endian = "<" if magic in (0xA1B2C3D4, 0xA1B23C4D) else ">"
        pkt_fmt = f"{endian}IIII"
        is_nano = magic in (0xA1B23C4D, 0x4D3CB2A1)

        flows: dict[tuple, dict] = {}
        while True:
            phdr = f.read(16)
            if len(phdr) < 16:
                break
            ts_sec, ts_sub, incl_len, _ = struct.unpack(pkt_fmt, phdr)
            raw = f.read(incl_len)
            if len(raw) < 34:
                continue

            eth_type = struct.unpack("!H", raw[12:14])[0]
            if eth_type != 0x0800:
                continue

            ip_start = 14
            ihl = (raw[ip_start] & 0x0F) * 4
            proto = raw[ip_start + 9]
            if proto not in (6, 17) or len(raw) < ip_start + ihl + 8:
                continue

            src_ip = ".".join(str(b) for b in raw[ip_start + 12 : ip_start + 16])
            dst_ip = ".".join(str(b) for b in raw[ip_start + 16 : ip_start + 20])
            l4_start = ip_start + ihl
            src_port, dst_port = struct.unpack("!HH", raw[l4_start : l4_start + 4])

            ts = ts_sec + (ts_sub / 1e9 if is_nano else ts_sub / 1e6)
            if proto == 6 and len(raw) >= l4_start + 20:
                data_off = ((raw[l4_start + 12] >> 4) & 0x0F) * 4
                flags = raw[l4_start + 13]
                window = struct.unpack("!H", raw[l4_start + 14 : l4_start + 16])[0]
                hdr_len = data_off
            else:
                flags = 0
                window = 0
                hdr_len = 8

            payload_len = max(0, len(raw) - (l4_start + hdr_len))
            fwd_key = (src_ip, dst_ip, src_port, dst_port, proto)
            bwd_key = (dst_ip, src_ip, dst_port, src_port, proto)

            if fwd_key in flows:
                rec = flows[fwd_key]
                direction = "fwd"
            elif bwd_key in flows:
                rec = flows[bwd_key]
                direction = "bwd"
            else:
                rec = {
                    "key": fwd_key,
                    "times": [],
                    "fwd_times": [],
                    "bwd_times": [],
                    "fwd_lens": [],
                    "bwd_lens": [],
                    "all_lens": [],
                    "fwd_hdr": 0,
                    "bwd_hdr": 0,
                    "flags": defaultdict(int),
                    "init_win_fwd": window,
                    "init_win_bwd": -1,
                }
                flows[fwd_key] = rec
                direction = "fwd"

            rec["times"].append(ts)
            rec["all_lens"].append(payload_len)
            if direction == "fwd":
                rec["fwd_times"].append(ts)
                rec["fwd_lens"].append(payload_len)
                rec["fwd_hdr"] += hdr_len
            else:
                rec["bwd_times"].append(ts)
                rec["bwd_lens"].append(payload_len)
                rec["bwd_hdr"] += hdr_len
                if rec["init_win_bwd"] == -1:
                    rec["init_win_bwd"] = window

            if proto == 6:
                if flags & 0x01:
                    rec["flags"]["FIN"] += 1
                if flags & 0x02:
                    rec["flags"]["SYN"] += 1
                if flags & 0x04:
                    rec["flags"]["RST"] += 1
                if flags & 0x08:
                    rec["flags"]["PSH"] += 1
                if flags & 0x10:
                    rec["flags"]["ACK"] += 1
                if flags & 0x20:
                    rec["flags"]["URG"] += 1

    return list(flows.values())


def _stats(vals: list[float]) -> tuple[float, float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(vals, dtype=float)
    return float(arr.max()), float(arr.min()), float(arr.mean()), float(arr.std(ddof=0))


def _iats(times: list[float]) -> list[float]:
    if len(times) < 2:
        return []
    return [(times[i] - times[i - 1]) * 1e6 for i in range(1, len(times))]


def flows_to_dataframe(flows: list[dict], feature_cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    meta = []
    for rec in flows:
        src_ip, dst_ip, src_port, dst_port, proto = rec["key"]
        dur_us = max((max(rec["times"]) - min(rec["times"])) * 1e6, 1.0)
        dur_s = dur_us / 1e6
        fwd_max, fwd_min, fwd_mean, fwd_std = _stats(rec["fwd_lens"])
        bwd_max, bwd_min, bwd_mean, bwd_std = _stats(rec["bwd_lens"])
        all_max, all_min, all_mean, all_std = _stats(rec["all_lens"])

        f_iat_max, f_iat_min, f_iat_mean, f_iat_std = _stats(_iats(rec["fwd_times"]))
        b_iat_max, b_iat_min, b_iat_mean, b_iat_std = _stats(_iats(rec["bwd_times"]))
        a_iat_max, a_iat_min, a_iat_mean, a_iat_std = _stats(_iats(rec["times"]))

        tot_fwd_bytes = float(sum(rec["fwd_lens"]))
        tot_bwd_bytes = float(sum(rec["bwd_lens"]))
        tot_pkts = len(rec["all_lens"])

        feat = {c: 0.0 for c in feature_cols}
        mapping = {
            "Destination Port": float(dst_port),
            "Flow Duration": dur_us,
            "Total Fwd Packets": float(len(rec["fwd_lens"])),
            "Total Backward Packets": float(len(rec["bwd_lens"])),
            "Total Length of Fwd Packets": tot_fwd_bytes,
            "Total Length of Bwd Packets": tot_bwd_bytes,
            "Fwd Packet Length Max": fwd_max,
            "Fwd Packet Length Min": fwd_min,
            "Fwd Packet Length Mean": fwd_mean,
            "Fwd Packet Length Std": fwd_std,
            "Bwd Packet Length Max": bwd_max,
            "Bwd Packet Length Min": bwd_min,
            "Bwd Packet Length Mean": bwd_mean,
            "Bwd Packet Length Std": bwd_std,
            "Flow Bytes/s": (tot_fwd_bytes + tot_bwd_bytes) / dur_s,
            "Flow Packets/s": tot_pkts / dur_s,
            "Flow IAT Mean": a_iat_mean,
            "Flow IAT Std": a_iat_std,
            "Flow IAT Max": a_iat_max,
            "Flow IAT Min": a_iat_min,
            "Fwd IAT Total": float(sum(_iats(rec["fwd_times"]))),
            "Fwd IAT Mean": f_iat_mean,
            "Fwd IAT Std": f_iat_std,
            "Fwd IAT Max": f_iat_max,
            "Fwd IAT Min": f_iat_min,
            "Bwd IAT Total": float(sum(_iats(rec["bwd_times"]))),
            "Bwd IAT Mean": b_iat_mean,
            "Bwd IAT Std": b_iat_std,
            "Bwd IAT Max": b_iat_max,
            "Bwd IAT Min": b_iat_min,
            "Fwd Header Length": float(rec["fwd_hdr"]),
            "Fwd Header Length.1": float(rec["fwd_hdr"]),
            "Bwd Header Length": float(rec["bwd_hdr"]),
            "Fwd Packets/s": len(rec["fwd_lens"]) / dur_s,
            "Bwd Packets/s": len(rec["bwd_lens"]) / dur_s,
            "Min Packet Length": all_min,
            "Max Packet Length": all_max,
            "Packet Length Mean": all_mean,
            "Packet Length Std": all_std,
            "Packet Length Variance": all_std ** 2,
            "FIN Flag Count": float(rec["flags"]["FIN"]),
            "SYN Flag Count": float(rec["flags"]["SYN"]),
            "RST Flag Count": float(rec["flags"]["RST"]),
            "PSH Flag Count": float(rec["flags"]["PSH"]),
            "ACK Flag Count": float(rec["flags"]["ACK"]),
            "URG Flag Count": float(rec["flags"]["URG"]),
            "Average Packet Size": all_mean,
            "Avg Fwd Segment Size": fwd_mean,
            "Avg Bwd Segment Size": bwd_mean,
            "Init_Win_bytes_forward": float(rec["init_win_fwd"]),
            "Init_Win_bytes_backward": float(rec["init_win_bwd"]),
        }
        for k, v in mapping.items():
            if k in feat:
                feat[k] = v

        rows.append(feat)
        meta.append(f"{src_ip}:{src_port} -> {dst_ip}:{dst_port} ({'TCP' if proto == 6 else 'UDP'})")

    df = pd.DataFrame(rows, columns=feature_cols).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, meta


def main():
    if len(sys.argv) > 1:
        pcap_path = Path(sys.argv[1])
    else:
        pcap_path = DEFAULT_PCAP
        generate_sample_pcap(pcap_path)
        print(f"Generated synthetic sample capture: {pcap_path}")

    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / "best_binary_model.joblib")

    flows = parse_pcap_flows(pcap_path)
    if not flows:
        print("No IPv4 TCP/UDP flows found in capture.")
        return

    X, meta = flows_to_dataframe(flows, feature_cols)
    preds = model.predict(X)
    probs = model.predict_proba(X).max(axis=1)

    out_rows = []
    for i, (m, p, c) in enumerate(zip(meta, preds, probs)):
        out_rows.append(
            {
                "flow_id": i,
                "flow": m,
                "packets": int(X.iloc[i]["Total Fwd Packets"] + X.iloc[i]["Total Backward Packets"]),
                "duration_ms": round(float(X.iloc[i]["Flow Duration"]) / 1000.0, 2),
                "prediction": "ATTACK" if int(p) == 1 else "BENIGN",
                "confidence": round(float(c), 4),
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_csv = RESULTS_DIR / "pcap_demo_predictions.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"\nParsed {len(out_df)} flows from {pcap_path}:")
    print(out_df.to_string(index=False))
    print(f"\nSaved predictions: {out_csv}")
    print(
        "Note: Lightweight single-pass pcap parser populates core CICIDS2017 flow features; "
        "unparsed subflow/bulk/active-idle fields default to 0.0 (end-to-end demo only, not a full CICFlowMeter replacement)."
    )


if __name__ == "__main__":
    main()