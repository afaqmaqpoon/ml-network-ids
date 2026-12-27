"""Optional local live-capture CLI bridge for AegisFlow.

Note: This is a network-flow sensor helper only (NOT host/EDR malware detection).
For live interface capture on Windows, install Wireshark (with Npcap + tshark on PATH)
and run from an Administrator PowerShell while `uvicorn src.api:app` is running.
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from src.pcap_demo import flows_to_dataframe, parse_pcap_flows

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "models" / "feature_columns.json"


def send_flows_from_pcap(pcap_path: Path, api_url: str, feature_cols: list[str]) -> None:
    flows = parse_pcap_flows(pcap_path)
    if not flows:
        print("No IPv4 TCP/UDP flows captured in this window.")
        return

    df, meta = flows_to_dataframe(flows, feature_cols)
    with httpx.Client(timeout=15.0) as client:
        for i, row in df.iterrows():
            payload = {"features": {c: float(row[c]) for c in feature_cols}}
            resp = client.post(f"{api_url.rstrip('/')}/predict", json=payload)
            if resp.status_code != 200:
                print(f"  [ERROR] {meta[i]} -> HTTP {resp.status_code}")
                continue
            data = resp.json()
            flag = data["prediction"]
            conf = data["confidence"] * 100.0
            reasons = ", ".join(
                f"{r['feature']}({r['shap_value']:+.2f})" for r in data.get("top_reasons", [])
            )
            print(f"  [{flag:6s} {conf:6.2f}%] {meta[i]} | {reasons}")


def main():
    import json

    parser = argparse.ArgumentParser(description="AegisFlow local live-capture / pcap CLI bridge")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Running AegisFlow API base URL")
    parser.add_argument("--pcap", type=Path, help="Replay an existing .pcap file through POST /predict")
    parser.add_argument("--interface", help="Live network interface name/index for tshark (requires Npcap)")
    parser.add_argument("--duration", type=int, default=10, help="Capture window in seconds for live mode")
    args = parser.parse_args()

    feature_cols = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    if args.pcap:
        print(f"Replaying {args.pcap} -> {args.api}/predict ...")
        send_flows_from_pcap(args.pcap, args.api, feature_cols)
        return

    if not shutil.which("tshark"):
        print("tshark not found on PATH. Install Wireshark (with Npcap) for live capture, or pass --pcap data/sample_traffic.pcap.")
        return

    if not args.interface:
        print("Available interfaces (run with --interface <name_or_number>):")
        subprocess.run(["tshark", "-D"], check=False)
        return

    with tempfile.TemporaryDirectory() as tmp:
        cap_file = Path(tmp) / "live_window.pcap"
        print(f"Capturing {args.duration}s on interface '{args.interface}'...")
        subprocess.run(
            ["tshark", "-i", args.interface, "-a", f"duration:{args.duration}", "-F", "pcap", "-w", str(cap_file)],
            check=True,
        )
        send_flows_from_pcap(cap_file, args.api, feature_cols)


if __name__ == "__main__":
    main()