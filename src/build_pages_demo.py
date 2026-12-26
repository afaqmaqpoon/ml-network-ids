import json
import shutil
from pathlib import Path

import pandas as pd
from src.api import ASSETS_DIR, SAMPLE_CSV, STATIC_DIR, find_logo_url, score_dataframe

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
DOCS_ASSETS = DOCS_DIR / "assets"
DOCS_ASSETS.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(SAMPLE_CSV, low_memory=False)
    sample_data = score_dataframe(df)
    logo_rel = ""
    src_logo_url = find_logo_url()
    if src_logo_url:
        logo_name = Path(src_logo_url).name
        shutil.copy2(ASSETS_DIR / logo_name, DOCS_ASSETS / logo_name)
        logo_rel = f"./assets/{logo_name}"

    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    payload_js = json.dumps(sample_data)

    inject = f"""<script>
window.AEGIS_STATIC_SAMPLE = {payload_js};
window.AEGIS_STATIC_LOGO = "{logo_rel}";
</script>
"""
    html = html.replace("</head>", inject + "</head>")

    old_health = """    async function loadHealth() {
      try {
        const h = await (await fetch('/health')).json();
        document.getElementById('engineStatus').textContent =
          h.model_loaded ? `ONLINE // ${h.feature_count} FEAT` : 'MODEL MISSING';
        if (h.logo_url) {
          const img = document.getElementById('brandLogo');
          img.src = h.logo_url;
          document.getElementById('logoWrap').style.display = 'block';
        }
      } catch {}
    }"""
    new_health = """    async function loadHealth() {
      document.getElementById('engineStatus').textContent = 'LIVE DEMO // 68 FEAT';
      if (window.AEGIS_STATIC_LOGO) {
        const img = document.getElementById('brandLogo');
        img.src = window.AEGIS_STATIC_LOGO;
        document.getElementById('logoWrap').style.display = 'block';
      }
      displayResults(window.AEGIS_STATIC_SAMPLE, 'data/sample_flows.csv (pre-scored static demo)');
    }"""
    html = html.replace(old_health, new_health)

    old_sample = "const res = await fetch('/predict-sample');\n      const data = await res.json();"
    new_sample = "const data = window.AEGIS_STATIC_SAMPLE; const res = { ok: true };"
    html = html.replace(old_sample, new_sample)

    html = html.replace(
        "Scan CSV",
        "Scan CSV (Local Docker)",
    )
    html = html.replace(
        "document.getElementById('statusMsg').textContent = 'Scoring flows and computing TreeSHAP...';",
        "document.getElementById('statusMsg').textContent = 'Custom CSV upload requires local Docker/FastAPI. Showing pre-scored sample scan.'; displayResults(window.AEGIS_STATIC_SAMPLE, 'data/sample_flows.csv (static demo)'); return;",
    )
    html = html.replace(
        "async function exportXLSX() {",
        "async function exportXLSX() { document.getElementById('statusMsg').textContent = 'Styled Excel export requires local Docker/FastAPI.'; return; ",
    )

    out_path = DOCS_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Built static GitHub Pages demo: {out_path}")


if __name__ == "__main__":
    main()