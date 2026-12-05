"""Make a one-file folder for hosting the auction war-room page.

Copies results/war_room/war_room.html to deploy/war_room/index.html and adds a
data-credit footer. Run it again after rebuilding the page:

    python scripts/make_war_room_deploy.py

Then upload the deploy/war_room folder (it holds index.html only).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "results" / "war_room" / "war_room.html"
OUT_DIR = HERE / "deploy" / "war_room"

CREDIT = (
    '<footer id="data-credit" style="padding:0 24px 28px;color:var(--text-2);font-size:12px">'
    "Ball-by-ball data from Cricsheet (cricsheet.org), used under the Open Data Commons "
    "Attribution licence. Demo for the capstone project &ldquo;CPU and GPU Optimisation of "
    "Matrix Multiplication using OpenMP and CUDA&rdquo;. Results are precomputed; the lists "
    "are a scouting shortlist, not a valuation."
    "</footer>\n"
)


def main() -> None:
    html = SRC.read_text(encoding="utf-8")
    if 'id="data-credit"' not in html:
        cut = html.rfind("</body>")
        if cut < 0:
            raise SystemExit("no </body> tag found in " + str(SRC))
        html = html[:cut] + CREDIT + html[cut:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
