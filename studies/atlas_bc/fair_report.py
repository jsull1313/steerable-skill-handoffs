"""Render the final paired RMS table and all fitted maps as a local HTML report."""

import argparse
import base64
import io
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from plunger_bc.files import atomic, read
from plunger_bc.plots.colors import DIRECTION, GAP, SUCCESS


def thumbnail(field, cmap):
    # The central excluded interval is 0.64 units wide, next to the 0.63-unit bands.
    image = Image.new("RGB", (386, 256), GAP)
    for x, grid in zip((0, 258), field, strict=True):
        band = Image.fromarray(cmap(np.flipud(grid), bytes=True)[:, :, :3])
        image.paste(band, (x, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def render(root):
    rows = read(root / "summary.json")
    lookup = {(r["expert"], r["weights"]): r for r in rows}
    assert len(rows) == len(lookup) == 30
    fmt = lambda x: "—" if x is None else f"{x:.2f}"  # noqa: E731
    body = []
    for raw in rows:
        if raw["weights"] != "raw":
            continue
        expert = raw["expert"]
        two = [raw, lookup[expert, "ema"]]
        tiles = []
        for row in two:
            base = Path("evaluation") / f"expert-{expert:02d}" / row["weights"]
            with np.load(root / base / "surfaces.npz") as z:
                assert z["direction"].shape == z["clearance"].shape == (2, 256, 128)
                tiles.append(
                    {
                        key: thumbnail(z[key], SUCCESS if key == "clearance" else DIRECTION)
                        for key in ("expert", "direction", "clearance")
                    }
                )
        tag = "<small>Half of band–direction requests have support</small>" if expert == 4 else ""
        cells = [
            f'<th scope="row">{expert:02d} &nbsp;{escape(raw["name"])}{tag}</th>',
            f'<td><img src="{tiles[0]["expert"]}" alt="Source expert right probability"></td>',
        ]
        for i, row in enumerate(two):
            mode = row["weights"]
            path = f"evaluation/expert-{expert:02d}/{mode}/rollouts-and-surfaces.png"
            for key, title in (("direction", "Right given clear"), ("clearance", "Clearance")):
                cells.append(
                    f'<td><a href="{path}"><img src="{tiles[i][key]}" '
                    f'alt="{mode.upper()} {title.lower()}"></a></td>'
                )
            cells.append(
                f'<td class="number">{fmt(row["fair_rms_pp"])}'
                f"<small>{row['clearance']:.2%} clear</small></td>"
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    text = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Continuous 50/50 behavior cloning</title>
<style>
*{box-sizing:border-box}body{font:15px/1.4 Inter,Arial,sans-serif;color:#202934;background:#fff;margin:2rem auto;padding:0 1.25rem;max-width:1490px}
h1{font-size:2rem;margin-bottom:.3rem}p{max-width:90ch}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:840px}
th,td{padding:.45rem .38rem;text-align:center;border-bottom:1px solid #e0e4e9}
thead th{background:#f4f6f8;font-size:.85rem}tbody th{text-align:left;max-width:135px}
small{display:block;font-weight:normal;font-size:.76rem;color:#475366}.number{font-variant-numeric:tabular-nums;font-size:1.08rem}
img{display:block;width:100%;max-width:140px;min-width:65px;height:auto;margin:auto}td:has(img){width:12%}
.scale{display:inline-block;width:65px;height:10px;margin:0 4px}.direction{background:linear-gradient(90deg,#285b97,#f7f5ed,#b33c39)}
.clear{background:linear-gradient(90deg,#56162d,#ac3434,#fffaf0)}.legend{color:#475366;font-size:.87rem}.note{font-size:.88rem}
</style><h1>Learning 50/50 at each starting layout</h1>
<p>Width 128 · 200,000 optimizer updates · one fit per expert · EMA half-life of 1,000 updates</p>
<p>The fitted maps use 131,072 uniform starts. RMS measures the error in rightward probability among successful clears against 50% at each start.
It is expressed in percentage points, with lower values closer to the target. RMS and the clearance percentages come from a separate panel of 512 uniform starts with 256 rollouts each.</p>
<p class="legend">Direction &nbsp; All left <span class="scale direction"></span> All right &nbsp; · &nbsp;
Clearance &nbsp; 0% <span class="scale clear"></span> 100% &nbsp; · &nbsp; Gray marks excluded starts. Blue-block position runs horizontally and claw position vertically.</p>
<div class="table"><table><thead><tr><th rowspan="2">Training bank</th><th rowspan="2">Expert direction</th>
<th colspan="3">Final raw weights</th><th colspan="3">Final EMA weights</th></tr><tr>
<th>Right given clear</th><th>Clearance</th><th>RMS (pp)</th><th>Right given clear</th><th>Clearance</th><th>RMS (pp)</th></tr></thead><tbody>"""
    text += (
        "\n".join(body)
        + """</tbody></table></div>
<p class="note">Select a learned map to see its raw rollout scatterplot and full fitted surfaces. Each map fits the two valid bands separately, with smoothing chosen by validation Brier score.
RMS subtracts the estimated binomial sampling variance before taking the square root. A negative corrected squared error is reported as zero. The companion <a href="summary.json">data table</a> retains the signed squared errors, eligible layout counts, clearance, and four-candidate availability.</p></html>"""
    )
    atomic(root / "fair-comparison.html", lambda f: f.write(text.encode()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
