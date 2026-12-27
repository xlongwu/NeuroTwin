"""Editable NeuroTwin module topology. Export with Inkscape and Liberation Serif."""
from pathlib import Path
from subprocess import run, check_output
from html import escape

ink = "#142939"
accent = "#29669f"
blue = "#dcecf8"
peach = "#f9e0cf"
gold = "#fbe9c9"
sage = "#e0efe5"
yellow = "#f7f7dc"
gray = "#f1f2f3"
white = "#ffffff"
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="120mm" viewBox="0 0 1530 1020" font-family="Liberation Serif" fill="#101820">'
]
add = out.append


def label(x, y, s, size=20, weight=600, color="#101820", anchor="middle"):
    add(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def box(x, y, w, h, fill=white, r=7, stroke=ink, width=1.8, dash="none"):
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
    )


def module(x, y, w, h, s, fill=blue, size=20):
    box(x - w / 2, y - h / 2, w, h, fill)
    lines = s.split("|")
    for i, t in enumerate(lines):
        label(x, y + size * 0.33 + (i - (len(lines) - 1) / 2) * 21, t, size)


def panel(x, w, s):
    box(x, 10, w, 1000, white, 28, ink, 2.4)
    label(x + 20, 46, s, 26, 700, accent, "start")


def group(x, y, w, h):
    box(x, y, w, h, "none", 18, ink, 1.6, "8 5 2 5")


def line(d, dashed=False):
    dash = "6 5" if dashed else "none"
    add(
        f'<path d="M{d}" fill="none" stroke="{ink}" stroke-width="2" stroke-linejoin="round" stroke-dasharray="{dash}"/>'
    )


def arrow(d, x, y, rotation=0, dashed=False):
    line(d, dashed)
    add(
        f'<path transform="translate({x} {y}) rotate({rotation})" d="M0 0L-10 -4.5V4.5Z" fill="{ink}"/>'
    )


def up(x, start, end, dashed=False):
    arrow(f"{x} {start}V{end}", x, end, -90, dashed)


def side(x, end, y, dashed=False):
    arrow(f"{x} {y}H{end}", end, y, 0 if end > x else 180, dashed)


def node(x, y, s="+"):
    add(
        f'<circle cx="{x}" cy="{y}" r="12" fill="white" stroke="{ink}" stroke-width="2"/>'
    )
    label(x, y + 7, s, 23, 400)


def tap(x, y):
    add(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{ink}"/>')


box(0, 0, 1530, 1020, white, 0, "none")
add('<g id="overall-architecture">')
panel(10, 635, "A. Overall Architecture")
label(330, 991, "BOLD history   ·   64 TR × 116 ROIs", 22)
up(330, 969, 949)
module(330, 930, 210, 38, "History RevIN", gold)
group(31, 662, 592, 223)
label(166, 868, "History encoder", 19, 600, accent, "start")
arrow("330 911V899H135V836", 135, 836, -90)
arrow("330 899H510V836", 510, 836, -90)
up(330, 899, 836)
tap(330, 899)
module(135, 814, 155, 44, "Signed FC", blue)
module(135, 718, 155, 55, "Soft graph|prior", blue)
up(135, 792, 746)
module(330, 814, 164, 44, "Patch embedding", blue, 19)
module(330, 718, 164, 55, "TFM block × 4", yellow)
up(330, 792, 746)
side(213, 248, 718)
module(510, 814, 164, 44, "Dilated CNN", blue)
module(510, 718, 164, 55, "Wavelet bank|13 modes", peach)
up(510, 792, 746)
arrow("592 899H607V718H592", 592, 718, 180)
line("510 899H592")
tap(510, 899)

# Signed connectivity and the learned prior are reused by the loop.
arrow("58 718H43V425H190", 190, 425)
label(56, 412, "Graph bias", 18, 400, ink, "start")
module(137, 598, 145, 48, "Clinical|encoder", gray)
label(136, 645, "Covariates", 18, 400)
up(137, 629, 622)
module(505, 608, 185, 46, "Dynamic adapter", blue)
up(505, 690, 631)
label(490, 651, "State + phase", 17, 400, ink, "end")
module(505, 536, 185, 48, "Query + FiLM", gold)
up(505, 585, 560)
module(308, 536, 164, 54, "Cross-attention|prelude", yellow)
side(412, 390, 536)
arrow("330 690V563", 330, 563, -90)
label(320, 630, "Context", 18, 400, ink, "end")
arrow("412 608H370V563", 370, 563, -90)
label(391, 585, "K,V", 16, 400)
arrow("137 574V489H505V512", 505, 512, 90, True)
module(308, 425, 236, 54, "Spatiotemporal loop|3 steps  (B)", yellow)
add('<path d="M308 480V498" stroke="white" stroke-width="8"/>')
up(308, 509, 452)
arrow("137 489V444H190", 190, 444, 0, True)
tap(137, 489)
module(308, 356, 190, 36, "Output RMSNorm", gold)
up(308, 398, 374)
label(468, 362, "116 × 32 × 256", 18, 400)
# Separate the mean and distribution paths at the last normalized state.
arrow("308 338V319H162V295", 162, 295, -90)
arrow("308 319H463V295", 463, 295, -90)
tap(308, 319)
module(162, 266, 220, 58, "Covariance head|Spatial + temporal", sage)
module(463, 266, 236, 58, "Predictive Mean Head|Fusion + inverse RevIN", peach, 19)
arrow("592 695H617V266H581", 581, 266, 180)
module(312, 156, 208, 52, "Joint Sampling (C)", sage)
arrow("220 237V207H256V182", 256, 182, -90)
arrow("463 237V207H367V182", 367, 182, -90)
up(312, 130, 98)
label(313, 84, "Joint samples", 21)
up(515, 237, 99)
label(516, 84, "Forecast mean", 21)
group(28, 68, 162, 123)
label(109, 92, "Training only", 18, 600, accent)
module(109, 133, 145, 51, "Pairwise|Log Score", gray, 19)
label(114, 180, "+ targets", 17, 400)
up(65, 237, 159, True)
arrow("390 237V222H166V159", 166, 159, -90, True)
add('<path d="M220 215V229" stroke="white" stroke-width="7"/>')
line("220 215V229")

add('</g><g id="loop-core">')
panel(658, 384, "B. Spatiotemporal Loop")
label(850, 982, "Loop state", 20)
up(850, 959, 914)
node(850, 902)
module(742, 902, 138, 46, "Gated anchor", blue, 18)
label(742, 966, "Prelude", 17, 400)
up(742, 948, 925)
side(811, 838, 902)
module(963, 902, 124, 46, "Step|embedding", gray, 18)
side(901, 862, 902)
module(850, 831, 160, 40, "Step FiLM", gold)
up(850, 890, 851)
label(1018, 837, "Clinical", 17, 400, ink, "end")
side(958, 930, 831, True)
group(677, 125, 346, 664)
label(754, 153, "Shared attn.", 18, 600, accent)
label(936, 153, "and FFN × 3", 18, 600, accent)
# Each residual bypass starts before the corresponding step-specific RMSNorm.
for top, name, fill in [
    (594, "Causal time attention", yellow),
    (386, "Graph-guided ROI|attention", yellow),
    (178, "Feed-forward network", blue),
]:
    bottom = top + 162
    module(850, bottom, 168, 34, "RMSNorm", gold, 19)
    module(850, top + 91, 229, 56, name, fill, 19)
    up(850, bottom - 17, top + 119)
    module(850, top + 36, 152, 30, "Residual scale", gray, 17)
    up(850, top + 63, top + 51)
    node(850, top)
    up(850, top + 21, top + 12)
    arrow(f"850 {bottom+25}H1002V{top}H862", 862, top, 180)
    tap(850, bottom + 25)
up(850, 811, 773)
up(850, 582, 565)
up(850, 374, 357)
up(850, 166, 99)
label(850, 84, "Updated state", 21)
arrow("687 477H735", 735, 477)
label(706, 461, "Graph", 17, 400)
add('</g><g id="probability">')
panel(1055, 465, "C. Joint Sampling")
label(1287, 984, "Future features + RevIN scales", 21)
arrow("1287 961V945H1168V922", 1168, 922, -90)
arrow("1287 945H1404V922", 1404, 922, -90)
module(1168, 892, 182, 60, "Low-rank|projection", sage)
module(1404, 892, 182, 60, "Diagonal scale|projection", peach)
group(1071, 326, 207, 475)
group(1295, 326, 208, 475)
module(1174, 358, 168, 36, "Real component", sage, 18)
module(1399, 358, 168, 36, "Real component", peach, 18)
label(1174, 775, "Pooled features", 18)
label(1174, 751, "Clinical + spectrum", 18)
module(1174, 686, 174, 56, "Conditional|parameter head", sage, 19)
up(1174, 735, 714)
module(1155, 574, 148, 78, "Damping|calibration|Inference only", sage, 18)
up(1155, 658, 613)
up(1250, 658, 476)
add('<g transform="translate(1267 570) rotate(-90)">')
label(0, 0, "Frequency", 16, 400)
add("</g>")

module(1174, 441, 174, 70, "Complex AR(1)|8 shared factors", sage, 19)
up(1155, 535, 476)
label(1399, 769, "ROI parameters", 19, 600, accent)
module(1399, 441, 176, 70, "Complex AR(1)|116 local factors", peach, 19)
module(1399, 690, 178, 52, "Learned frequency", peach, 18)
module(1386, 575, 156, 52, "Learned damping", peach, 18)
arrow("1399 664V633H1482V505H1438V476", 1438, 476, -90)
up(1360, 549, 476)
node(1174, 267, "×")
node(1399, 267, "⊙")
up(1174, 406, 376)
up(1174, 340, 279)
up(1399, 406, 376)
up(1399, 340, 279)
arrow("1090 862H1064V267H1162", 1162, 267)
arrow("1482 862H1511V267H1411", 1411, 267, 180)
label(1174, 831, "116 × 8 loadings", 18, 400)
label(1399, 831, "116 scales", 18, 400)
node(1287, 197)
arrow("1174 255V197H1275", 1275, 197)
arrow("1399 255V197H1299", 1299, 197, 180)
node(1287, 133)
up(1287, 185, 145)
label(1227, 140, "Predictive mean", 19, 600, ink, "end")
side(1237, 1275, 133)
up(1287, 121, 93)
label(1287, 80, "Samples   ·   32 TR × 116 ROIs", 21)
add("</g></svg>")
if __name__ == "__main__":
    target = Path(__file__).with_name("NeuroTwin模型结构图.svg")
    target.write_text("\n".join(out), encoding="utf-8")
    old = b"Inkscape 0." in check_output(["inkscape", "--version"])
    for ext in ["pdf", "png"]:
        option = "--export-" + (ext if old else "filename")
        run(
            [
                "inkscape",
                str(target),
                "--export-dpi=500",
                f'{option}={target.with_suffix("."+ext)}',
            ],
            check=True,
        )
