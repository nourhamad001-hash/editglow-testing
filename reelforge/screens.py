"""Audit and finance screens drawn in code, for b-roll that an auditor would trust.

Each screen is a short animated clip (rows appearing, a highlighter, tick marks,
a stamp, a slow push-in) built from working-paper conventions: a W/P reference,
the period, totals that foot, tick marks with a legend, prepared/reviewed sign-off.
All numbers are generated so they agree with each other (debits = credits, the
reconciliation comes to zero, the sample is drawn from the stated population).

No AI, no network, no cost per clip: drawing takes a few seconds of server time.

Usage:
    render_clip("trial_balance", {"title": "...", "lang": "ar"}, "out.mp4", 3.2, (1080, 1920))
    still("trial_balance", {...}, t=2.0, size=(1080, 1920)) -> PIL image
"""
from __future__ import annotations

import math
import random
import subprocess
from .media import ffmpeg_cmd
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# ---------------------------------------------------------------- basics

def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


def back_out(x, k=1.7):
    x = max(0.0, min(1.0, x))
    return 1 + (k + 1) * (x - 1) ** 3 + k * (x - 1) ** 2


def prog(t, t0, dur):
    return 0.0 if dur <= 0 else max(0.0, min(1.0, (t - t0) / dur))


def is_ar(s):
    return any("؀" <= c <= "ۿ" for c in str(s))


def hexrgb(h, a=255):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def mix(c1, c2, k):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * k) for i in range(3)) + ((c1[3] if len(c1) > 3 else 255),)


@lru_cache(maxsize=64)
def _font(name, px):
    return ImageFont.truetype(str(FONT_DIR / name), px, layout_engine=ImageFont.Layout.RAQM)


WEIGHTS = {"regular": "IBMPlexSansArabic-Regular.ttf", "medium": "IBMPlexSansArabic-Medium.ttf",
           "semibold": "IBMPlexSansArabic-SemiBold.ttf", "bold": "IBMPlexSansArabic-Bold.ttf",
           "mono": "IBMPlexMono-Medium.ttf", "monobold": "IBMPlexMono-SemiBold.ttf"}

THEMES = {
    "paper": dict(bg1="#ebe7df", bg2="#d6d0c4", card="#fdfcf8", ink="#1b222c", sub="#5d6673", rule="#e4e0d6",
                  head="#f3f0e8", ok="#1f8a4c", bad="#c62f2f", hl="#ffd84d", shadow=(40, 32, 20, 70)),
    "dark": dict(bg1="#121826", bg2="#0a0e17", card="#182131", ink="#e9eef5", sub="#93a0b4", rule="#273246",
                 head="#1e2a3d", ok="#3ccf7c", bad="#ff5d5d", hl="#ffd84d", shadow=(0, 0, 0, 120)),
}


# ---------------------------------------------------------------- words for the documents

L = {
    "en": dict(tb="Trial Balance", acct="Account", dr="Debit", cr="Credit", total="Total", je="Journal Entry",
               posted="POSTED", narration="Narration", date="Date", ref="Ref", bankrec="Bank Reconciliation",
               per_bank="Balance per bank statement", dit="Add: deposits in transit", oc="Less: outstanding cheques",
               adj_bank="Adjusted bank balance", per_books="Balance per books", bank_fees="Less: bank charges not recorded",
               interest="Add: interest not recorded", adj_books="Adjusted book balance", diff="Difference",
               population="Population", sample="Sample", invoices="invoices", method="Random selection",
               exception="Exception", exceptions="exceptions", risk="Risk", control="Control", owner="Owner",
               test="Test", result="Result", effective="Effective", not_effective="Not effective",
               finding="Audit Finding", condition="Condition", criteria="Criteria", cause="Cause", effect="Effect",
               recommendation="Recommendation", rating="Rating", high="High", medium="Medium", low="Low",
               twm="Three-Way Match", po="Purchase order", grn="Goods received", inv="Invoice", qty="Qty",
               price="Unit price", amount="Amount", match="Match", mismatch="Mismatch", payments="Payment Register",
               vendor="Vendor", dup="Possible duplicate", budget="Budget", actual="Actual", variance="Variance",
               bva="Budget vs Actual", threshold="Threshold", heat="Risk Heat Map", likelihood="Likelihood",
               impact="Impact", program="Audit Program", step="Step", done="Done", prepared="Prepared by",
               reviewed="Reviewed by", legend_ok="agreed to source", legend_sum="footed", legend_x="exception",
               ask="Ask", answer="Answer", forecast="Cash Forecast", fc="Forecast", act="Actual", sod="Segregation of Duties",
               user="User", conflict="Conflict", request="Request", approve="Approve", pay="Pay", record="Record",
               kpi_unit="hours", wp="W/P", fy="FY", sheet="Analysis", formula="Formula", flagged="flagged",
               typing="AI is reviewing…", rows="rows"),
    "fr": dict(tb="Balance générale", acct="Compte", dr="Débit", cr="Crédit", total="Total", je="Écriture comptable",
               posted="COMPTABILISÉ", narration="Libellé", date="Date", ref="Réf.", bankrec="Rapprochement bancaire",
               per_bank="Solde selon relevé bancaire", dit="Plus : dépôts en transit", oc="Moins : chèques en circulation",
               adj_bank="Solde bancaire ajusté", per_books="Solde selon livres", bank_fees="Moins : frais bancaires non comptabilisés",
               interest="Plus : intérêts non comptabilisés", adj_books="Solde comptable ajusté", diff="Écart",
               population="Population", sample="Échantillon", invoices="factures", method="Sélection aléatoire",
               exception="Anomalie", exceptions="anomalies", risk="Risque", control="Contrôle", owner="Responsable",
               test="Test", result="Résultat", effective="Efficace", not_effective="Non efficace",
               finding="Constat d'audit", condition="Constat", criteria="Critère", cause="Cause", effect="Conséquence",
               recommendation="Recommandation", rating="Niveau", high="Élevé", medium="Moyen", low="Faible",
               twm="Rapprochement à trois voies", po="Bon de commande", grn="Bon de réception", inv="Facture", qty="Qté",
               price="Prix unitaire", amount="Montant", match="Conforme", mismatch="Écart", payments="Registre des paiements",
               vendor="Fournisseur", dup="Doublon possible", budget="Budget", actual="Réel", variance="Écart",
               bva="Budget vs réel", threshold="Seuil", heat="Cartographie des risques", likelihood="Probabilité",
               impact="Impact", program="Programme de travail", step="Étape", done="Fait", prepared="Préparé par",
               reviewed="Revu par", legend_ok="pointé au justificatif", legend_sum="additionné", legend_x="anomalie",
               ask="Question", answer="Réponse", forecast="Prévision de trésorerie", fc="Prévision", act="Réel",
               sod="Séparation des tâches", user="Utilisateur", conflict="Conflit", request="Demander",
               approve="Approuver", pay="Payer", record="Comptabiliser", kpi_unit="heures", wp="F/T", fy="Exercice",
               sheet="Analyse", formula="Formule", flagged="signalées", typing="L'IA analyse…", rows="lignes"),
    "ar": dict(tb="ميزان المراجعة", acct="الحساب", dr="مدين", cr="دائن", total="المجموع", je="قيد يومية",
               posted="مُرحَّل", narration="البيان", date="التاريخ", ref="المرجع", bankrec="مذكرة التسوية البنكية",
               per_bank="الرصيد حسب كشف البنك", dit="يضاف: إيداعات في الطريق", oc="يطرح: شيكات غير مقدمة للصرف",
               adj_bank="رصيد البنك المعدل", per_books="الرصيد حسب الدفاتر", bank_fees="يطرح: عمولات بنكية غير مسجلة",
               interest="يضاف: فوائد غير مسجلة", adj_books="رصيد الدفاتر المعدل", diff="الفرق",
               population="مجتمع العينة", sample="العينة", invoices="فاتورة", method="اختيار عشوائي",
               exception="استثناء", exceptions="استثناءات", risk="الخطر", control="الضابط الرقابي", owner="المسؤول",
               test="الاختبار", result="النتيجة", effective="فعّال", not_effective="غير فعّال",
               finding="ملاحظة تدقيق", condition="الوضع القائم", criteria="المعيار", cause="السبب", effect="الأثر",
               recommendation="التوصية", rating="التصنيف", high="مرتفع", medium="متوسط", low="منخفض",
               twm="المطابقة الثلاثية", po="أمر الشراء", grn="إشعار الاستلام", inv="الفاتورة", qty="الكمية",
               price="سعر الوحدة", amount="المبلغ", match="مطابق", mismatch="غير مطابق", payments="سجل الدفعات",
               vendor="المورد", dup="دفعة مكررة محتملة", budget="الموازنة", actual="الفعلي", variance="الانحراف",
               bva="الموازنة مقابل الفعلي", threshold="حد القبول", heat="خريطة المخاطر", likelihood="الاحتمال",
               impact="الأثر", program="برنامج التدقيق", step="الخطوة", done="منجز", prepared="أعدّه",
               reviewed="راجعه", legend_ok="مطابق للمستند", legend_sum="تم الجمع", legend_x="استثناء",
               ask="سؤال", answer="الجواب", forecast="توقعات التدفق النقدي", fc="المتوقع", act="الفعلي",
               sod="فصل المهام", user="المستخدم", conflict="تعارض", request="طلب", approve="اعتماد", pay="دفع",
               record="تسجيل", kpi_unit="ساعة", wp="ورقة عمل", fy="السنة المالية", sheet="تحليل", formula="معادلة",
               flagged="مؤشّرة", typing="الذكاء الاصطناعي يراجع…", rows="سطر"),
}

ACCOUNTS = {
    "en": dict(cash="Cash at bank", ar="Accounts receivable", inv="Inventory", ppe="Property, plant & equipment",
               ap="Accounts payable", accr="Accrued expenses", cap="Share capital", re="Retained earnings",
               rev="Revenue", cos="Cost of sales", sal="Salaries and wages", rent="Rent expense", util="Utilities"),
    "fr": dict(cash="Banque", ar="Clients", inv="Stocks", ppe="Immobilisations corporelles", ap="Fournisseurs",
               accr="Charges à payer", cap="Capital social", re="Report à nouveau", rev="Chiffre d'affaires",
               cos="Coût des ventes", sal="Salaires et traitements", rent="Loyers", util="Eau et électricité"),
    "ar": dict(cash="النقد لدى البنوك", ar="الذمم المدينة", inv="المخزون", ppe="الممتلكات والمعدات",
               ap="الذمم الدائنة", accr="مصاريف مستحقة", cap="رأس المال", re="الأرباح المحتجزة", rev="الإيرادات",
               cos="تكلفة المبيعات", sal="الرواتب والأجور", rent="مصروف الإيجار", util="الكهرباء والمياه"),
}

VENDORS = {
    "en": ["Cedar Office Supplies", "Byblos Logistics", "Delta IT Services", "Phoenicia Catering", "Metn Fuel Co.",
           "Harbor Printing", "Summit Cleaning"],
    "fr": ["Fournitures du Cèdre", "Byblos Logistique", "Delta Services IT", "Traiteur Phénicie", "Carburants du Metn",
           "Imprimerie du Port", "Nettoyage Sommet"],
    "ar": ["مؤسسة الأرز للقرطاسية", "جبيل للخدمات اللوجستية", "دلتا لخدمات المعلوماتية", "فينيقيا للتموين",
           "شركة المتن للمحروقات", "مطبعة المرفأ", "القمة للتنظيف"],
}


# ---------------------------------------------------------------- context and drawing helpers

class Ctx:
    def __init__(self, size=(1080, 1920), lang="en", doc_lang=None, accent="#7c4dff", theme="paper", seed=7,
                 currency="USD", initials="", period=None, title="", wp=None):
        self.W, self.H = size
        self.s = self.W / 1080.0
        self.lang = lang if lang in ("en", "fr", "ar") else "en"
        self.dl = doc_lang if doc_lang in L else ("fr" if self.lang == "fr" else "en")
        self.t = L[self.dl]
        self.acc = ACCOUNTS[self.dl]
        self.rtl = self.dl == "ar"
        self.theme_name = theme if theme in THEMES else "paper"
        self.theme = dict(THEMES.get(theme, THEMES["paper"]))
        self.C = {k: (hexrgb(v) if isinstance(v, str) else v) for k, v in self.theme.items()}
        self.accent = hexrgb(accent or "#7c4dff")
        self.rng = random.Random(seed)
        self.cur = currency or "USD"
        self.initials = (initials or "").strip()[:4]
        self.period = period or "31/12/2025"
        self.title = (title or "").strip()
        self.wp = wp or f"{self.rng.choice('ABCDEFG')}-{self.rng.randint(1, 9)}"
        self.tall = self.H / self.W > 1.45
        self.y0 = 0          # extra top offset, set by build() to centre a short page

    def px(self, v):
        return int(round(v * self.s))

    def font(self, size, weight="medium"):
        return _font(WEIGHTS[weight], max(8, self.px(size)))

    # logical x (left-to-right design) -> physical x
    def X(self, x, w=0):
        return (self.W - x - w) if self.rtl else x

    def text(self, d, x, y, s, size, weight="medium", fill=None, align="start", anchor_v="a"):
        """x is the logical start (LTR design); align start/end/center flips with RTL documents."""
        f = self.font(size, weight)
        fill = fill or self.C["ink"]
        s = str(s)
        if align == "center":
            anc = "m" + anchor_v
            px = self.X(x)
        else:
            start_is_left = not self.rtl
            if align == "end":
                start_is_left = not start_is_left
            anc = ("l" if start_is_left else "r") + anchor_v
            px = self.X(x)
        kw = {}
        if is_ar(s):
            kw = dict(direction="rtl", language="ar")
        d.text((px, y), s, font=f, fill=fill, anchor=anc, **kw)

    def num(self, d, x_right_logical, y, v, size=30, weight="mono", fill=None, dec=0, anchor_v="a"):
        """Numbers keep their digits aligned on the right edge of a column."""
        s = fmt(v, dec)
        f = self.font(size, weight)
        if self.rtl:
            px = self.W - x_right_logical
            d.text((px, y), s, font=f, fill=fill or self.C["ink"], anchor="l" + anchor_v)
        else:
            d.text((x_right_logical, y), s, font=f, fill=fill or self.C["ink"], anchor="r" + anchor_v)

    def measure(self, s, size, weight="medium"):
        f = self.font(size, weight)
        kw = dict(direction="rtl", language="ar") if is_ar(s) else {}
        b = f.getbbox(str(s), **kw)
        return b[2] - b[0], b[3] - b[1]

    def wrap(self, s, size, weight, max_w, max_lines=3):
        words = str(s).split()
        lines, cur = [], ""
        for w in words:
            tst = (cur + " " + w).strip()
            if self.measure(tst, size, weight)[0] <= max_w or not cur:
                cur = tst
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = lines[-1].rstrip(".،,") + "…"
        return lines


def fmt(v, dec=0):
    neg = v < 0
    s = f"{abs(v):,.{dec}f}"
    return f"({s})" if neg else s


def _shadow_card(img, box, radius, color, shadow, blur):
    x0, y0, x1, y1 = [int(v) for v in box]
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((x0, y0 + blur // 2, x1, y1 + blur // 2), radius, fill=shadow)
    arr = np.array(sh)
    arr[..., 3] = cv2.GaussianBlur(arr[..., 3], (0, 0), blur / 2.2)
    img.alpha_composite(Image.fromarray(arr))
    ImageDraw.Draw(img).rounded_rectangle((x0, y0, x1, y1), radius, fill=color)


@lru_cache(maxsize=8)
def _background(W, H, bg1, bg2, accent):
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    a = np.array(bg1[:3], np.float32)[None, None, :]
    b = np.array(bg2[:3], np.float32)[None, None, :]
    arr = np.repeat(a * (1 - g) + b * g, W, axis=1)
    # faint desk texture so it does not read as a flat slide, and a soft accent glow in a corner,
    # both worked out at 1/8 size and enlarged (full size would take seconds)
    sw, sh = max(8, W // 8), max(8, H // 8)
    rng = np.random.default_rng(3)
    noise = cv2.resize(rng.normal(0, 2.2, (sh // 2, sw // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    glow = np.zeros((sh, sw), np.float32)
    cv2.circle(glow, (int(sw * 0.9), int(sh * 0.08)), int(sw * 0.55), 1.0, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), sw * 0.18) * 0.10
    glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    acc = np.array(accent[:3], np.float32)
    arr = arr + noise[..., None]
    arr = arr * (1 - glow) + acc * glow
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def background(c: Ctx):
    return _background(c.W, c.H, tuple(c.C["bg1"]), tuple(c.C["bg2"]), tuple(c.accent)).copy()


# ---------------------------------------------------------------- tick marks (drawn, not typed)

def tick(d, x, y, r, color, kind="ok", k=1.0, width=None):
    """Auditor tick mark at (x, y) with radius r, drawn to fraction k (0..1)."""
    w = width or max(2, int(r * 0.32))
    if k <= 0:
        return
    if kind == "ok":
        pts = [(x - r * 0.9, y), (x - r * 0.25, y + r * 0.7), (x + r * 1.0, y - r * 0.8)]
        seg1 = min(1.0, k * 2)
        seg2 = max(0.0, min(1.0, k * 2 - 1))
        p1 = (pts[0][0] + (pts[1][0] - pts[0][0]) * seg1, pts[0][1] + (pts[1][1] - pts[0][1]) * seg1)
        d.line([pts[0], p1], fill=color, width=w, joint="curve")
        if seg2 > 0:
            p2 = (pts[1][0] + (pts[2][0] - pts[1][0]) * seg2, pts[1][1] + (pts[2][1] - pts[1][1]) * seg2)
            d.line([pts[1], p2], fill=color, width=w, joint="curve")
    elif kind == "x":
        a = min(1.0, k * 2)
        b = max(0.0, min(1.0, k * 2 - 1))
        d.line([(x - r, y - r), (x - r + 2 * r * a, y - r + 2 * r * a)], fill=color, width=w)
        if b > 0:
            d.line([(x + r, y - r), (x + r - 2 * r * b, y - r + 2 * r * b)], fill=color, width=w)
    elif kind == "sum":
        # footed: sigma-like bracket
        pts = [(x + r, y - r), (x - r, y - r), (x + r * 0.1, y), (x - r, y + r), (x + r, y + r)]
        n = max(2, int(1 + k * 4.999))
        d.line(pts[:n], fill=color, width=w, joint="curve")


def highlighter(img, box, color, k, alpha=0.5, rtl=False):
    """Marker stroke over a row, growing with k."""
    if k <= 0:
        return
    x0, y0, x1, y1 = box
    w = (x1 - x0) * ease_out(k)
    if rtl:
        x0 = x1 - w
    else:
        x1 = x0 + w
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(lay).rounded_rectangle((x0, y0, x1, y1), int((y1 - y0) * 0.25),
                                          fill=color[:3] + (int(255 * alpha),))
    img.alpha_composite(lay)


def red_circle(d, box, color, k, width):
    if k <= 0:
        return
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    n = 60
    pts = []
    for i in range(int(n * k * 1.08) + 1):
        a = -math.pi * 0.6 + 2 * math.pi * 1.08 * i / n
        wob = 1 + 0.04 * math.sin(i * 0.7)
        pts.append((cx + rx * wob * math.cos(a), cy + ry * wob * math.sin(a)))
    if len(pts) > 1:
        d.line(pts, fill=color, width=width, joint="curve")


def stamp(img, c: Ctx, cx, cy, text, color, k, angle=-12):
    """Rubber stamp that lands (scale from 1.6 to 1.0)."""
    if k <= 0:
        return
    size = 40
    tw, th = c.measure(text, size, "bold")
    pad = c.px(22)
    w, h = tw + pad * 2, th + pad * 2
    tile = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle((10, 10, 10 + w, 10 + h), c.px(10), outline=color, width=c.px(5))
    kw = dict(direction="rtl", language="ar") if is_ar(text) else {}
    d.text((10 + w / 2, 10 + h / 2), text, font=c.font(size, "bold"), fill=color, anchor="mm", **kw)
    sc = 1.6 - 0.6 * ease_out(k)
    al = min(1.0, k * 3)
    tile = tile.rotate(angle, expand=True, resample=Image.BICUBIC)
    tw2, th2 = int(tile.width * sc), int(tile.height * sc)
    tile = tile.resize((max(1, tw2), max(1, th2)), Image.BICUBIC)
    a = tile.getchannel("A").point(lambda v: int(v * al * 0.88))
    tile.putalpha(a)
    img.alpha_composite(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)))


def paste_fade(img, tile, x, y, alpha):
    if alpha <= 0:
        return
    if alpha < 0.999:
        tile = tile.copy()
        tile.putalpha(tile.getchannel("A").point(lambda v: int(v * alpha)))
    img.alpha_composite(tile, (int(x), int(y)))


# ---------------------------------------------------------------- page frame shared by all screens

class Page:
    """Background, headline in the reel's language, and the working-paper card."""

    def __init__(self, c: Ctx, doc_title, card_h_frac=None, kicker=True):
        self.c = c
        self.base = background(c)
        W, H = c.W, c.H
        m = c.px(54)
        y = (c.px(130) if c.tall else c.px(46)) + c.y0
        self.top = y
        self.head_tile = None
        if c.title:
            hs = 66 if c.tall else 46
            lines = c.wrap(c.title, hs, "bold", W - 2 * m, 2 if c.tall else 1)
            lh = c.px(hs * 1.32)
            tile = Image.new("RGBA", (W, lh * len(lines) + c.px(16)), (0, 0, 0, 0))
            d = ImageDraw.Draw(tile)
            rtl_head = is_ar(c.title)
            for i, ln in enumerate(lines):
                kw = dict(direction="rtl", language="ar") if is_ar(ln) else {}
                xx = W - m if rtl_head else m
                d.text((xx, i * lh), ln, font=c.font(hs, "bold"), fill=c.C["ink"], anchor="ra" if rtl_head else "la", **kw)
            uw = c.px(120)
            ux = W - m - uw if rtl_head else m
            d.rounded_rectangle((ux, lh * len(lines) + c.px(4), ux + uw, lh * len(lines) + c.px(12)), c.px(4), fill=c.accent)
            self.head_tile = tile
            self.head_y = y
            y += tile.height + c.px(36)
        self.card_y = y
        bottom = H - (c.px(150) if c.tall else c.px(40))
        if card_h_frac:
            bottom = min(bottom, y + int((H - y) * card_h_frac))
        self.card = (m, y, W - m, bottom)
        self.m = m
        self.doc_title = doc_title
        self.kicker = kicker
        pad = c.px(40)
        self.pad = pad
        self.inner = (m + pad, y + pad, W - m - pad, bottom - pad)
        self.body_y = self.inner[1] + (c.px(118) if doc_title else 0)
        self.dy = 0
        self.card_img = None

    def finish(self, content_bottom=None):
        """Draw the card. With content_bottom, the card ends just under the content
        (plus room for the sign-off) and the whole page is centred in the frame."""
        c = self.c
        x0, y0, x1, y1 = self.card
        if content_bottom is not None:
            y1 = min(y1, int(content_bottom + c.px(110) + self.pad))
            self.card = (x0, y0, x1, y1)
            self.inner = (x0 + self.pad, y0 + self.pad, x1 - self.pad, y1 - self.pad)
            if c.tall and c.y0 == 0:
                block = y1 - self.top
                want_top = (c.H - block) / 2 - c.px(30)
                self.dy = int(max(0, want_top - self.top))
        self.card_img = Image.new("RGBA", (c.W, c.H), (0, 0, 0, 0))
        _shadow_card(self.card_img, self.card, c.px(22), c.C["card"], c.C["shadow"], c.px(30))
        d = ImageDraw.Draw(self.card_img)
        if self.doc_title:
            self._doc_header(d, self.inner[1])
        return self

    def _doc_header(self, d, y):
        c = self.c
        ix0, iy0, ix1, iy1 = self.inner
        # logical coordinates inside card: start = ix0 (LTR) or ix1 (RTL) handled by Ctx.X via mirror of page
        c.text(d, ix0, y, self.doc_title, 40, "bold", c.C["ink"], "start")
        if self.kicker:
            meta = f"{c.t['wp']} {c.wp}  ·  {c.period}"
            c.text(d, ix0, y + c.px(58), meta, 24, "medium", c.C["sub"], "start")
        # accent tab at the card edge
        tab_w = c.px(10)
        x0, y0, x1, y1 = self.card
        if c.rtl:
            d.rounded_rectangle((x1 - tab_w, y0 + c.px(34), x1, y0 + c.px(110)), c.px(4), fill=c.accent)
        else:
            d.rounded_rectangle((x0, y0 + c.px(34), x0 + tab_w, y0 + c.px(110)), c.px(4), fill=c.accent)
        d.line((ix0, self.body_y - c.px(18), ix1, self.body_y - c.px(18)), fill=c.C["rule"], width=c.px(2))

    def signoff(self, d, t=9.0, at=1.2):
        if t < at:
            return
        c = self.c
        ix0, iy0, ix1, iy1 = self.inner
        y = iy1 - c.px(30)
        prep = f"{c.t['prepared']}: {c.initials or '—'}"
        rev = f"{c.t['reviewed']}: ____"
        c.text(d, ix0, y, prep, 22, "medium", c.C["sub"], "start", "m")
        c.text(d, ix1, y, rev, 22, "medium", c.C["sub"], "end", "m")

    def legend(self, d, y, items=("ok", "sum", "x")):
        c = self.c
        ix0, _, ix1, _ = self.inner
        x = ix0
        r = c.px(10)
        cols = {"ok": c.C["ok"], "sum": c.C["ink"], "x": c.C["bad"]}
        labels = {"ok": c.t["legend_ok"], "sum": c.t["legend_sum"], "x": c.t["legend_x"]}
        for k in items:
            px = c.X(x + r)
            tick(d, px, y, r, cols[k], k, 1.0, max(2, c.px(3)))
            c.text(d, x + r * 2 + c.px(10), y, labels[k], 21, "medium", c.C["sub"], "start", "m")
            x += r * 2 + c.px(22) + c.measure(labels[k], 21)[0] + c.px(34)

    def compose(self, t, dur, body_fn):
        """One frame: background, headline, card sliding in, body drawn by body_fn(img, t)."""
        c = self.c
        if self.card_img is None:
            self.finish()
        img = self.base.copy()
        if self.head_tile is not None:
            k = ease_out(prog(t, 0.0, 0.45))
            paste_fade(img, self.head_tile, 0, self.head_y + (1 - k) * c.px(24), k)
        k = ease_out(prog(t, 0.05, 0.5))
        card = self.card_img
        if k < 1:
            off = int((1 - k) * c.px(70))
            lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            lay.alpha_composite(card, (0, off))
            paste_fade(img, lay, 0, 0, k)
        else:
            img.alpha_composite(card)
        if k >= 0.6:
            body_fn(img, t)
        return img


# ---------------------------------------------------------------- generic animated table

class Table:
    """Columns: list of dict(label, w (fraction), kind 'text'|'num', bold). Rows: list of dict(cells, style, tick)."""

    def __init__(self, page: Page, cols, rows, y, row_h=64, size=28, total=None, start=0.55, stagger=0.09,
                 head=True):
        self.p, self.c = page, page.c
        self.cols, self.rows, self.total = cols, rows, total
        self.y = y
        self.rh = self.c.px(row_h)
        self.size = size
        self.start, self.stagger = start, stagger
        self.head = head
        ix0, _, ix1, _ = page.inner
        self.x0, self.x1 = ix0, ix1
        tw = ix1 - ix0
        xs = [ix0]
        for col in cols:
            xs.append(xs[-1] + tw * col["w"])
        self.xs = xs
        self.tiles = [self._row_tile(r) for r in rows]
        self.head_tile = self._head_tile() if head else None
        self.total_tile = self._row_tile(total, is_total=True) if total else None

    def _cell(self, d, ci, val, y, weight="medium", fill=None, size=None):
        c = self.c
        col = self.cols[ci]
        size = size or self.size
        x0, x1 = self.xs[ci], self.xs[ci + 1]
        pad = c.px(12)
        if col.get("kind") == "num":
            if isinstance(val, (int, float)):
                # local tile coords: draw with physical mirroring handled by caller (tile is full width)
                c.num(d, x1 - pad - c.px(34), y, val, size, "monobold" if weight == "bold" else "mono", fill,
                      col.get("dec", 0), "m")
            else:
                c.text(d, x1 - pad - c.px(34), y, val, size, weight, fill, "end", "m")
        else:
            s = str(val)
            maxw = x1 - x0 - pad * 2
            while c.measure(s, size, weight)[0] > maxw and len(s) > 4:
                s = s[:-2].rstrip() + "…" if not s.endswith("…") else s[:-2].rstrip() + "…"
            c.text(d, x0 + pad, y, s, size, weight, fill, "start", "m")

    def _row_tile(self, r, is_total=False):
        c = self.c
        tile = Image.new("RGBA", (c.W, self.rh), (0, 0, 0, 0))
        d = ImageDraw.Draw(tile)
        y = self.rh // 2
        style = r.get("style", "")
        fill = c.C["bad"] if style == "bad" else c.C["ink"]
        wt = "bold" if (is_total or style == "bold") else "medium"
        for ci, val in enumerate(r["cells"]):
            if val is None:
                continue
            self._cell(d, ci, val, y, wt, fill)
        if not is_total:
            d.line((self.x0, self.rh - 1, self.x1, self.rh - 1), fill=c.C["rule"], width=max(1, c.px(1.5)))
        return tile

    def _head_tile(self):
        c = self.c
        h = self.rh
        tile = Image.new("RGBA", (c.W, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(tile)
        d.rounded_rectangle((self.x0 - c.px(6), c.px(6), self.x1 + c.px(6), h - c.px(6)), c.px(10), fill=c.C["head"])
        for ci, col in enumerate(self.cols):
            self._cell(d, ci, col["label"], h // 2, "semibold", c.C["sub"], self.size - 4)
        return tile

    def row_box(self, i):
        y = self.y + (i + (1 if self.head else 0)) * self.rh
        return (self.x0 - self.c.px(6), y + self.c.px(8), self.x1 + self.c.px(6), y + self.rh - self.c.px(8))

    def cell_center(self, i, ci):
        y = self.y + (i + (1 if self.head else 0)) * self.rh + self.rh // 2
        x0, x1 = self.xs[ci], self.xs[ci + 1]
        cx = (x0 + x1) / 2
        return (self.c.X(cx), y)

    def tick_pos(self, i, ci):
        """Where a tick goes: just after the number in a numeric column."""
        y = self.y + (i + (1 if self.head else 0)) * self.rh + self.rh // 2
        x1 = self.xs[ci + 1] - self.c.px(26)
        return (self.c.X(x1), y)

    def end_y(self):
        return self.y + (len(self.rows) + (1 if self.head else 0) + (1 if self.total else 0)) * self.rh

    def draw(self, img, t, ticks_at=None, total_at=None):
        c = self.c
        y = self.y
        if self.head_tile is not None:
            paste_fade(img, self.head_tile, 0, y, ease(prog(t, self.start - 0.15, 0.3)))
            y += self.rh
        for i, tile in enumerate(self.tiles):
            k = ease_out(prog(t, self.start + i * self.stagger, 0.32))
            if k > 0:
                paste_fade(img, tile, 0, y + (1 - k) * c.px(16), k)
            y += self.rh
        if self.total_tile is not None:
            ta = total_at if total_at is not None else self.start + len(self.rows) * self.stagger + 0.1
            k = ease_out(prog(t, ta, 0.35))
            if k > 0:
                d = ImageDraw.Draw(img)
                # double rule above the total (accounting convention)
                xr0 = self.xs[1] if len(self.cols) > 1 else self.x0
                lx0, lx1 = (c.X(self.x1), c.X(xr0)) if c.rtl else (xr0, self.x1)
                lx0, lx1 = min(lx0, lx1), max(lx0, lx1)
                d.line((lx0, y + c.px(2), lx0 + (lx1 - lx0) * k, y + c.px(2)), fill=c.C["ink"], width=c.px(2))
                paste_fade(img, self.total_tile, 0, y + c.px(4), k)
                d.line((lx0, y + self.rh - c.px(2), lx0 + (lx1 - lx0) * k, y + self.rh - c.px(2)), fill=c.C["ink"], width=c.px(2))
                d.line((lx0, y + self.rh + c.px(4), lx0 + (lx1 - lx0) * k, y + self.rh + c.px(4)), fill=c.C["ink"], width=c.px(2))
        if ticks_at:
            d = ImageDraw.Draw(img)
            for (i, ci, kind, t0) in ticks_at:
                k = prog(t, t0, 0.35)
                if k > 0:
                    if i == "total":
                        ty = y + self.rh // 2 + c.px(4)
                        tx = c.X(self.xs[ci + 1] - c.px(26))
                    else:
                        tx, ty = self.tick_pos(i, ci)
                    col = {"ok": c.C["ok"], "x": c.C["bad"], "sum": c.C["ink"]}[kind]
                    tick(d, tx, ty, c.px(11), col, kind, ease_out(k), max(2, c.px(3.5)))


# ---------------------------------------------------------------- the screens

def _amount(rng, lo, hi, step=10):
    return int(rng.randint(lo // step, hi // step) * step)


def tpl_trial_balance(c: Ctx, p):
    rng = c.rng
    a = c.acc
    debits = [("cash", _amount(rng, 180000, 420000)), ("ar", _amount(rng, 250000, 600000)),
              ("inv", _amount(rng, 120000, 380000)), ("ppe", _amount(rng, 600000, 1400000)),
              ("cos", _amount(rng, 700000, 1500000)), ("sal", _amount(rng, 220000, 480000)),
              ("rent", _amount(rng, 48000, 120000))]
    cr_fixed = [("ap", _amount(rng, 150000, 400000)), ("accr", _amount(rng, 30000, 90000)),
                ("rev", _amount(rng, 1900000, 3200000)), ("cap", 500000)]
    tot_dr = sum(v for _, v in debits)
    plug = tot_dr - sum(v for _, v in cr_fixed)
    if plug < 0:
        cr_fixed[2] = ("rev", cr_fixed[2][1] + plug - 50000)
        plug = 50000
    credits = cr_fixed + [("re", plug)]
    lines = [(k, v, None) for k, v in debits[:4]] + [(k, None, v) for k, v in credits[:2]] + \
            [(credits[2][0], None, credits[2][1])] + [(k, v, None) for k, v in debits[4:]] + \
            [(k, None, v) for k, v in credits[3:]]
    rows = [dict(cells=[a[k], d, cr]) for k, d, cr in lines]
    focus = p.get("focus")
    fi = next((i for i, (k, _, _) in enumerate(lines) if focus and (k == focus or a[k] == focus)), 1)
    tot = sum(r["cells"][1] or 0 for r in rows), sum(r["cells"][2] or 0 for r in rows)
    assert tot[0] == tot[1]
    page = Page(c, f"{c.t['tb']} · {c.cur}")
    small = not c.tall
    tab = Table(page, [dict(label=c.t["acct"], w=0.5), dict(label=c.t["dr"], w=0.25, kind="num"),
                       dict(label=c.t["cr"], w=0.25, kind="num")], rows, page.body_y,
                row_h=56 if small else 80, size=25 if small else 33,
                total=dict(cells=[c.t["total"], tot[0], tot[1]]), start=0.5, stagger=0.07)
    page.finish(tab.end_y() + c.px(70))
    t_hl = 0.5 + len(rows) * 0.07 + 0.55
    ticks = [("total", 1, "sum", t_hl - 0.15), ("total", 2, "sum", t_hl - 0.05),
             (fi, 1 if lines[fi][1] else 2, "ok", t_hl + 0.4)]

    def body(img, t):
        highlighter(img, tab.row_box(fi), c.C["hl"], prog(t, t_hl, 0.45), 0.45, c.rtl)
        tab.draw(img, t, ticks)
        d = ImageDraw.Draw(img)
        if t > 1.4:
            page.legend(d, tab.end_y() + c.px(56), ("ok", "sum"))
        page.signoff(d, t)

    return page, body, (0.5, (tab.row_box(fi)[1] + tab.row_box(fi)[3]) / 2 / c.H)


def tpl_journal_entry(c: Ctx, p):
    rng = c.rng
    a = c.acc
    unusual = p.get("unusual", True)
    amt = _amount(rng, 18000, 96000, 50)
    if unusual:
        amt = round(amt, -4)            # round amounts are a classic red flag
    lines = [(a["sal"] if rng.random() < 0.5 else a["rent"], amt, None), (a["cash"], None, amt)]
    page = Page(c, c.t["je"])
    small = not c.tall
    meta_y = page.body_y
    je_no = f"JE-{rng.randint(1200, 4800)}"
    date_s = p.get("date") or ("Sun 28/12/2025 23:48" if unusual and c.dl != "ar" else
                               ("الأحد 28/12/2025 23:48" if unusual else "15/12/2025"))
    rows = [dict(cells=[k, d, cr]) for k, d, cr in lines]
    tab = Table(page, [dict(label=c.t["acct"], w=0.5), dict(label=c.t["dr"], w=0.25, kind="num"),
                       dict(label=c.t["cr"], w=0.25, kind="num")], rows, meta_y + c.px(150),
                row_h=60 if small else 90, size=27 if small else 36, total=dict(cells=[c.t["total"], amt, amt]),
                start=0.85, stagger=0.15)
    page.finish(tab.end_y() + c.px(200))
    ms = 27 if small else 32
    narr = p.get("narration") or {"en": "Adjustment as per management", "fr": "Ajustement selon la direction",
                                  "ar": "تسوية حسب طلب الإدارة"}[c.dl]

    def body(img, t):
        d = ImageDraw.Draw(img)
        k = ease_out(prog(t, 0.45, 0.35))
        if k > 0:
            col = c.C["ink"]
            c.text(d, page.inner[0], meta_y + c.px(10), f"{c.t['ref']}: {je_no}", ms, "semibold", col, "start", "m")
            c.text(d, page.inner[0], meta_y + c.px(62), f"{c.t['date']}: {date_s}", ms, "medium",
                   c.C["bad"] if unusual else col, "start", "m")
            c.text(d, page.inner[0], meta_y + c.px(112), f"{c.t['narration']}: {narr}", ms - 2, "medium", c.C["sub"], "start", "m")
        tab.draw(img, t)
        if unusual:
            tc = 0.85 + 2 * 0.15 + 0.6
            dw = c.measure(f"{c.t['date']}: {date_s}", ms)[0]
            x0 = page.inner[0]
            box_l = (x0 - c.px(30), meta_y + c.px(30), x0 + dw + c.px(30), meta_y + c.px(94))
            box = (c.X(box_l[2]), box_l[1], c.X(box_l[0]), box_l[3]) if c.rtl else box_l
            red_circle(d, box, c.C["bad"], prog(t, tc, 0.5), max(3, c.px(5)))
        stamp(img, c, c.W * 0.68 if not c.rtl else c.W * 0.32, tab.end_y() + c.px(110), c.t["posted"],
              c.accent, prog(t, 0.85 + 2 * 0.15 + 0.3, 0.3))
        page.signoff(d, t)

    return page, body, (0.4, (meta_y + c.px(60)) / c.H)


def tpl_bank_rec(c: Ctx, p):
    rng = c.rng
    bank = _amount(rng, 120000, 380000)
    dit = _amount(rng, 8000, 30000)
    oc = _amount(rng, 12000, 42000)
    adj = bank + dit - oc
    fees = _amount(rng, 200, 900)
    intr = _amount(rng, 300, 1500)
    books = adj + fees - intr
    rows = [dict(cells=[c.t["per_bank"], bank]), dict(cells=[c.t["dit"], dit]), dict(cells=[c.t["oc"], -oc]),
            dict(cells=[c.t["adj_bank"], adj], style="bold"),
            dict(cells=[c.t["per_books"], books]), dict(cells=[c.t["bank_fees"], -fees]),
            dict(cells=[c.t["interest"], intr]), dict(cells=[c.t["adj_books"], adj], style="bold")]
    page = Page(c, f"{c.t['bankrec']} · {c.cur}")
    small = not c.tall
    tab = Table(page, [dict(label="", w=0.7), dict(label=c.t["amount"], w=0.3, kind="num")], rows, page.body_y,
                row_h=56 if small else 84, size=24 if small else 32,
                total=dict(cells=[c.t["diff"], 0]), start=0.5, stagger=0.1, head=False)
    page.finish(tab.end_y() + c.px(70))
    t_end = 0.5 + len(rows) * 0.1 + 0.3
    ticks = [(3, 1, "sum", t_end), (7, 1, "sum", t_end + 0.1), ("total", 1, "ok", t_end + 0.5)]

    def body(img, t):
        highlighter(img, tab.row_box(len(rows)), c.C["hl"], prog(t, t_end + 0.3, 0.4), 0.4, c.rtl)
        tab.draw(img, t, ticks, total_at=t_end)
        d = ImageDraw.Draw(img)
        if t > 1.4:
            page.legend(d, tab.end_y() + c.px(56), ("ok", "sum"))
        page.signoff(d, t)

    return page, body, (0.5, (tab.end_y() - tab.rh / 2) / c.H)


def tpl_sampling(c: Ctx, p):
    rng = c.rng
    pop = int(p.get("population") or rng.choice([1248, 2316, 864, 3075]))
    n = int(p.get("sample") or 25)
    n = max(5, min(n, 60))
    page = Page(c, f"{c.t['sample']} · {c.t['method']}")
    cols = 12
    shown = cols * (14 if c.tall else 7)
    picks = sorted(rng.sample(range(shown), min(n, shown)))
    exc = picks[rng.randrange(len(picks))]
    ix0, iy0, ix1, iy1 = page.inner
    gy = page.body_y + c.px(150)
    cell = (ix1 - ix0) / cols
    r = cell * 0.27
    page.finish(gy + cell * (shown // cols) + c.px(70))

    def body(img, t):
        d = ImageDraw.Draw(img)
        k = ease_out(prog(t, 0.45, 0.4))
        if k > 0:
            c.text(d, ix0, page.body_y + c.px(20), f"{c.t['population']}: {pop:,} {c.t['invoices']}", 30, "semibold",
                   c.C["ink"], "start", "m")
            shown_n = int(n * ease_out(prog(t, 0.9, 1.0)))
            c.text(d, ix0, page.body_y + c.px(76), f"{c.t['sample']}: {shown_n} / {n}", 30, "semibold",
                   c.accent, "start", "m")
        for i in range(shown):
            row, col = divmod(i, cols)
            cx = ix0 + cell * (col + 0.5)
            cy = gy + cell * (row + 0.5)
            px = c.X(cx)
            ka = ease_out(prog(t, 0.4 + (row * cols + col) * 0.004, 0.25))
            if ka <= 0:
                continue
            base = mix(c.C["rule"], c.C["card"], 0.0)
            d.ellipse((px - r, cy - r, px + r, cy + r), fill=base)
            if i in picks:
                ks = prog(t, 0.9 + picks.index(i) * (1.0 / max(1, n)), 0.2)
                if ks > 0:
                    rr = r * (0.6 + 0.4 * back_out(ks))
                    colr = c.C["bad"] if (i == exc and t > 2.2) else c.accent
                    d.ellipse((px - rr, cy - rr, px + rr, cy + rr), fill=colr)
        if t > 2.2:
            row, col = divmod(exc, cols)
            cx = c.X(ix0 + cell * (col + 0.5))
            cy = gy + cell * (row + 0.5)
            red_circle(d, (cx - r * 2.2, cy - r * 2.2, cx + r * 2.2, cy + r * 2.2), c.C["bad"], prog(t, 2.2, 0.45),
                       max(3, c.px(4)))
            k2 = ease_out(prog(t, 2.45, 0.3))
            if k2 > 0:
                c.text(d, ix0, gy + cell * (shown // cols) + c.px(40), f"1 {c.t['exception']}", 30, "bold",
                       c.C["bad"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.5, (gy + cell * 3) / c.H)


def tpl_control_matrix(c: Ctx, p):
    T = {
        "en": [("Unauthorised payments", "Dual approval above 10,000", "CFO", True),
               ("Fictitious vendors", "Vendor master changes reviewed", "Procurement", True),
               ("Duplicate invoices", "System blocks same invoice no.", "AP lead", False),
               ("Unrecorded liabilities", "Cut-off review at month end", "Controller", True)],
        "fr": [("Paiements non autorisés", "Double signature au-delà de 10 000", "DAF", True),
               ("Fournisseurs fictifs", "Revue des modifications fournisseurs", "Achats", True),
               ("Factures en double", "Blocage du même n° de facture", "Resp. fournisseurs", False),
               ("Dettes non comptabilisées", "Revue du cut-off mensuel", "Contrôleur", True)],
        "ar": [("دفعات غير مصرح بها", "توقيعان فوق 10,000", "المدير المالي", True),
               ("موردون وهميون", "مراجعة تعديلات ملف الموردين", "المشتريات", True),
               ("فواتير مكررة", "النظام يمنع تكرار رقم الفاتورة", "مسؤول الدائنين", False),
               ("التزامات غير مسجلة", "مراجعة القطع في نهاية الشهر", "المراقب المالي", True)],
    }[c.dl]
    page = Page(c, f"{c.t['risk']} & {c.t['control']}" if c.dl != "ar" else "مصفوفة المخاطر والضوابط")
    small = not c.tall
    rows = [dict(cells=[r, ctl, o, ""]) for r, ctl, o, _ in T]
    tab = Table(page, [dict(label=c.t["risk"], w=0.3), dict(label=c.t["control"], w=0.4),
                       dict(label=c.t["owner"], w=0.2), dict(label=c.t["result"], w=0.1)], rows, page.body_y,
                row_h=72 if small else 116, size=21 if small else 27, start=0.5, stagger=0.12)
    page.finish(tab.end_y() + c.px(90))
    t_t = 0.5 + len(rows) * 0.12 + 0.2
    ticks = [(i, 3, "ok" if okk else "x", t_t + i * 0.22) for i, (_, _, _, okk) in enumerate(T)]
    bad_i = next(i for i, x in enumerate(T) if not x[3])

    def body(img, t):
        highlighter(img, tab.row_box(bad_i), c.C["bad"], prog(t, t_t + len(T) * 0.22 + 0.1, 0.4), 0.16, c.rtl)
        tab.draw(img, t, ticks)
        d = ImageDraw.Draw(img)
        k = ease_out(prog(t, t_t + len(T) * 0.22 + 0.3, 0.3))
        if k > 0:
            c.text(d, page.inner[0], tab.end_y() + c.px(60), f"✗ {c.t['not_effective']}: 1 / {len(T)}"
                   if False else f"{c.t['not_effective']}: 1 / {len(T)}", 30, "bold", c.C["bad"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.5, (tab.row_box(bad_i)[1]) / c.H)


def tpl_finding(c: Ctx, p):
    rating = p.get("rating", "high")
    D = {
        "en": dict(condition="12 of 25 sampled payments had no second approval.",
                   criteria="Payments above 10,000 need two approvers (Finance Policy 4.2).",
                   cause="The system allows one approver when the CFO is away.",
                   effect="Risk of unauthorised or fraudulent payments.",
                   recommendation="Enforce dual approval in the system and review exceptions monthly."),
        "fr": dict(condition="12 paiements sur 25 testés sans seconde approbation.",
                   criteria="Au-delà de 10 000, deux approbateurs sont requis (Politique 4.2).",
                   cause="Le système accepte un seul approbateur en l'absence du DAF.",
                   effect="Risque de paiements non autorisés ou frauduleux.",
                   recommendation="Imposer la double approbation et revoir les exceptions chaque mois."),
        "ar": dict(condition="12 دفعة من أصل 25 في العينة دون موافقة ثانية.",
                   criteria="الدفعات فوق 10,000 تتطلب موافقتين (السياسة المالية 4.2).",
                   cause="النظام يقبل موافقة واحدة عند غياب المدير المالي.",
                   effect="خطر دفعات غير مصرح بها أو احتيالية.",
                   recommendation="فرض الموافقة المزدوجة في النظام ومراجعة الاستثناءات شهرياً."),
    }[c.dl]
    for k in D:
        if p.get(k):
            D[k] = str(p[k])[:140]
    page = Page(c, c.t["finding"])
    ix0, iy0, ix1, iy1 = page.inner
    keys = ["condition", "criteria", "cause", "effect", "recommendation"]
    small = not c.tall
    fs = 23 if small else 31
    blocks = []
    y = page.body_y + c.px(10)
    for i, k in enumerate(keys):
        lines = c.wrap(D[k], fs, "medium", ix1 - ix0 - c.px(30), 2 if small else 3)
        h = c.px(40) + len(lines) * c.px(fs * 1.45) + c.px(18)
        blocks.append((k, lines, y, h))
        y += h
    page.finish(y)
    rcol = {"high": c.C["bad"], "medium": hexrgb("#d98a1c"), "low": c.C["ok"]}.get(rating, c.C["bad"])

    def body(img, t):
        d = ImageDraw.Draw(img)
        for i, (k, lines, yy, h) in enumerate(blocks):
            a = ease_out(prog(t, 0.5 + i * 0.22, 0.35))
            if a <= 0:
                continue
            off = (1 - a) * c.px(14)
            lab_col = c.accent if k != "recommendation" else c.C["ok"]
            bar_x = ix0 - c.px(14)
            bx = c.X(bar_x, c.px(5))
            d.rounded_rectangle((bx, yy + off + c.px(4), bx + c.px(5), yy + off + h - c.px(16)), c.px(2), fill=lab_col)
            c.text(d, ix0 + c.px(6), yy + off + c.px(16), c.t[k].upper() if c.dl != "ar" else c.t[k], 22 if small else 25, "bold",
                   lab_col, "start", "m")
            for j, ln in enumerate(lines):
                c.text(d, ix0 + c.px(6), yy + off + c.px(52) + j * c.px(fs * 1.45), ln, fs, "medium", c.C["ink"],
                       "start", "m")
        stamp(img, c, c.W * (0.74 if not c.rtl else 0.26), page.card[1] + c.px(70),
              f"{c.t['rating']}: {c.t[rating]}", rcol, prog(t, 0.5 + 5 * 0.22 + 0.2, 0.3), angle=-8)
        page.signoff(d, t)

    return page, body, (0.5, 0.45)


def tpl_three_way_match(c: Ctx, p):
    rng = c.rng
    qty = rng.choice([40, 60, 120, 200])
    price = rng.choice([12.5, 18.0, 24.75, 33.0])
    inv_qty = qty + rng.choice([10, 20])
    page = Page(c, c.t["twm"])
    small = not c.tall
    rows = [dict(cells=[c.t["po"], qty, price, qty * price]),
            dict(cells=[c.t["grn"], qty, None, None]),
            dict(cells=[c.t["inv"], inv_qty, price, inv_qty * price], style="bad")]
    tab = Table(page, [dict(label="", w=0.34), dict(label=c.t["qty"], w=0.18, kind="num"),
                       dict(label=c.t["price"], w=0.22, kind="num", dec=2),
                       dict(label=c.t["amount"], w=0.26, kind="num", dec=2)], rows, page.body_y + c.px(10),
                row_h=72 if small else 112, size=25 if small else 34, start=0.5, stagger=0.2)
    page.finish(tab.end_y() + c.px(100))
    t_t = 0.5 + 3 * 0.2 + 0.3
    ticks = [(0, 1, "ok", t_t), (1, 1, "ok", t_t + 0.2), (2, 1, "x", t_t + 0.45)]

    def body(img, t):
        tab.draw(img, t, ticks)
        d = ImageDraw.Draw(img)
        k = prog(t, t_t + 0.7, 0.45)
        if k > 0:
            cx, cy = tab.cell_center(2, 1)
            w = tab.xs[2] - tab.xs[1]
            red_circle(d, (cx - w * 0.45, cy - tab.rh * 0.45, cx + w * 0.45, cy + tab.rh * 0.45), c.C["bad"], k,
                       max(3, c.px(4)))
        k2 = ease_out(prog(t, t_t + 1.0, 0.3))
        if k2 > 0:
            diff = (inv_qty - qty) * price
            c.text(d, page.inner[0], tab.end_y() + c.px(70), f"{c.t['mismatch']}: {inv_qty - qty} × {price:,.2f} = {diff:,.2f} {c.cur}",
                   30, "bold", c.C["bad"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.5, (tab.row_box(2)[1]) / c.H)


def tpl_duplicates(c: Ctx, p):
    rng = c.rng
    vs = VENDORS[c.dl]
    rows = []
    dup_v = vs[rng.randrange(len(vs))]
    dup_amt = _amount(rng, 4000, 26000, 5) + 0.0
    base_day = rng.randint(3, 12)
    for i in range(7):
        v = vs[(i * 3) % len(vs)]
        amt = _amount(rng, 900, 30000, 5) + 0.0
        rows.append([f"{base_day + i:02d}/11", v, amt])
    rows[2] = [f"{base_day + 2:02d}/11", dup_v, dup_amt]
    rows[5] = [f"{base_day + 5:02d}/11", dup_v, dup_amt]
    page = Page(c, f"{c.t['payments']} · {c.cur}")
    small = not c.tall
    tab = Table(page, [dict(label=c.t["date"], w=0.18), dict(label=c.t["vendor"], w=0.52),
                       dict(label=c.t["amount"], w=0.30, kind="num", dec=2)],
                [dict(cells=r) for r in rows], page.body_y, row_h=58 if small else 88, size=24 if small else 31,
                start=0.5, stagger=0.08)
    page.finish(tab.end_y() + c.px(90))
    t_h = 0.5 + 7 * 0.08 + 0.4

    def body(img, t):
        for i in (2, 5):
            highlighter(img, tab.row_box(i), c.C["bad"], prog(t, t_h + (0.3 if i == 5 else 0), 0.4), 0.18, c.rtl)
        tab.draw(img, t, [(2, 2, "x", t_h + 0.5), (5, 2, "x", t_h + 0.7)])
        d = ImageDraw.Draw(img)
        k = ease_out(prog(t, t_h + 0.9, 0.3))
        if k > 0:
            c.text(d, page.inner[0], tab.end_y() + c.px(60), f"{c.t['dup']}: {dup_v} · {dup_amt:,.2f}", 28, "bold",
                   c.C["bad"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.5, tab.row_box(3)[1] / c.H)


def tpl_variance(c: Ctx, p):
    rng = c.rng
    labels = {"en": ["Salaries", "Rent", "Travel", "IT", "Marketing"],
              "fr": ["Salaires", "Loyers", "Déplacements", "Informatique", "Marketing"],
              "ar": ["الرواتب", "الإيجار", "السفر", "المعلوماتية", "التسويق"]}[c.dl]
    budget = [_amount(rng, 40000, 120000, 1000) for _ in labels]
    actual = [int(b * rng.uniform(0.93, 1.06)) for b in budget]
    flag = int(p.get("flag", 2)) % len(labels)
    actual[flag] = int(budget[flag] * 1.34)
    page = Page(c, f"{c.t['bva']} · {c.cur}")
    ix0, iy0, ix1, iy1 = page.inner
    top = page.body_y + c.px(40)
    bottom = min(iy1 - c.px(150), top + c.px(980))
    page.finish(bottom + c.px(90))
    lab_w = c.px(240)
    chart_x0 = ix0 + lab_w
    mx = max(max(budget), max(actual)) * 1.1
    n = len(labels)
    band = (bottom - top) / n
    bh = band * 0.28

    def body(img, t):
        d = ImageDraw.Draw(img)
        for i in range(n):
            y = top + band * i + band * 0.18
            k = ease_out(prog(t, 0.5 + i * 0.1, 0.5))
            if k <= 0:
                continue
            c.text(d, ix0, y + bh, labels[i], 25, "semibold", c.C["ink"], "start", "m")
            for j, (val, col) in enumerate(((budget[i], c.C["rule"]), (actual[i], c.C["bad"] if i == flag else c.accent))):
                w = (ix1 - chart_x0 - c.px(120)) * (val / mx) * k
                yy = y + j * (bh + c.px(6))
                lx0, lx1 = chart_x0, chart_x0 + w
                if c.rtl:
                    lx0, lx1 = c.X(lx1), c.X(lx0)
                d.rounded_rectangle((lx0, yy, lx1, yy + bh), c.px(6), fill=col)
            var = (actual[i] - budget[i]) / budget[i]
            kv = prog(t, 1.2 + i * 0.08, 0.3)
            if kv > 0:
                s = f"{var:+.0%}"
                c.text(d, ix1, y + bh, s, 27, "monobold", c.C["bad"] if i == flag else c.C["sub"], "end", "m")
        # legend
        ly = bottom + c.px(50)
        d.rounded_rectangle((c.X(ix0, c.px(30)), ly - c.px(10), c.X(ix0, c.px(30)) + c.px(30), ly + c.px(10)), c.px(4), fill=c.C["rule"])
        c.text(d, ix0 + c.px(42), ly, c.t["budget"], 23, "medium", c.C["sub"], "start", "m")
        x2 = ix0 + c.px(42) + c.measure(c.t["budget"], 23)[0] + c.px(40)
        d.rounded_rectangle((c.X(x2, c.px(30)), ly - c.px(10), c.X(x2, c.px(30)) + c.px(30), ly + c.px(10)), c.px(4), fill=c.accent)
        c.text(d, x2 + c.px(42), ly, c.t["actual"], 23, "medium", c.C["sub"], "start", "m")
        y = top + band * flag + band * 0.18
        k = prog(t, 1.9, 0.45)
        if k > 0:
            ex = c.X(ix1 - c.px(40))
            red_circle(d, (ex - c.px(60), y - c.px(6), ex + c.px(60), y + bh * 2 + c.px(16)), c.C["bad"], k, max(3, c.px(4)))
        page.signoff(d, t)

    return page, body, (0.5, (top + band * flag) / c.H)


def tpl_risk_heatmap(c: Ctx, p):
    rng = c.rng
    names = {"en": ["Fraud", "Cyber", "Liquidity", "Compliance", "Vendor"],
             "fr": ["Fraude", "Cyber", "Liquidité", "Conformité", "Fournisseurs"],
             "ar": ["الاحتيال", "الأمن السيبراني", "السيولة", "الامتثال", "الموردون"]}[c.dl]
    pos = [(4, 5), (5, 4), (3, 3), (2, 4), (3, 2)]
    page = Page(c, c.t["heat"])
    ix0, iy0, ix1, iy1 = page.inner
    gsz = min(ix1 - ix0 - c.px(60), (iy1 - page.body_y) - c.px(220))
    g0x = ix0 + c.px(60) + ((ix1 - ix0 - c.px(60)) - gsz) / 2
    g0y = page.body_y + c.px(20)
    cell = gsz / 5
    page.finish(g0y + gsz + c.px(80))

    def heat(i, j):
        v = (i + j) / 8.0
        lo, mid, hi = hexrgb("#4caf7a"), hexrgb("#f2c14e"), hexrgb("#d9483b")
        return mix(lo, mid, v * 2) if v < 0.5 else mix(mid, hi, (v - 0.5) * 2)

    def body(img, t):
        d = ImageDraw.Draw(img)
        for i in range(5):
            for j in range(5):
                k = ease_out(prog(t, 0.45 + (i + j) * 0.04, 0.3))
                if k <= 0:
                    continue
                x = g0x + j * cell
                y = g0y + (4 - i) * cell
                col = heat(i, j)
                col = mix(c.C["card"], col, 0.55 * k)
                px0 = x
                d.rounded_rectangle((px0 + c.px(3), y + c.px(3), px0 + cell - c.px(3), y + cell - c.px(3)), c.px(8), fill=col)
        f24 = c.font(24, "semibold")
        kw = dict(direction="rtl", language="ar") if c.rtl else {}
        d.text((g0x, g0y + gsz + c.px(46)), f"{c.t['likelihood']} →" if not c.rtl else f"→ {c.t['likelihood']}",
               font=f24, fill=c.C["sub"], anchor="lm", **kw)
        d.text((g0x + gsz, g0y + gsz + c.px(46)), f"↑ {c.t['impact']}", font=f24, fill=c.C["sub"], anchor="rm", **kw)
        for n, ((li, im), name) in enumerate(zip(pos, names)):
            k = prog(t, 1.0 + n * 0.18, 0.4)
            if k <= 0:
                continue
            cx = g0x + (li - 0.5) * cell
            cy = g0y + (5 - im + 0.5) * cell
            px_ = cx
            r = cell * 0.17 * back_out(k)
            d.ellipse((px_ - r, cy - r, px_ + r, cy + r), fill=c.C["ink"])
            if k > 0.6:
                kw = dict(direction="rtl", language="ar") if is_ar(name) else {}
                d.text((cx, cy + cell * 0.32), name, font=c.font(19, "semibold"), fill=c.C["ink"], anchor="mm", **kw)
        page.signoff(d, t)

    return page, body, (0.62, (g0y + cell) / c.H)


def tpl_ai_chat(c: Ctx, p):
    """A prompt typed, then the answer appearing line by line. Text follows the reel's language."""
    lang = c.lang
    prompt = p.get("prompt") or {
        "en": "Review these 1,248 payments and flag duplicates, round amounts and weekend postings.",
        "fr": "Analyse ces 1 248 paiements et signale les doublons, montants ronds et écritures du week-end.",
        "ar": "راجع هالـ 1,248 دفعة وطلعلي التكرار والمبالغ المدورة والقيود يلي انعملت بالويكند."}[lang]
    answer = p.get("answer") or {
        "en": ["3 possible duplicates (same vendor, amount, 2 days apart)", "14 round-amount payments above 10,000",
               "6 entries posted on a Sunday night", "Next step: pull support for these 23 items"],
        "fr": ["3 doublons possibles (même fournisseur, même montant)", "14 paiements ronds au-delà de 10 000",
               "6 écritures passées un dimanche soir", "Étape suivante : demander les justificatifs des 23 éléments"],
        "ar": ["3 دفعات مكررة محتملة (نفس المورد ونفس المبلغ)", "14 دفعة بمبالغ مدورة فوق 10,000",
               "6 قيود انعملت ليلة الأحد", "الخطوة الجاية: طلب المستندات لهالـ 23 بند"]}[lang]
    if isinstance(answer, str):
        answer = [a.strip() for a in answer.split("\n") if a.strip()][:5]
    rtl_ui = lang == "ar"
    c2 = Ctx((c.W, c.H), lang=lang, doc_lang="ar" if rtl_ui else c.dl, accent="#%02x%02x%02x" % c.accent[:3],
             theme="dark" if p.get("theme") != "paper" else "paper", seed=3, title=c.title)
    page = Page(c2, "AI · " + (c2.t["sheet"]), kicker=False)
    ix0, iy0, ix1, iy1 = page.inner
    small = not c.tall
    fs = 25 if small else 33
    p_lines = c2.wrap(prompt, fs, "medium", (ix1 - ix0) * 0.78, 4)
    a_lines = [c2.wrap("• " + a if not rtl_ui else a, fs - 1, "medium", (ix1 - ix0) * 0.84, 2) for a in answer]
    lh = c2.px(fs * 1.5)
    total_chars = sum(len(x) for x in p_lines)
    n_ans_lines = sum(len(x) for x in a_lines)
    page.finish(page.body_y + c2.px(10) + len(p_lines) * lh + c2.px(36) + c2.px(34) + n_ans_lines * lh + c2.px(36)
                + (len(a_lines) - 1) * c2.px(8) - c2.px(60))

    def body(img, t):
        d = ImageDraw.Draw(img)
        y = page.body_y + c2.px(10)
        # user bubble (end side)
        typed = int(total_chars * ease(prog(t, 0.45, 1.0)))
        bw = (ix1 - ix0) * 0.84
        bh = len(p_lines) * lh + c2.px(36)
        bx_l = ix1 - bw
        bx = c2.X(bx_l, bw)
        d.rounded_rectangle((bx, y, bx + bw, y + bh), c2.px(22), fill=c2.accent)
        shown = typed
        for i, ln in enumerate(p_lines):
            seg = ln[:max(0, shown)]
            shown -= len(ln)
            if seg:
                c2.text(d, bx_l + c2.px(24), y + c2.px(18) + i * lh + lh / 2, seg, fs, "medium", (255, 255, 255, 255),
                        "start", "m")
        y += bh + c2.px(34)
        # thinking dots then answer bubble
        if t > 1.55:
            n_ans = sum(len(x) for x in a_lines)
            ah = n_ans * lh + c2.px(36) + (len(a_lines) - 1) * c2.px(8)
            aw = (ix1 - ix0) * 0.92
            ax_l = ix0
            ax = c2.X(ax_l, aw)
            k = ease_out(prog(t, 1.55, 0.3))
            d.rounded_rectangle((ax, y, ax + aw, y + ah * k), c2.px(22), fill=c2.C["head"])
            yy = y + c2.px(18)
            for j, lines in enumerate(a_lines):
                kk = ease_out(prog(t, 1.75 + j * 0.28, 0.3))
                for ln in lines:
                    if kk > 0:
                        col = c2.C["ink"] if j < len(a_lines) - 1 else c2.accent
                        c2.text(d, ax_l + c2.px(24), yy + lh / 2 + (1 - kk) * c2.px(10), ln, fs - 1, "medium", col,
                                "start", "m")
                    yy += lh
                yy += c2.px(8)
        elif t > 1.3:
            for k in range(3):
                a = 0.4 + 0.6 * (0.5 + 0.5 * math.sin((t * 9) - k))
                cx = c2.X(ix0 + c2.px(40) + k * c2.px(30))
                d.ellipse((cx - c2.px(8), y + c2.px(20), cx + c2.px(8), y + c2.px(36)), fill=mix(c2.C["card"], c2.C["sub"], a))

    page.c = c2
    return page, body, (0.5, 0.42)


def tpl_checklist(c: Ctx, p):
    steps = p.get("steps") or {
        "en": ["Understand the process", "Assess the risks", "Test key controls", "Sample and vouch", "Report findings"],
        "fr": ["Comprendre le processus", "Évaluer les risques", "Tester les contrôles clés", "Échantillonner et pointer",
               "Rédiger les constats"],
        "ar": ["فهم العملية", "تقييم المخاطر", "اختبار الضوابط الرئيسية", "سحب العينة والتحقق من المستندات",
               "كتابة الملاحظات"]}[c.dl]
    steps = [str(s)[:60] for s in steps][:6]
    page = Page(c, c.t["program"])
    ix0, iy0, ix1, iy1 = page.inner
    small = not c.tall
    rh = c.px(84 if small else 132)
    y0 = page.body_y + c.px(10)
    page.finish(y0 + len(steps) * rh + c.px(10))
    done = int(p.get("done", len(steps)))

    def body(img, t):
        d = ImageDraw.Draw(img)
        for i, s in enumerate(steps):
            k = ease_out(prog(t, 0.5 + i * 0.14, 0.3))
            if k <= 0:
                continue
            y = y0 + i * rh + (1 - k) * c.px(14)
            bs = c.px(40)
            bx = c.X(ix0, bs)
            d.rounded_rectangle((bx, y + rh / 2 - bs / 2, bx + bs, y + rh / 2 + bs / 2), c.px(8), outline=c.C["sub"], width=c.px(3))
            c.text(d, ix0 + bs + c.px(24), y + rh / 2, f"{i + 1}. {s}", 35 if not small else 26, "semibold", c.C["ink"], "start", "m")
            if i < done:
                kt = prog(t, 1.1 + i * 0.22, 0.3)
                if kt > 0:
                    tick(d, bx + bs / 2, y + rh / 2, c.px(14), c.C["ok"], "ok", ease_out(kt), c.px(5))
            d.line((ix0, y + rh, ix1, y + rh), fill=c.C["rule"], width=c.px(2))
        page.signoff(d, t)

    return page, body, (0.5, 0.45)


def tpl_kpi(c: Ctx, p):
    """One big number that counts up, with what it means."""
    value = p.get("value", 25)
    try:
        value = float(str(value).replace(",", ""))
    except Exception:
        value = 25.0
    unit = p.get("unit") or c.t["kpi_unit"]
    label = p.get("label") or {"en": "saved each month on reconciliations", "fr": "gagnées chaque mois sur les rapprochements",
                               "ar": "توفير كل شهر على التسويات"}[c.lang]
    before = p.get("before")
    after = p.get("after")
    c2 = Ctx((c.W, c.H), lang=c.lang, doc_lang="ar" if c.lang == "ar" else c.dl,
             accent="#%02x%02x%02x" % c.accent[:3], theme=p.get("theme", "dark"), seed=1, title=c.title)
    page = Page(c2, "", kicker=False)
    ix0, iy0, ix1, iy1 = page.inner
    cy = (iy0 + iy1) / 2

    def body(img, t):
        d = ImageDraw.Draw(img)
        k = ease_out(prog(t, 0.5, 1.2))
        v = value * k
        s = f"{v:,.0f}" if value >= 10 or value == int(value) else f"{v:,.1f}"
        f = c2.font(210, "monobold")
        d.text((c2.W / 2, cy - c2.px(90)), s, font=f, fill=c2.accent, anchor="mm")
        kk = ease_out(prog(t, 0.9, 0.4))
        if kk > 0:
            kw = dict(direction="rtl", language="ar") if is_ar(unit) else {}
            d.text((c2.W / 2, cy + c2.px(60)), str(unit), font=c2.font(56, "bold"), fill=c2.C["ink"], anchor="mm", **kw)
            lines = c2.wrap(label, 36, "medium", ix1 - ix0 - c2.px(40), 2)
            for i, ln in enumerate(lines):
                kw = dict(direction="rtl", language="ar") if is_ar(ln) else {}
                d.text((c2.W / 2, cy + c2.px(150) + i * c2.px(52)), ln, font=c2.font(36, "medium"), fill=c2.C["sub"],
                       anchor="mm", **kw)
        if before and after:
            kb = ease_out(prog(t, 1.5, 0.4))
            if kb > 0:
                s2 = f"{before}  →  {after}"
                kw = dict(direction="rtl", language="ar") if is_ar(s2) else {}
                d.text((c2.W / 2, cy + c2.px(300)), s2, font=c2.font(40, "bold"), fill=c2.C["ink"], anchor="mm", **kw)

    page.c = c2
    return page, body, (0.5, 0.5)


def tpl_cash_forecast(c: Ctx, p):
    rng = c.rng
    months = {"en": "J F M A M J J A S O N D".split(), "fr": "J F M A M J J A S O N D".split(),
              "ar": ["ك2", "شباط", "آذار", "نيسان", "أيار", "حزيران", "تموز", "آب", "أيلول", "ت1", "ت2", "ك1"]}[c.dl]
    base = _amount(rng, 180000, 260000, 1000)
    act, fc = [], []
    for i in range(12):
        v = base * (1 + 0.025 * i) * (1 + 0.08 * math.sin(i / 11 * math.pi * 2 + 0.6)) * rng.uniform(0.985, 1.015)
        act.append(v)
        fc.append(v)
    cut = 8
    page = Page(c, f"{c.t['forecast']} · {c.cur}")
    ix0, iy0, ix1, iy1 = page.inner
    top = page.body_y + c.px(60)
    bottom = min(iy1 - c.px(170), top + c.px(900))
    page.finish(bottom + c.px(110))
    lo, hi = min(act + fc) * 0.92, max(act + fc) * 1.05

    def pt(i, val):
        x = ix0 + c.px(20) + (ix1 - ix0 - c.px(40)) * i / 11
        y = bottom - (bottom - top) * (val - lo) / (hi - lo)
        return (x, y)

    def body(img, t):
        d = ImageDraw.Draw(img)
        for g in range(5):
            y = top + (bottom - top) * g / 4
            d.line((ix0, y, ix1, y), fill=c.C["rule"], width=c.px(2))
            val = hi - (hi - lo) * g / 4
            c.num(d, ix1, y - c.px(16), round(val / 1000) , 20, "mono", c.C["sub"])
        c.text(d, ix1 - c.px(70), top - c.px(44), "k", 20, "mono", c.C["sub"], "end", "m")
        k = ease(prog(t, 0.5, 1.3))
        n_act = 1 + int((cut) * k)
        pts = [pt(i, act[i]) for i in range(min(cut + 1, n_act))]
        if len(pts) > 1:
            d.line(pts, fill=c.C["ink"], width=c.px(6), joint="curve")
        kf = ease(prog(t, 1.6, 0.8))
        if kf > 0:
            # forecast range widens with time
            band = []
            for i in range(cut, 12):
                w = (i - cut) / (11 - cut) * 0.06 * kf
                band.append((pt(i, fc[i] * (1 + w)), pt(i, fc[i] * (1 - w))))
            poly = [b[0] for b in band] + [b[1] for b in band[::-1]]
            lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(lay).polygon(poly, fill=c.accent[:3] + (40,))
            img.alpha_composite(lay)
            d = ImageDraw.Draw(img)
            n_fc = cut + 1 + int((11 - cut) * kf)
            fpts = [pt(i, fc[i] if i > cut else act[i]) for i in range(cut, min(12, n_fc))]
            for a_, b_ in zip(fpts[:-1], fpts[1:]):
                # dashed forecast line
                for s in range(6):
                    if s % 2 == 0:
                        x0 = a_[0] + (b_[0] - a_[0]) * s / 6
                        y0 = a_[1] + (b_[1] - a_[1]) * s / 6
                        x1 = a_[0] + (b_[0] - a_[0]) * (s + 1) / 6
                        y1 = a_[1] + (b_[1] - a_[1]) * (s + 1) / 6
                        d.line((x0, y0, x1, y1), fill=c.accent, width=c.px(6))
        for i, m in enumerate(months):
            x, _ = pt(i, lo)
            kw = dict(direction="rtl", language="ar") if is_ar(m) else {}
            d.text((x, bottom + c.px(40)), m, font=c.font(18 if c.dl == "ar" else 22, "medium"), fill=c.C["sub"], anchor="mm", **kw)
        ly = bottom + c.px(100)
        d.line((c.X(ix0), ly, c.X(ix0 + c.px(40)), ly), fill=c.C["ink"], width=c.px(6))
        c.text(d, ix0 + c.px(56), ly, c.t["act"], 23, "medium", c.C["sub"], "start", "m")
        x2 = ix0 + c.px(56) + c.measure(c.t["act"], 23)[0] + c.px(40)
        d.line((c.X(x2), ly, c.X(x2 + c.px(40)), ly), fill=c.accent, width=c.px(6))
        c.text(d, x2 + c.px(56), ly, c.t["fc"], 23, "medium", c.C["sub"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.6, 0.45)


def tpl_sod(c: Ctx, p):
    users = {"en": ["Rana K.", "Ziad M.", "Maya S.", "Karim H."], "fr": ["Rana K.", "Ziad M.", "Maya S.", "Karim H."],
             "ar": ["رنا ك.", "زياد م.", "مايا س.", "كريم ح."]}[c.dl]
    duties = [c.t["request"], c.t["approve"], c.t["pay"], c.t["record"]]
    grid = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [1, 1, 0, 0]]
    conflicts = {(2, 2), (2, 3), (3, 0), (3, 1)}
    page = Page(c, c.t["sod"])
    small = not c.tall
    rows = [dict(cells=[u, "", "", "", ""]) for u in users]
    tab = Table(page, [dict(label=c.t["user"], w=0.28)] + [dict(label=dd, w=0.18) for dd in duties], rows,
                page.body_y, row_h=78 if small else 116, size=22 if small else 29, start=0.5, stagger=0.1)
    page.finish(tab.end_y() + c.px(90))

    def body(img, t):
        for i in (2, 3):
            highlighter(img, tab.row_box(i), c.C["bad"], prog(t, 1.9 + (i - 2) * 0.2, 0.4), 0.14, c.rtl)
        tab.draw(img, t)
        d = ImageDraw.Draw(img)
        for i in range(4):
            for j in range(4):
                if not grid[i][j]:
                    continue
                k = prog(t, 0.9 + (i * 4 + j) * 0.05, 0.25)
                if k <= 0:
                    continue
                cx, cy = tab.cell_center(i, j + 1)
                r = c.px(16) * back_out(k)
                col = c.C["bad"] if (i, j) in conflicts else c.C["ok"]
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
        k = ease_out(prog(t, 2.3, 0.3))
        if k > 0:
            c.text(d, page.inner[0], tab.end_y() + c.px(60), f"{c.t['conflict']}: 2", 30, "bold", c.C["bad"], "start", "m")
        page.signoff(d, t)

    return page, body, (0.5, tab.row_box(2)[1] / c.H)


def tpl_spreadsheet(c: Ctx, p):
    """Spreadsheet with a formula typed in the bar and a column of results filling in."""
    rng = c.rng
    vs = VENDORS["en" if c.dl == "ar" else c.dl]
    formula = p.get("formula") or '=IF(COUNTIFS(B:B,B2,C:C,C2)>1,"Check","")'
    rows = []
    for i in range(8):
        v = vs[i % len(vs)]
        amt = _amount(rng, 900, 30000, 5)
        rows.append([f"{i + 2}", v, amt, ""])
    rows[3][1], rows[3][2] = rows[6][1], rows[6][2]
    flagged = {3, 6}
    c2 = Ctx((c.W, c.H), lang=c.lang, doc_lang="en" if c.dl == "ar" else c.dl, accent="#%02x%02x%02x" % c.accent[:3],
             theme="paper", seed=2, title=c.title)
    page = Page(c2, c2.t["sheet"] + ".xlsx", kicker=False)
    small = not c.tall
    fy = page.body_y
    tab = Table(page, [dict(label="#", w=0.08), dict(label="B", w=0.46), dict(label="C", w=0.24, kind="num"),
                       dict(label="D", w=0.22)], [dict(cells=r) for r in rows], fy + c2.px(96),
                row_h=56 if small else 80, size=23 if small else 29, start=0.4, stagger=0.05)
    page.finish(tab.end_y() + c.px(80))
    chk = {"en": "Check", "fr": "Vérifier"}.get(c2.dl, "Check")

    def body(img, t):
        d = ImageDraw.Draw(img)
        ix0, _, ix1, _ = page.inner
        d.rounded_rectangle((ix0, fy, ix1, fy + c2.px(66)), c2.px(10), fill=c2.C["head"])
        d.text((ix0 + c2.px(18), fy + c2.px(33)), "fx", font=c2.font(26, "monobold"), fill=c2.accent, anchor="lm")
        n = int(len(formula) * ease(prog(t, 0.5, 1.0)))
        fs = 24 if len(formula) < 40 else 20
        d.text((ix0 + c2.px(70), fy + c2.px(33)), formula[:n] + ("|" if n < len(formula) and int(t * 4) % 2 == 0 else ""),
               font=c2.font(fs, "mono"), fill=c2.C["ink"], anchor="lm")
        tab.draw(img, t)
        for i in range(len(rows)):
            k = prog(t, 1.6 + i * 0.06, 0.2)
            if k > 0 and i in flagged:
                bx = tab.row_box(i)
                highlighter(img, bx, c2.C["hl"], k, 0.45)
                d2 = ImageDraw.Draw(img)
                cx, cy = tab.cell_center(i, 3)
                d2.text((cx, cy), chk, font=c2.font(25, "bold"), fill=c2.C["bad"], anchor="mm")
        k = ease_out(prog(t, 2.2, 0.3))
        if k > 0:
            ImageDraw.Draw(img).text((ix0, tab.end_y() + c2.px(50)), f"2 {c2.t['flagged']}", font=c2.font(28, "bold"),
                                     fill=c2.C["bad"], anchor="lm")

    page.c = c2
    return page, body, (0.5, (fy + c2.px(200)) / c.H)


def tpl_quote(c: Ctx, p):
    """The words being said, set big on the brand colour, word by word. Fits any topic, so it is the safe
    choice when a weak camera moment needs covering and nothing else matches."""
    text = " ".join(str(p.get("text") or c.title or "").split())[:140]
    lang_ar = is_ar(text)
    c2 = Ctx((c.W, c.H), lang=c.lang, doc_lang="ar" if lang_ar else c.dl, accent="#%02x%02x%02x" % c.accent[:3],
             theme=p.get("theme", "dark"), seed=1, title="")
    page = Page(c2, "", kicker=False)
    ix0, iy0, ix1, iy1 = page.inner
    size = 74 if c.tall else 54
    lines = c2.wrap(text, size, "bold", ix1 - ix0 - c2.px(30), 5)
    while len(lines) > 4 and size > 40:
        size -= 6
        lines = c2.wrap(text, size, "bold", ix1 - ix0 - c2.px(30), 5)
    lh = c2.px(size * 1.35)
    total = sum(len(l.split()) for l in lines) or 1
    y0 = (iy0 + iy1) / 2 - lh * len(lines) / 2

    def body(img, t):
        d = ImageDraw.Draw(img)
        shown = int(total * ease(prog(t, 0.35, 1.1)) + 0.999)
        k = 0
        for i, ln in enumerate(lines):
            ws = ln.split()
            part = " ".join(ws[:max(0, min(len(ws), shown - k))])
            k += len(ws)
            if part:
                kw = dict(direction="rtl", language="ar") if is_ar(part) else {}
                x = ix1 if lang_ar else ix0
                d.text((x, y0 + i * lh), part, font=c2.font(size, "bold"), fill=c2.C["ink"] if i % 2 == 0 else c2.accent,
                       anchor="ra" if lang_ar else "la", **kw)
        ku = ease_out(prog(t, 0.2, 0.5))
        uw = c2.px(140) * ku
        ux = ix1 - uw if lang_ar else ix0
        d.rounded_rectangle((ux, y0 - c2.px(40), ux + uw, y0 - c2.px(30)), c2.px(5), fill=c2.accent)

    page.c = c2
    return page, body, (0.5, 0.5)


TEMPLATES = {
    "trial_balance": tpl_trial_balance, "journal_entry": tpl_journal_entry, "bank_rec": tpl_bank_rec,
    "sampling": tpl_sampling, "control_matrix": tpl_control_matrix, "finding": tpl_finding,
    "three_way_match": tpl_three_way_match, "duplicates": tpl_duplicates, "variance": tpl_variance,
    "risk_heatmap": tpl_risk_heatmap, "ai_chat": tpl_ai_chat, "checklist": tpl_checklist, "kpi": tpl_kpi,
    "cash_forecast": tpl_cash_forecast, "sod": tpl_sod, "spreadsheet": tpl_spreadsheet, "quote": tpl_quote,
}

# What each screen is for, in words the planner (AI or keyword matcher) can use.
CATALOG = {
    "trial_balance": "trial balance, ledger balances, debits equal credits, financial statements, closing, accounts",
    "journal_entry": "journal entries, manual or unusual entries, management override, posting, adjustments, JE testing",
    "bank_rec": "bank reconciliation, cash, bank statement, reconciling items, month-end close",
    "sampling": "audit sampling, sample size, selecting items, population, testing a sample, vouching",
    "control_matrix": "internal controls, risk and control matrix (RACM), control testing, control effectiveness",
    "finding": "audit finding, observation, report, recommendation, condition criteria cause effect, issue rating",
    "three_way_match": "purchase order, goods received, invoice matching, procurement, accounts payable",
    "duplicates": "duplicate payments, duplicate invoices, payment register, data analytics, red flags, fraud",
    "variance": "budget versus actual, variance analysis, overspending, management accounts, KPIs",
    "risk_heatmap": "risk assessment, risk register, likelihood and impact, enterprise risk, audit planning",
    "ai_chat": "using AI or ChatGPT or Claude, prompting, asking AI to review data, automation of audit work",
    "checklist": "audit program, steps, process, how to do something, framework, phases",
    "kpi": "a single striking number: hours saved, percent, cost, days to hours, time saved",
    "cash_forecast": "cash flow forecast, liquidity, projections, treasury, forecasting",
    "sod": "segregation of duties, access rights, conflicting roles, approvals, user access review",
    "spreadsheet": "Excel, spreadsheet formulas, data analysis in Excel, flagging rows, lookups",
    "quote": "any topic: the speaker's own words set big on the brand colour (give fields.text = her exact words, up to 12)",
}


# ---------------------------------------------------------------- render

def _camera(img_rgb, t, dur, focus, zoom_to=1.05, border=cv2.BORDER_REFLECT):
    """Slow push-in towards the focus point, with a breath of drift."""
    h, w = img_rgb.shape[:2]
    k = ease(t / max(dur, 1e-6))
    z = 1.0 + (zoom_to - 1.0) * k
    fx, fy = focus
    cx = w / 2 + (fx * w - w / 2) * 0.35 * k
    cy = h / 2 + (fy * h - h / 2) * 0.35 * k
    cx += math.sin(t * 0.9) * w * 0.002
    cy += math.cos(t * 0.7) * h * 0.0015
    M = np.array([[z, 0, w / 2 - z * cx], [0, z, h / 2 - z * cy]], np.float32)
    return cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)


def build(kind, params=None, size=(1080, 1920)):
    params = dict(params or {})
    fn = TEMPLATES.get(kind)
    if fn is None:
        raise ValueError(f"unknown screen {kind}")
    c = Ctx(size, lang=params.get("lang", "en"), doc_lang=params.get("doc_lang"), accent=params.get("accent"),
            theme=params.get("theme", "paper"), seed=int(params.get("seed", 7)), currency=params.get("currency", "USD"),
            initials=params.get("initials", ""), period=params.get("period"), title=params.get("title", ""))
    page, body, focus = fn(c, params)
    if page.card_img is None:
        page.finish()
    if page.dy > 0:
        # second pass with the page moved down, so a short page sits in the middle of the frame
        c2 = Ctx(size, lang=c.lang, doc_lang=c.dl, accent="#%02x%02x%02x" % c.accent[:3], theme=params.get("theme", "paper"),
                 seed=int(params.get("seed", 7)), currency=c.cur, initials=c.initials, period=c.period, title=c.title)
        c2.y0 = page.dy
        page, body, focus = fn(c2, params)
        if page.card_img is None:
            page.finish()
        page.dy = 0
    return page, body, focus


class _Fit:
    """A tall screen shrunk to sit above the captions: the page is drawn at full size on a clear layer, then the
    headline-plus-card block is scaled into the space above the captions, over a background that carries on
    behind them. The layout stays the one designed for the full height, just smaller."""

    def __init__(self, page, size, caption_top):
        c = page.c
        W, H = size
        self.full = np.array(background(Ctx((W, H), accent="#%02x%02x%02x" % c.accent[:3], theme=c.theme_name)).convert("RGB"),
                             np.float32)
        page.base = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.y0 = max(0, int(page.top) - c.px(90))          # room for the slow push-in, so the headline is never cut
        self.y1 = min(H, int(page.card[3]) + c.px(70))
        Hc = int(H * float(caption_top))
        avail = Hc - c.px(70)
        self.k = min(1.0, avail / max(1, self.y1 - self.y0))
        self.w, self.h = int(W * self.k), int((self.y1 - self.y0) * self.k)
        self.x, self.y = (W - self.w) // 2, c.px(40) + max(0, (avail - self.h) // 2)
        self.W, self.H = W, H

    def frame(self, rgba, t, dur, focus):
        block = cv2.resize(rgba[self.y0:self.y1], (self.w, self.h), interpolation=cv2.INTER_AREA)
        fx, fy = focus
        fy = min(1.0, max(0.0, (fy * self.H - self.y0) / max(1, self.y1 - self.y0)))
        fy = 0.5 + (fy - 0.5) * 0.5
        block = _camera(block, t, dur, (fx, fy), zoom_to=1.025, border=cv2.BORDER_CONSTANT)
        a = block[..., 3:4].astype(np.float32) / 255.0
        out = self.full.copy()
        roi = out[self.y:self.y + self.h, self.x:self.x + self.w]
        roi[:] = roi * (1 - a) + block[..., :3].astype(np.float32) * a
        return out.astype(np.uint8)


def _layout(kind, params, size, caption_top=None):
    """With caption_top (fraction of the height where the captions begin), a tall screen is kept above the captions."""
    W, H = size
    page, body, focus = build(kind, params, size)
    if not caption_top or H / W <= 1.45:
        return page, body, focus, None
    return page, body, focus, _Fit(page, size, caption_top)


def still(kind, params=None, t=2.5, size=(1080, 1920), dur=3.4, caption_top=None):
    page, body, focus, fit = _layout(kind, params, size, caption_top)
    img = page.compose(t, dur, body)
    if fit is None:
        return Image.fromarray(_camera(np.array(img.convert("RGB")), t, dur, focus))
    return Image.fromarray(fit.frame(np.array(img), t, dur, focus))


def render_clip(kind, params, out_path, duration=3.4, size=(1080, 1920), fps=30, crf=19, caption_top=None):
    page, body, focus, fit = _layout(kind, params, size, caption_top)
    W, H = size
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(ffmpeg_cmd(cmd), stdin=subprocess.PIPE)
    n = int(round(duration * fps))
    last = None
    speed = max(1.0, min(1.6, 3.2 / max(duration, 0.5)))   # a short screen plays its animation faster, so it still lands
    try:
        for i in range(n):
            t = i / fps * speed
            # the animation settles by ~2.6 s; after that only the camera moves, so reuse the drawn page
            if last is None or t < 2.9:
                img = page.compose(t, duration, body)
                last = np.array(img) if fit is not None else np.array(img.convert("RGB"))
            if fit is not None:
                frame = fit.frame(last, i / fps, duration, focus)
            else:
                frame = _camera(last, i / fps, duration, focus)    # the camera move keeps real time
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    return out_path
