#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KDS Platformu v3 — SEO Başlatıcı (Launcher)
===========================================
Streamlit Community Cloud uygulamasının arama motorları için eksik olan
sinyallerini ekler; arayüzü (kds_platform_v3_ui.py) hiç değiştirmeden çalıştırır:

  - /robots.txt    : geçerli robots.txt (Sitemap satırıyla)
  - /sitemap.xml   : geçerli XML site haritası
  - /google<TOKEN>.html : Google Search Console HTML dosyası doğrulaması
                     (içerik: "google-site-verification: google<TOKEN>.html");
                     TOKEN önceden bilinmeden çalışır, Search Console'un verdiği
                     dosya adı ne olursa olsun doğru gövdeyi döndürür
  - /              : HTML <head> içine title, meta description, canonical,
                     Open Graph / Twitter Card ve JSON-LD (WebApplication) ekler;
                     <html lang="tr"> yapar; viewport'taki user-scalable=no ve
                     maximum-scale=1 kısıtlarını kaldırır; varsayılan
                     <title>Streamlit</title> etiketini kaldırır.

Gereksinim: streamlit >= 1.57 (st.App / Starlette route ve middleware desteği).
Streamlit Community Cloud'da "Main file path" olarak bu dosya kullanılmalıdır.

Çalıştır:
    streamlit run kds_platform_v3.py
"""
import html as html_mod
import json
import os
import re
from pathlib import Path

import streamlit as st
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse, Response
from starlette.routing import Route

SITE_URL = "https://kds-platformu.streamlit.app/"
BASLIK = "KDS Platformu | Kalp Damar Risk, ABI/IAD ve Erken Teşhis Analizi"
# Meta description (title gibi kesilmemesi için ~160 karakter)
ACIKLAMA = (
    "KDS Platformu; VKİ, Life's Essential 8, SCORE2, ABI/IAD ve genetik risk ile "
    "kalp-damar riskini değerlendiren ücretsiz analiz aracıdır."
)
# JavaScript çalışmadan önce #root içinde görünen statik içerik (React ilk
# render'da bu içeriği değiştirir). Arama motorlarının ilk HTML'de gerçek
# başlık ve metin görmesini sağlar.
STATIK_BASLIK = "KDS Platformu: Kalp-Damar Risk, ABI/IAD ve Erken Teşhis Analizi"
STATIK_PARAGRAFLAR = [
    (
        "KDS Platformu; VKİ, Life's Essential 8, SCORE2, ABI/IAD, genetik risk ve "
        "erken teşhis biyobelirteçlerini tek panelde değerlendiren ücretsiz bir "
        "kalp-damar risk analiz aracıdır. Hasta verileriyle KDS ve ABI sonuçlarını "
        "karşılaştırır, sağlık eğrisi ve takip raporu üretir."
    ),
    (
        "Kardiyometabolik risk; kilo, bel çevresi, tansiyon, kolesterol, kan şekeri, "
        "sigara, uyku ve fiziksel aktivite gibi ölçülebilir göstergelerden "
        "hesaplanır. Platform her hastayı kendi verileriyle değerlendirir; iki test "
        "aynı yönü gösterdiğinde öncelikli tavsiyeler, farklı yön gösterdiğinde ise "
        "takip kararları sunar."
    ),
]
STATIK_ALT_BASLIK = "Platformda Neler Var?"
STATIK_MADDELER = [
    "Genel Bakış: VKİ, Life's Essential 8, SCORE2 ve ABI özet metrikleri",
    "ABI/IAD Analizi: ayak bileği-kol indeksi ve kollar arası sistolik fark hesabı",
    "Çapraz Karşılaştırma: KDS ve ABI sonuçlarının uyumu ve öncelikli tavsiyeler",
    "Erken Teşhis Paneli: HOMA-IR, hs-CRP, Lp(a), HbA1c ve aile öyküsü değerlendirmesi",
    "Sağlık Eğrisi ve Takip: zaman içinde metrik değişimi ve geçmiş test kayıtları",
    "Cinsiyet Riski: erkek ve kadınlara özel risk profilleri",
    "Tüm Hastalar: hasta tablosu, karşılaştırma grafikleri ve terim sözlüğü",
    "Yeni Hasta: kayıt formu ile anlık KDS-ABI değerlendirmesi ve öneriler",
]
STATIK_KAPANIS = (
    "Bilgilendirme amaçlıdır; klinik kararlar için hekim değerlendirmesi zorunludur."
)


def _statik_html() -> str:
    parcalar = [f"<h1>{html_mod.escape(STATIK_BASLIK)}</h1>"]
    for p in STATIK_PARAGRAFLAR:
        parcalar.append(f"<p>{html_mod.escape(p)}</p>")
    parcalar.append(f"<h2>{html_mod.escape(STATIK_ALT_BASLIK)}</h2><ul>")
    parcalar.extend(f"<li>{html_mod.escape(m)}</li>" for m in STATIK_MADDELER)
    parcalar.append("</ul>")
    parcalar.append(f"<p>{html_mod.escape(STATIK_KAPANIS)}</p>")
    icerik = "".join(parcalar)
    return (
        '<main style="font-family:system-ui,Segoe UI,Arial,sans-serif;'
        'max-width:760px;margin:3rem auto;padding:0 1.2rem;color:#1f2937;'
        'line-height:1.55">' + icerik + "</main>"
    )

def _kok_adres(request) -> str:
    """İsteğin geldiği kök adres (örn. https://kds-platformu.streamlit.app/).
    Ters vekil arkasında protokol X-Forwarded-Proto'dan alınır; yerel testte
    localhost, yayında https://kds-platformu.streamlit.app/ döner."""
    try:
        taban = str(request.base_url).rstrip("/")
        if taban.startswith(("http://", "https://")):
            host = (request.headers.get("x-forwarded-host") or request.url.hostname or "").lower()
            proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
            if host and host not in ("localhost", "127.0.0.1") and proto in ("http", "https"):
                return f"{proto}://{host}/"
            if taban.startswith("http://") and not taban.startswith(("http://localhost", "http://127.0.0.1")):
                return "https://" + taban[len("http://"):] + "/"
            return taban + "/"
    except Exception:
        pass
    return SITE_URL


def robots_metni(kok: str = SITE_URL) -> str:
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /_stcore/\n"
        f"Sitemap: {kok}sitemap.xml\n"
    )


def sitemap_metni(kok: str = SITE_URL) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url>\n    <loc>{kok}</loc>\n    <changefreq>weekly</changefreq>\n"
        "    <priority>1.0</priority>\n  </url>\n"
        "</urlset>\n"
    )

JSONLD = json.dumps({
    "@context": "https://schema.org",
    "@type": "WebApplication",
    "name": "KDS Platformu",
    "url": SITE_URL,
    "description": ACIKLAMA,
    "inLanguage": "tr",
    "applicationCategory": "HealthApplication",
    "operatingSystem": "Web",
    "isAccessibleForFree": True,
    "offers": {"@type": "Offer", "price": "0", "priceCurrency": "TRY"},
    "publisher": {
        "@type": "Organization",
        "name": "KDS Platformu",
        "url": "https://github.com/HicabiAlptekin/KDS",
    },
}, ensure_ascii=False)

# Google Search Console "HTML etiketi" doğrulaması: Streamlit Cloud gizli
# değişkenlerine (Secrets) GOOGLE_SITE_VERIFICATION = "<meta içeriği>" eklenirse
# sunucu tarafı <head>'e otomatik yazılır.
GSC_DOGRULAMA = os.environ.get("GOOGLE_SITE_VERIFICATION", "").strip()
GSC_META = (f'<meta name="google-site-verification" content="{html_mod.escape(GSC_DOGRULAMA)}" data-seo-kds="1">\n'
            if GSC_DOGRULAMA else "")

HEAD_ETIKETLERI = (
    f"<title>{BASLIK}</title>\n"
    f'<meta name="description" content="{ACIKLAMA}" data-seo-kds="1">\n'
    + GSC_META +
    f'<link rel="canonical" href="{SITE_URL}" data-seo-kds="1">\n'
    '<meta name="robots" content="index, follow" data-seo-kds="1">\n'
    f'<meta property="og:type" content="website" data-seo-kds="1">\n'
    f'<meta property="og:url" content="{SITE_URL}" data-seo-kds="1">\n'
    f'<meta property="og:title" content="{BASLIK}" data-seo-kds="1">\n'
    f'<meta property="og:description" content="{ACIKLAMA}" data-seo-kds="1">\n'
    f'<meta property="og:locale" content="tr_TR" data-seo-kds="1">\n'
    '<meta name="twitter:card" content="summary" data-seo-kds="1">\n'
    f'<meta name="twitter:title" content="{BASLIK}" data-seo-kds="1">\n'
    f'<meta name="twitter:description" content="{ACIKLAMA}" data-seo-kds="1">\n'
    f'<script type="application/ld+json" data-seo-kds="1">{JSONLD}</script>\n'
)


def _head_enjekte(html: str) -> str:
    """Streamlit'in HTML kabuğuna SEO etiketlerini ekler (idempotent)."""
    if "data-seo-kds" not in html:
        # Varsayılan <title>Streamlit</title> kalırsa arama motoru ilkini kullanabilir
        html = re.sub(r"<title>.*?</title>\s*", "", html, count=1, flags=re.I | re.S)
        if "</head>" in html:
            html = html.replace("</head>", HEAD_ETIKETLERI + "</head>", 1)
    if '<div id="root"></div>' in html:
        html = html.replace('<div id="root"></div>', '<div id="root">' + _statik_html() + "</div>", 1)
    html = re.sub(r'(<html[^>]*?)\blang="[^"]*"', r'\1lang="tr"', html, count=1, flags=re.I)
    html = re.sub(r",?\s*user-scalable=no", "", html)
    html = re.sub(r",?\s*maximum-scale=1(?:\.0)?", "", html)
    return html


class SeoHtmlMiddleware:
    """Yalnızca ana HTML yanıtını (GET /) yakalayıp <head>'i zenginleştirir."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (scope.get("type") != "http"
                or scope.get("method") != "GET"
                or scope.get("path", "/") not in ("/", "/index.html")):
            await self.app(scope, receive, send)
            return

        start = None
        chunks = []

        async def capture(message):
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self.app(scope, receive, capture)
        if start is None:
            return

        headers = list(start.get("headers", []))
        ctype = next((v.decode("latin-1") for k, v in headers if k.lower() == b"content-type"), "")
        enc = next((v.decode("latin-1") for k, v in headers if k.lower() == b"content-encoding"), "")
        body = b"".join(chunks)

        if "text/html" in ctype.lower() and not enc:
            body = _head_enjekte(body.decode("utf-8", "replace")).encode("utf-8")
            headers = [(k, v) for k, v in headers if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode("latin-1")))

        await send({**start, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})


async def robots_txt(request):
    return PlainTextResponse(robots_metni(_kok_adres(request)), media_type="text/plain; charset=utf-8")


async def sitemap_xml(request):
    return Response(sitemap_metni(_kok_adres(request)), media_type="application/xml; charset=utf-8")


async def google_dogrulama(request):
    """Google Search Console HTML dosyası doğrulaması.

    Search Console 'HTML dosyası' yönteminde google<TOKEN>.html adlı bir dosya
    ister; bu dosyanın gövdesi tam olarak 'google-site-verification: google<TOKEN>.html'
    olmalıdır. Gövde yalnızca istek yolundaki dosya adından türetildiği için
    TOKEN önceden bilinmeye gerek yoktur."""
    token = request.path_params.get("token", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", token):
        return Response("Not Found", status_code=404, media_type="text/plain; charset=utf-8")
    return Response(
        f"google-site-verification: google{token}.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


UI_DOSYASI = Path(__file__).resolve().with_name("kds_platform_v3_ui.py")

app = st.App(
    str(UI_DOSYASI),
    routes=[
        Route("/robots.txt", robots_txt),
        Route("/sitemap.xml", sitemap_xml),
        Route("/google{token}.html", google_dogrulama),
    ],
    middleware=[Middleware(SeoHtmlMiddleware)],
)

if __name__ == "__main__":
    app.run()
