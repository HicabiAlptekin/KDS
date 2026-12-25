#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KDS Platformu v3 — SEO Başlatıcı (Launcher)
===========================================
Streamlit Community Cloud uygulamasının arama motorları için eksik olan
sinyallerini ekler; arayüzü (kds_platform_v3_ui.py) hiç değiştirmeden çalıştırır:

  - /robots.txt    : geçerli robots.txt (Sitemap satırı: GitHub Pages asıl adresi)
  - /sitemap.xml   : geçerli XML site haritası (asıl adres + uygulama adresi)
  - /google<TOKEN>.html : Google Search Console HTML dosyası doğrulaması
                     (içerik: "google-site-verification: google<TOKEN>.html");
                     TOKEN önceden bilinmeden çalışır, Search Console'un verdiği
                     dosya adı ne olursa olsun doğru gövdeyi döndürür
  - /              : HTML <head> içine title, meta description, canonical,
                     Open Graph / Twitter Card ve JSON-LD (WebApplication + FAQPage)
                     ekler; <html lang="tr"> yapar; viewport'taki user-scalable=no ve
                     maximum-scale=1 kısıtlarını kaldırır; varsayılan
                     <title>Streamlit</title> etiketini kaldırır; arama motorları
                     için statik ön içerik (600+ kelime, SSS, kaynaklar, E-E-A-T,
                     tıbbi uyarı) ekler.

Adres politikası (SEO):
  - Asıl (canonical) adres: ANA_URL = https://hicabialptekin.github.io/KDS/
    (docs/ klasöründen yayımlanan ücretsiz GitHub Pages ön sayfası)
  - Uygulama adresi: UYGULAMA_URL = https://kds-platformu.streamlit.app/~/+/
  - Canonical ve og:url → ANA_URL; sitemap ve robots Sitemap satırı → ANA_URL sitemap'i.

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
UYGULAMA_URL = "https://kds-platformu.streamlit.app/~/+/"
# Sahip olunan asıl adres: docs/ klasöründen GitHub Pages ile yayımlanır (ücretsiz, özel alan adı yok).
ANA_URL = "https://hicabialptekin.github.io/KDS/"
SITEMAP_URL = ANA_URL + "sitemap.xml"
GITHUB_URL = "https://github.com/HicabiAlptekin/KDS"
SON_GUNCELLEME = "2026-12-25"
SON_GUNCELLEME_METIN = "25 Aralık 2026"

BASLIK = "KDS Platformu | Kalp Damar Risk, ABI/IAD ve Erken Teşhis Analizi"
# Meta description (title gibi kesilmemesi için ~160 karakter); landing sayfasıyla uyumlu.
ACIKLAMA = (
    "KDS Platformu; VKİ, Life's Essential 8, SCORE2, ABI/IAD ve genetik risk ile "
    "kalp-damar riskini değerlendiren ücretsiz analiz aracıdır."
)

# ---------------------------------------------------------------------------
# Statik ön içerik: JavaScript çalışmadan önce #root içinde görünen HTML.
# Arama motorları ilk HTML'de gerçek başlık, metin, SSS, kaynak ve E-E-A-T
# sinyallerini görür. docs/index.html ön sayfasıyla aynı içerik dili kullanılır.
# ---------------------------------------------------------------------------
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
        "gerekçeli takip kararları sunar."
    ),
    (
        "Amaç, kalp-damar hastalığı riskini erken ve anlaşılır biçimde görünür kılmak; "
        "sağlık çalışanlarına ve ilgilenen yetişkinlere tek ekranda bütüncül bir "
        "değerlendirme sunmaktır. Platform bir tanı cihazı değil, bilgilendirme ve "
        "karar desteği aracıdır."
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
STATIK_HESAPLAMALAR = [
    (
        "SCORE2 ile 10 yıllık risk",
        "SCORE2; yaş, cinsiyet, sigara kullanımı, sistolik kan basıncı, total kolesterol ve HDL "
        "kolesterol bilgilerini kullanarak önümüzdeki 10 yılda kalp krizi veya inme geçirme "
        "olasılığını tahmin eden risk hesabıdır. Platform bu sonucu diğer göstergelerle birlikte "
        "yorumlar.",
    ),
    (
        "ABI ve IAD (ayak bileği-kol indeksi, kollar arası fark)",
        "ABI, ayak bileğindeki sistolik tansiyonun koldaki en yüksek sistolik tansiyona bölünmesiyle "
        "hesaplanır: ABI = ayak bileği sistolik / en yüksek kol sistolik. Bacaklardaki kan akışını "
        "değerlendirir; düşük değer periferik arter hastalığı (PAH) riskine işaret eder. IAD ise iki "
        "kol arasındaki sistolik farktır; belirgin fark damar darlığı açısından uyarıcı olabilir.",
    ),
    (
        "Life's Essential 8 (LE8)",
        "Amerikan Kalp Derneği (AHA) tarafından geliştirilen sekiz temel yaşam alışkanlığını puanlayan "
        "kalp sağlığı skorudur: diyet, fiziksel aktivite, uyku, sigara, kilo, kolesterol, kan şekeri ve "
        "kan basıncı. 0-100 arasında puanlanır; yüksek puan daha iyi kalp sağlığını gösterir.",
    ),
    (
        "VKİ ve bel-kalça oranı (BKO)",
        "VKİ; kilo (kg) bölü boyun karesi (m²) formülüyle hesaplanır ve zayıf, normal, fazla kilolu, "
        "obez sınıflarını gösterir. Bel-kalça oranı ise karın bölgesindeki yağlanmayı değerlendirir; "
        "kalp hastalığı ve diyabet riskiyle ilişkilidir.",
    ),
    (
        "Kardiyometabolik risk ve erken teşhis",
        "HOMA-IR, hs-CRP, Lp(a), HbA1c, aile öyküsü ve OGTT gibi göstergeler; klasik risk hesabının "
        "ötesinde gizli insülin direncini, damar iltihabını ve kalıtsal riski görünür kılar.",
    ),
]
# Sık sorulan sorular: hem görünür HTML'e hem FAQPage JSON-LD'sine aynı metinle yazılır.
STATIK_SSS = [
    (
        "KDS Platformu nedir?",
        "KDS Platformu; VKİ, Life's Essential 8, SCORE2, ABI/IAD, genetik risk ve erken teşhis "
        "biyobelirteçlerini tek panelde değerlendiren ücretsiz bir kalp-damar risk analiz aracıdır. Hasta verileriyle "
        "KDS ve ABI sonuçlarını karşılaştırır, sağlık eğrisi ve takip raporu üretir.",
    ),
    (
        "SCORE2 nedir ve neyi hesaplar?",
        "SCORE2; yaş, cinsiyet, sigara kullanımı, sistolik kan basıncı, total kolesterol ve HDL kolesterol "
        "bilgilerini kullanarak önümüzdeki 10 yılda kalp krizi, inme veya kalp-damar kaynaklı ölüm riskini "
        "tahmin eden bir modeldir. Sonuç bir olasılıktır; tanı koymaz.",
    ),
    (
        "ABI/IAD nedir, nasıl hesaplanır?",
        "ABI (ayak bileği-kol indeksi), ayak bileğindeki sistolik tansiyonun koldaki en yüksek sistolik "
        "tansiyona bölünmesiyle hesaplanır: ABI = ayak bileği sistolik / en yüksek kol sistolik. 1,0-1,3 arası "
        "genellikle normal kabul edilir; 0,9'un altı periferik arter hastalığı açısından değerlendirilmelidir. IAD ise "
        "iki kol arasındaki sistolik tansiyon farkıdır.",
    ),
    (
        "Life's Essential 8 nedir?",
        "Life's Essential 8, Amerikan Kalp Derneği'nin (AHA) diyet, fiziksel aktivite, uyku, sigara, kilo, "
        "kolesterol, kan şekeri ve kan basıncı olmak üzere sekiz bileşenden oluşan kalp sağlığı skorudur. Her "
        "bileşen 0-100 arasında puanlanır ve yüksek puan daha iyi kalp sağlığını gösterir.",
    ),
    (
        "VKİ (vücut kitle indeksi) nasıl hesaplanır?",
        "VKİ, kilo (kg) değerinin boyun karesine (m²) bölünmesiyle hesaplanır. Yetişkinlerde 18,5-24,9 normal, "
        "25-29,9 fazla kilolu, 30 ve üzeri obez olarak sınıflanır. VKİ kas ile yağı ayırt etmez; bel-kalça oranı gibi "
        "ek ölçülerle birlikte yorumlanmalıdır.",
    ),
    (
        "Kardiyometabolik risk nedir?",
        "Kardiyometabolik risk; kalp-damar hastalıkları, böbrek hastalığı ve metabolik bozuklukların (obezite, "
        "insülin direnci, diyabet, hipertansiyon) birlikte ilerleme eğilimini ifade eder. Platform bu riski VKİ, bel "
        "çevresi, tansiyon, kolesterol, kan şekeri, HOMA-IR ve hs-CRP gibi göstergelerle birlikte değerlendirir.",
    ),
    (
        "KDS Platformu ücretsiz mi?",
        "Evet. KDS Platformu ücretsizdir; kredi kartı veya abonelik gerektirmez. Kötüye kullanımı önlemek için günlük "
        "kullanım hakkı sınırlıdır.",
    ),
    (
        "Sonuçlar tıbbi tanı mıdır?",
        "Hayır. KDS Platformu bilgilendirme ve karar desteği amacıyla hazırlanmıştır; tıbbi tanı koymaz, tedavi "
        "önermez ve hekim muayenesinin yerini almaz. Sonuçlarınızı mutlaka hekiminizle değerlendirin; acil "
        "şikâyetlerinizde sağlık kuruluşuna başvurun.",
    ),
    (
        "Verilerim nerede saklanır?",
        "Arayüzde girdiğiniz hasta bilgileri tarayıcı oturumunuzda işlenir; sunucuda kalıcı hasta kaydı tutulmaz. "
        "Günlük kullanım hakkını izlemek için yalnızca oturum kimliği, tarih ve kalan hak sayısı Firestore "
        "veritabanına yazılır.",
    ),
]
STATIK_KAYNAKLAR = [
    ("American Heart Association - Life's Essential 8",
     "https://www.heart.org/en/healthy-living/healthy-lifestyle/lifes-essential-8"),
    ("European Society of Cardiology - SCORE2 and SCORE2-OP calculators",
     "https://www.escardio.org/guidelines/practice-tools/cvd-prevention-toolbox/score2-and-score2-op-calculators/"),
    ("T.C. Sağlık Bakanlığı Halk Sağlığı Genel Müdürlüğü - Kardiyovasküler Risk Değerlendirmesi Kılavuzu (2025)",
     "https://hsgm.saglik.gov.tr/media/attachments/2025/06/13/kardiyovaskuler-risk-degerlendirmesi-kilavuzu.pdf"),
    ("Aboyans V ve ark. Measurement and interpretation of the ankle-brachial index: a scientific statement from the "
     "American Heart Association. Circulation. 2012;126(24):2890-2909.",
     "https://doi.org/10.1161/CIR.0b013e318276fbcb"),
    ("Lincoff AM ve ark. Semaglutide and Cardiovascular Outcomes in Obesity without Diabetes (SELECT). "
     "N Engl J Med. 2023;389(24):2221-2232.",
     "https://doi.org/10.1056/NEJMoa2307563"),
    ("KDS Platformu kaynak kodu (GitHub)", GITHUB_URL),
]
STATIK_TIBBI_UYARI = (
    "Bu sayfa ve KDS Platformu yalnızca bilgilendirme ve eğitim amaçlıdır.",
    "Sunulan hesaplamalar ve yorumlar tıbbi tavsiye değildir; tanı koymaz ve tedavi önermez. Klinik kararlar için "
    "hekim değerlendirmesi zorunludur. Göğüs ağrısı, nefes darlığı veya ani güç kaybı gibi acil belirtilerde vakit "
    "kaybetmeden 112'yi arayın ya da en yakın acil servise başvurun.",
    "Bu araç bir sağlık kuruluşu tarafından değil, bağımsız bir geliştirici tarafından sunulmaktadır.",
)
STATIK_HAKKIMIZDA = (
    "KDS Platformu, Hicabi Alptekin tarafından geliştirilen açık kaynaklı bir projedir. Kaynak kodu GitHub deposunda "
    "yayımlanır; hata bildirimi, öneri ve içerik düzeltmeleri için GitHub Issues sayfasını kullanabilirsiniz."
)
STATIK_TIBBI_DANISMAN = (
    "Tıbbi içerik danışmanı: bu sürüm için henüz atanmamıştır. İçerikler yukarıdaki yayımlanmış kılavuzlara ve "
    "uygulamanın kaynak kodundaki tanımlara dayanır. Şeffaflık gereği bu eksik açıkça belirtilmiştir."
)
STATIK_KAPANIS = (
    "Bilgilendirme amaçlıdır; klinik kararlar için hekim değerlendirmesi zorunludur."
)

# Video 1'deki "içerik derinliği + E-E-A-T" yol haritası: hedef statik HTML'de
# en az 600 görünür kelime, 3+ H2, 6+ SSS, kaynakça, güncelleme tarihi, tıbbi uyarı.


def _statik_html() -> str:
    parcalar = [f"<h1>{html_mod.escape(STATIK_BASLIK)}</h1>"]
    parcalar.extend(f"<p>{html_mod.escape(p)}</p>" for p in STATIK_PARAGRAFLAR)
    parcalar.append(f"<h2>{html_mod.escape(STATIK_ALT_BASLIK)}</h2><ul>")
    parcalar.extend(f"<li>{html_mod.escape(m)}</li>" for m in STATIK_MADDELER)
    parcalar.append("</ul>")

    parcalar.append("<h2>Hesaplama Araçları ve Metrikler</h2>")
    for baslik, aciklama in STATIK_HESAPLAMALAR:
        parcalar.append(f"<h3>{html_mod.escape(baslik)}</h3><p>{html_mod.escape(aciklama)}</p>")

    parcalar.append("<h2>Sık Sorulan Sorular</h2>")
    for soru, cevap in STATIK_SSS:
        parcalar.append(f"<h3>{html_mod.escape(soru)}</h3><p>{html_mod.escape(cevap)}</p>")

    parcalar.append("<h2>Tıbbi Uyarı ve Sorumluluk Reddi</h2>")
    parcalar.append(
        f"<p><strong>{html_mod.escape(STATIK_TIBBI_UYARI[0])}</strong> "
        f"{html_mod.escape(STATIK_TIBBI_UYARI[1])}</p>"
    )
    parcalar.append(f"<p>{html_mod.escape(STATIK_TIBBI_UYARI[2])}</p>")

    parcalar.append("<h2>Kaynaklar</h2><ul>")
    for metin, url in STATIK_KAYNAKLAR:
        parcalar.append(
            f'<li>{html_mod.escape(metin)} <a href="{html_mod.escape(url)}">{html_mod.escape(url)}</a></li>'
        )
    parcalar.append("</ul>")

    parcalar.append("<h2>Hakkımızda ve İletişim</h2>")
    parcalar.append(
        f'<p>{html_mod.escape(STATIK_HAKKIMIZDA)} '
        f'<a href="{html_mod.escape(GITHUB_URL)}/issues">GitHub Issues</a></p>'
    )
    parcalar.append(f"<p>{html_mod.escape(STATIK_TIBBI_DANISMAN)}</p>")
    parcalar.append(f"<p>Son güncelleme: {html_mod.escape(SON_GUNCELLEME_METIN)}</p>")
    parcalar.append(f"<p>{html_mod.escape(STATIK_KAPANIS)}</p>")

    icerik = "".join(parcalar)
    return (
        '<main style="font-family:system-ui,Segoe UI,Arial,sans-serif;'
        'max-width:760px;margin:3rem auto;padding:0 1.2rem;color:#1f2937;'
        'line-height:1.55">' + icerik + "</main>"
    )


def _kok_adres(request) -> str:
    """İsteğin geldiği kök adres (örn. https://kds-platformu.streamlit.app/).
    Geriye dönük uyumluluk için korunur; robots/sitemap artık sabit asıl adres
    (ANA_URL) kullanır."""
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


def robots_metni(_kok: str | None = None) -> str:
    """robots.txt: Sitemap satırı her zaman asıl adresin (GitHub Pages) sitemap'ini gösterir."""
    return (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /_stcore/\n"
        f"Sitemap: {SITEMAP_URL}\n"
    )


def sitemap_metni(_kok: str | None = None) -> str:
    """Asıl adres (landing) + uygulama adresi (/~/+/)."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        f"    <loc>{ANA_URL}</loc>\n"
        f"    <lastmod>{SON_GUNCELLEME}</lastmod>\n"
        "    <changefreq>weekly</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
        "  <url>\n"
        f"    <loc>{UYGULAMA_URL}</loc>\n"
        f"    <lastmod>{SON_GUNCELLEME}</lastmod>\n"
        "    <changefreq>weekly</changefreq>\n"
        "    <priority>0.8</priority>\n"
        "  </url>\n"
        "</urlset>\n"
    )


WEBAPP_JSONLD = {
    "@type": "WebApplication",
    "@id": ANA_URL + "#uygulama",
    "name": "KDS Platformu",
    "url": SITE_URL,
    "mainEntityOfPage": ANA_URL,
    "description": ACIKLAMA,
    "inLanguage": "tr",
    "applicationCategory": "HealthApplication",
    "operatingSystem": "Web",
    "isAccessibleForFree": True,
    "offers": {"@type": "Offer", "price": "0", "priceCurrency": "TRY"},
    "featureList": [
        "SCORE2 ile 10 yıllık kalp-damar risk hesabı",
        "ABI/IAD (ayak bileği-kol indeksi) analizi",
        "Life's Essential 8 (LE8) puanı",
        "VKİ ve bel-kalça oranı",
        "HOMA-IR, hs-CRP, Lp(a), HbA1c ve aile öyküsü değerlendirmesi",
    ],
    "dateModified": SON_GUNCELLEME,
    "author": {"@type": "Person", "name": "Hicabi Alptekin", "url": "https://github.com/HicabiAlptekin"},
    "publisher": {"@type": "Organization", "name": "KDS Platformu", "url": GITHUB_URL},
    "sameAs": [GITHUB_URL, UYGULAMA_URL],
}
FAQ_JSONLD = {
    "@type": "FAQPage",
    "@id": ANA_URL + "#sss",
    "mainEntity": [
        {"@type": "Question", "name": soru, "acceptedAnswer": {"@type": "Answer", "text": cevap}}
        for soru, cevap in STATIK_SSS
    ],
}
JSONLD = json.dumps(
    {"@context": "https://schema.org", "@graph": [WEBAPP_JSONLD, FAQ_JSONLD]},
    ensure_ascii=False,
)

# Google Search Console "HTML etiketi" doğrulaması: Streamlit Cloud gizli
# değişkenlerine (Secrets) GOOGLE_SITE_VERIFICATION = "<meta içeriği>" eklenirse
# sunucu tarafı <head>'e otomatik yazılır (GitHub Pages için ayrıca docs/ altına
# google<TOKEN>.html dosyası konmalıdır; bkz. docs/SEO-KURULUM.md).
GSC_DOGRULAMA = os.environ.get("GOOGLE_SITE_VERIFICATION", "").strip()
GSC_META = (f'<meta name="google-site-verification" content="{html_mod.escape(GSC_DOGRULAMA)}" data-seo-kds="1">\n'
            if GSC_DOGRULAMA else "")

HEAD_ETIKETLERI = (
    f"<title>{html_mod.escape(BASLIK)}</title>\n"
    f'<meta name="description" content="{html_mod.escape(ACIKLAMA)}" data-seo-kds="1">\n'
    + GSC_META +
    f'<link rel="canonical" href="{ANA_URL}" data-seo-kds="1">\n'
    '<meta name="robots" content="index, follow" data-seo-kds="1">\n'
    '<meta name="author" content="Hicabi Alptekin" data-seo-kds="1">\n'
    f'<meta property="og:type" content="website" data-seo-kds="1">\n'
    f'<meta property="og:site_name" content="KDS Platformu" data-seo-kds="1">\n'
    f'<meta property="og:url" content="{ANA_URL}" data-seo-kds="1">\n'
    f'<meta property="og:title" content="{html_mod.escape(BASLIK)}" data-seo-kds="1">\n'
    f'<meta property="og:description" content="{html_mod.escape(ACIKLAMA)}" data-seo-kds="1">\n'
    f'<meta property="og:locale" content="tr_TR" data-seo-kds="1">\n'
    '<meta name="twitter:card" content="summary" data-seo-kds="1">\n'
    f'<meta name="twitter:title" content="{html_mod.escape(BASLIK)}" data-seo-kds="1">\n'
    f'<meta name="twitter:description" content="{html_mod.escape(ACIKLAMA)}" data-seo-kds="1">\n'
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
    return PlainTextResponse(robots_metni(), media_type="text/plain; charset=utf-8")


async def sitemap_xml(request):
    return Response(sitemap_metni(), media_type="application/xml; charset=utf-8")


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
