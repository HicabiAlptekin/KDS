# -*- coding: utf-8 -*-
"""SEO sunum katmanı testleri (ağ gerektirmez).

Çalıştır:  cd D:\\kdsabııad  &&  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import py_compile
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup

KOK = Path(__file__).resolve().parents[1]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

import kds_platform_v3 as launcher  # noqa: E402

E = launcher


class HeadEnjeksiyonTesti(unittest.TestCase):
    def setUp(self):
        self.girdi = (
            '<html lang="en"><head><title>Streamlit</title>'
            '<meta name="viewport" content="width=device-width,initial-scale=1,shrink-to-fit=no,user-scalable=no">'
            '</head><body><div id="root"></div></body></html>'
        )
        self.html = E._head_enjekte(self.girdi)
        self.soup = BeautifulSoup(self.html, "html.parser")

    def test_temel_etiketler(self):
        self.assertEqual(self.soup.find("html").get("lang"), "tr")
        self.assertIn("KDS Platformu", self.soup.title.get_text())
        self.assertNotIn("<title>Streamlit</title>", self.html)
        desc = self.soup.find("meta", attrs={"name": "description"})["content"]
        self.assertGreaterEqual(len(desc), 70)
        self.assertLessEqual(len(desc), 175)
        self.assertEqual(self.soup.find("meta", attrs={"name": "robots"})["content"], "index, follow")

    def test_canonical_ve_og_asil_adresi_gosterir(self):
        self.assertEqual(self.soup.find("link", rel="canonical")["href"], E.ANA_URL)
        self.assertEqual(self.soup.find("meta", property="og:url")["content"], E.ANA_URL)
        self.assertEqual(self.soup.find("meta", property="og:title")["content"], E.BASLIK)
        self.assertNotIn("kds-platformu.streamlit.app", self.soup.find("link", rel="canonical")["href"])

    def test_viewport_yakinlastirma_kisiti_kalkar(self):
        vp = self.soup.find("meta", attrs={"name": "viewport"})["content"]
        self.assertNotIn("user-scalable=no", vp)
        self.assertNotIn("maximum-scale=1", vp)

    def test_idempotent(self):
        ikinci = E._head_enjekte(self.html)
        self.assertEqual(ikinci.count("data-seo-kds"), self.html.count("data-seo-kds"))
        self.assertEqual(ikinci.count("<h1>"), 1)

    def test_jsonld_webapp_ve_faq(self):
        ld = json.loads(self.soup.find("script", type="application/ld+json").string)
        tipler = [g["@type"] for g in ld["@graph"]]
        self.assertIn("WebApplication", tipler)
        self.assertIn("FAQPage", tipler)
        webapp = next(g for g in ld["@graph"] if g["@type"] == "WebApplication")
        self.assertEqual(webapp["dateModified"], E.SON_GUNCELLEME)
        self.assertEqual(webapp["author"]["name"], "Hicabi Alptekin")
        self.assertEqual(webapp["offers"]["price"], "0")
        faq = next(g for g in ld["@graph"] if g["@type"] == "FAQPage")
        self.assertEqual([q["name"] for q in faq["mainEntity"]], [q for q, _ in E.STATIK_SSS])
        self.assertEqual([q["acceptedAnswer"]["text"] for q in faq["mainEntity"]], [a for _, a in E.STATIK_SSS])


class StatikIcerikTesti(unittest.TestCase):
    def setUp(self):
        self.soup = BeautifulSoup(E._statik_html(), "html.parser")
        self.metin = self.soup.get_text(" ")

    def test_icerik_derinligi(self):
        self.assertGreaterEqual(len(self.metin.split()), 600, "statik HTML en az 600 kelime olmali")
        self.assertEqual(len(self.soup.find_all("h1")), 1)
        self.assertGreaterEqual(len(self.soup.find_all("h2")), 3)
        self.assertGreaterEqual(len(self.soup.find_all("h3")), 6)

    def test_sss_gorunur_metin_jsonld_ile_ayni(self):
        h3ler = [h.get_text(strip=True) for h in self.soup.find_all("h3")]
        for soru, cevap in E.STATIK_SSS:
            self.assertIn(soru, h3ler)
            self.assertIn(cevap, self.soup.get_text(" "))
        self.assertGreaterEqual(len(E.STATIK_SSS), 6)

    def test_eeat_ve_yasal_sinyaller(self):
        metin = self.metin.lower().replace("i̇", "i")
        for parca in ("Kaynaklar", "Tıbbi Uyarı", "Sorumluluk Reddi", "Hakkımızda ve İletişim",
                      "Son güncelleme", "Hicabi Alptekin", "GitHub Issues", "tanı koymaz",
                      "tıbbi tavsiye değildir", "hekim değerlendirmesi", "https://doi.org/",
                      "hsgm.saglik.gov.tr", "heart.org", "escardio.org"):
            self.assertIn(parca.lower().replace("i̇", "i"), metin, f"eksik: {parca}")
        self.assertGreaterEqual(len(E.STATIK_KAYNAKLAR), 5)
        self.assertEqual(len(self.soup.select("h2")), 6)
        self.assertIn("Hesaplama Araçları", self.metin)
        self.assertIn("kardiyometabolik", self.metin.lower())
        self.assertIn("Life's Essential 8", self.metin)


class RobotsSitemapTesti(unittest.TestCase):
    def test_robots_asil_adresin_sitemapini_gosterir(self):
        r = E.robots_metni()
        self.assertIn("User-agent: *", r)
        self.assertIn("Allow: /", r)
        self.assertIn(f"Sitemap: {E.ANA_URL}sitemap.xml", r)
        self.assertNotIn("streamlit.app", r)

    def test_sitemap_iki_adresi_listeler(self):
        kok = ET.fromstring(E.sitemap_metni())
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        loclar = [u.find("s:loc", ns).text for u in kok.findall("s:url", ns)]
        self.assertEqual(loclar, [E.ANA_URL, E.UYGULAMA_URL])
        for u in kok.findall("s:url", ns):
            self.assertEqual(u.find("s:lastmod", ns).text, E.SON_GUNCELLEME)


class DocsOnSayfaTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yol = KOK / "docs" / "index.html"
        cls.html = cls.yol.read_text(encoding="utf-8")
        cls.soup = BeautifulSoup(cls.html, "html.parser")

    def test_baslik_aciklama_canonical(self):
        self.assertEqual(self.soup.find("html").get("lang"), "tr")
        baslik = self.soup.title.get_text()
        self.assertTrue(25 <= len(baslik) <= 65, len(baslik))
        desc = self.soup.find("meta", attrs={"name": "description"})["content"]
        self.assertTrue(70 <= len(desc) <= 175, len(desc))
        self.assertEqual(self.soup.find("link", rel="canonical")["href"], E.ANA_URL)
        self.assertEqual(self.soup.find("meta", property="og:url")["content"], E.ANA_URL)
        self.assertEqual(self.soup.find("meta", attrs={"name": "robots"})["content"], "index, follow")
        self.assertEqual(self.soup.find("meta", attrs={"name": "viewport"})["content"],
                         "width=device-width, initial-scale=1")

    def test_icerik_ve_yapi(self):
        metin = self.soup.get_text(" ")
        self.assertGreaterEqual(len(metin.split()), 700)
        self.assertEqual(len(self.soup.find_all("h1")), 1)
        self.assertGreaterEqual(len(self.soup.find_all("h2")), 5)
        for anahtar in ("kalp-damar risk", "score2", "abi", "iad", "ayak bileği-kol indeksi",
                        "life's essential 8", "vki", "vücut kitle indeksi", "kardiyometabolik"):
            self.assertIn(anahtar, metin.lower())
        for kategori, desen in (
            ("kaynak", r"kaynak|referans|literatür|american heart|\baha\b|\besc\b|kılavuz"),
            ("tıbbi uyarı", r"tıbbi tavsiye değildir|doktorunuza|hekime|tanı koymaz|teşhis koymaz"),
            ("güncelleme", r"son güncelleme|güncellendi|\b20\d\d\b"),
            ("iletişim", r"hakkımızda|iletişim"),
        ):
            self.assertRegex(metin.lower().replace("i̇", "i"), desen, f"eksik E-E-A-T sinyali: {kategori}")

    def test_jsonld_faq_ve_webapp(self):
        ld = json.loads(self.soup.find("script", type="application/ld+json").string)
        tipler = {g["@type"]: g for g in ld["@graph"]}
        self.assertIn("WebApplication", tipler)
        self.assertIn("FAQPage", tipler)
        self.assertEqual(tipler["WebApplication"]["dateModified"], E.SON_GUNCELLEME)
        self.assertEqual(tipler["WebApplication"]["author"]["name"], "Hicabi Alptekin")
        faq = tipler["FAQPage"]["mainEntity"]
        self.assertGreaterEqual(len(faq), 6)
        gorunur = [(a.find("h3").get_text(strip=True), a.find("p").get_text(strip=True))
                   for a in self.soup.select("div.sss article")]
        self.assertEqual([(q["name"], q["acceptedAnswer"]["text"]) for q in faq], gorunur)

    def test_sss_launcher_ile_ayni(self):
        gorunur = [(a.find("h3").get_text(strip=True), a.find("p").get_text(strip=True))
                   for a in self.soup.select("div.sss article")]
        self.assertEqual(gorunur, list(E.STATIK_SSS))

    def test_docs_robots_ve_sitemap(self):
        robots = (KOK / "docs" / "robots.txt").read_text(encoding="utf-8")
        self.assertIn(f"Sitemap: {E.ANA_URL}sitemap.xml", robots)
        kok = ET.fromstring((KOK / "docs" / "sitemap.xml").read_text(encoding="utf-8"))
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        loclar = [u.find("s:loc", ns).text for u in kok.findall("s:url", ns)]
        self.assertEqual(loclar, [E.ANA_URL, E.UYGULAMA_URL])
        self.assertTrue((KOK / "docs" / ".nojekyll").exists())

    def test_on_sayfa_uygulamaya_baglanti_verir(self):
        linkler = [a.get("href", "") for a in self.soup.find_all("a")]
        self.assertIn(E.SITE_URL, linkler)
        self.assertGreaterEqual(sum(1 for h in linkler if h.startswith(E.SITE_URL)), 2)


class ArayuzKopruVeIsAkisiTesti(unittest.TestCase):
    def test_ui_kopru_sabitleri_launcher_ile_uyumlu(self):
        ui = (KOK / "kds_platform_v3_ui.py").read_text(encoding="utf-8")
        self.assertIn(f'var kanonik = "{E.ANA_URL}";', ui)
        self.assertIn(f'var uygulamaUrl = "{E.UYGULAMA_URL}";', ui)
        for parca in ("mainEntityOfPage", "dateModified", "Hicabi Alptekin", "Son güncelleme: 25 Aralık 2026"):
            self.assertIn(parca, ui)

    def test_github_actions_uyandirma(self):
        import yaml
        wf = (KOK / ".github" / "workflows" / "kds-uyandir.yml").read_text(encoding="utf-8")
        veri = yaml.safe_load(wf)
        self.assertIn("jobs", veri)
        tetik = veri.get("on", veri.get(True))
        self.assertIn("schedule", tetik)
        self.assertIn("workflow_dispatch", tetik)
        cron = tetik["schedule"][0]["cron"]
        self.assertRegex(cron, r"^\d+ \*/\d+ \* \* \*$")
        adimlar = veri["jobs"]["uyandir"]["steps"]
        self.assertTrue(any("kds_uyandir.py" in (s.get("run") or "") for s in adimlar))
        self.assertTrue(any("playwright install" in (s.get("run") or "") for s in adimlar))
        betik = KOK / ".github" / "scripts" / "kds_uyandir.py"
        self.assertTrue(betik.exists())
        py_compile.compile(str(betik), doraise=True)

    def test_repo_kokunde_sir_yok(self):
        # key.json gitignore'da olmali ve takip edilmemeli
        gi = (KOK / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("key.json", gi)
        self.assertIn("!docs/*.md", gi)
        self.assertIn("!docs/*.txt", gi)  # docs/robots.txt (*.txt ignore'undan muaf olmali)


if __name__ == "__main__":
    unittest.main(verbosity=2)
