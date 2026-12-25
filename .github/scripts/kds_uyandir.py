#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KDS Streamlit uygulamasını uyandırır ve uyanık olduğunu doğrular (ücretsiz GitHub Actions için).

Streamlit Community Cloud uygulamaları hareketsizlikte uykuya geçer ("This app has gone to sleep...").
Uyuyan uygulamada `/~/+/` alt adresleri 400 döner. Bu betik gerçek tarayıcı (Playwright/Chromium) ile
sayfayı açar, uyku sayfası görürse "Yes, get this app back up!" düğmesine tıklar ve sayfanın açılmasını bekler.
Ardından /~/+/robots.txt ve /~/+/sitemap.xml adreslerini kontrol eder.

Kullanım:
    python .github/scripts/kds_uyandir.py [--channel chrome]
Çıkış kodu 0 = uygulama uyanık ve robots/sitemap sağlıklı; 1 = doğrulanamadı.
Yerel testte `--channel chrome` sistem Chrome'u kullanır; GitHub runner'da varsayılan (Playwright Chromium) kullanılır.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

URL = "https://kds-platformu.streamlit.app/"
APP = "https://kds-platformu.streamlit.app/~/+/"
UA = "KDS-Uyanik-Tutma/1.0 (+https://github.com/HicabiAlptekin/KDS)"


def http_durum(url: str, timeout: int = 60) -> tuple[int | None, str, int]:
    istek = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(istek, timeout=timeout) as y:
            return y.status, y.headers.get("Content-Type", ""), len(y.read())
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:160], 0


def uyandir(channel: str | None) -> dict:
    uyku_baslangic = False
    tiklama = False
    baslik = ""
    uyanik = False
    with sync_playwright() as p:
        tarayici = p.chromium.launch(channel=channel, headless=True,
                                     args=["--no-first-run", "--disable-extensions"]) if channel \
            else p.chromium.launch(headless=True, args=["--no-first-run", "--disable-extensions"])
        ctx = tarayici.new_context(locale="tr-TR", user_agent=UA, viewport={"width": 1366, "height": 900})
        sayfa = ctx.new_page()
        sayfa.goto(URL, wait_until="domcontentloaded", timeout=90000)
        time.sleep(8)
        govde = sayfa.inner_text("body")[:4000].lower()
        if "gone to sleep" in govde or "zzzz" in govde:
            uyku_baslangic = True
            for etiket in ("Yes, get this app back up!", "get this app back up", "Yes"):
                try:
                    dugme = sayfa.get_by_text(etiket, exact=False).first
                    if dugme.count() > 0:
                        dugme.click(timeout=8000)
                        tiklama = True
                        break
                except Exception:  # noqa: BLE001
                    continue
        # Uygulama uyanana/görünene kadar en fazla ~150 sn bekle
        for _ in range(50):
            time.sleep(3)
            try:
                baslik = sayfa.title()
                govde = sayfa.inner_text("body")[:4000].lower()
                if "gone to sleep" not in govde and "zzzz" not in govde and "KDS Platformu" in baslik:
                    uyanik = True
                    break
            except Exception:  # noqa: BLE001
                pass
        tarayici.close()
    return {"uyku_baslangic": uyku_baslangic, "uyandirma_tiklandi": tiklama, "uyanik": uyanik, "baslik": baslik}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default=None, help="Yerel test için 'chrome' (varsayılan: Playwright Chromium)")
    args = ap.parse_args()
    durum = uyandir(args.channel or None)
    kod_r, ctype_r, _ = http_durum(APP + "robots.txt")
    kod_s, ctype_s, _ = http_durum(APP + "sitemap.xml")
    print(f"baslangic_uyku={durum['uyku_baslangic']} uyandirma_tiklandi={durum['uyandirma_tiklandi']} "
          f"uyanik={durum['uyanik']} baslik={durum['baslik']!r}")
    print(f"robots: {kod_r} {ctype_r} | sitemap: {kod_s} {ctype_s}")
    ok = (durum["uyanik"] and kod_r == 200 and "text/plain" in ctype_r
          and kod_s == 200 and "xml" in ctype_s)
    if not ok:
        print("::warning::KDS uyanik veya robots/sitemap saglikli dogrulanamadi", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
