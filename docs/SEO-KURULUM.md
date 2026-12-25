# KDS SEO Kurulumu ve Yayın Notları

Bu dosya, `D:\SEO` değerlendirmesindeki P0/P1 ücretsiz yol haritasının bu depoda uygulanmış hâlini
ve canlıya almak için gereken **manuel** adımları anlatır. Tüm çözümler ücretsizdir (0 TL).

## 1. Adres politikası

| Adres | Rol | Canonical |
|---|---|---|
| `https://hicabialptekin.github.io/KDS/` | **Asıl adres**: `docs/index.html` statik ön sayfası (GitHub Pages) | kendisi |
| `https://kds-platformu.streamlit.app/~/+/` | Uygulama sayfası (Streamlit) | asıl adres (konsolidasyon) |
| `https://kds-platformu.streamlit.app/` | Streamlit kök kabuğu (nginx) | JS köprüsü asıl adrese yazar |

- `kds_platform_v3.py` içindeki `ANA_URL`, `UYGULAMA_URL`, `SITEMAP_URL` sabitleri tek kaynaktır.
- `kds_platform_v3_ui.py` içindeki `_SEO_KOPRU_HTML` (kanonik + JSON-LD) bu sabitlerle aynı tutulmalıdır;
  `tests/test_seo_sunum.py` bunu denetler.
- `robots.txt` → `Sitemap: https://hicabialptekin.github.io/KDS/sitemap.xml`
- `sitemap.xml` → asıl adres (öncelik 1.0) + uygulama adresi `/~/+/` (öncelik 0.8)
- **Host kökü (kullanıcı sitesi):** GitHub Pages proje siteleri `/KDS/` altından yayımlanır; arama motorları
  `robots.txt`/`sitemap.xml` dosyalarını yalnızca alan adının **kökünde** arar. Bu yüzden `main` dalındaki
  `docs/` ile birlikte ayrı ve ücretsiz **`HicabiAlptekin/hicabialptekin.github.io`** deposu (GitHub Pages
  kullanıcı sitesi, kök `/`) oluşturuldu: `robots.txt` (→ `/KDS/sitemap.xml`), `sitemap.xml` (aynı 2 URL),
  kökü `/KDS/` adresine yönlendiren `noindex` `index.html`. Kök alan adında bu dosyalar olmadan `/KDS/`
  ön sayfası denetimde `robots.txt`/`sitemap.xml` kritiklerinden kurtulamaz (92.4 → kökle birlikte 100.0).

> Not: Ön sayfa ile uygulama sayfası aynı anahtar kelimeleri hedeflediği için uygulama sayfası canonical ile
> asıl adrese konsolide edilir; böylece anahtar kelime yamyamlığı önlenir. İleride özel alan adı alınırsa
> `ANA_URL` değiştirilip aynı adımlar tekrarlanır.

## 2. Uygulananlar (P0/P1)

| # | Yol haritası maddesi | Bu depodaki uygulama |
|---|---|---|
| P0 | Ücretsiz statik ön sayfa (asıl adres) | `docs/index.html` (1221 kelime, SSS, kaynaklar, schema, OG, canonical), `docs/robots.txt`, `docs/sitemap.xml`, `docs/.nojekyll` — GitHub Pages `/docs` kaynağı |
| P0 | Uyku sorununu gider | `.github/workflows/kds-uyandir.yml` (6 saatte bir) + `.github/scripts/kds_uyandir.py` (Playwright ile uyandırır, `/~/+/robots.txt` ve `/~/+/sitemap.xml` doğrular) |
| P0 | Canonical / robots / sitemap tutarlılığı | `kds_platform_v3.py`: `ANA_URL` tabanlı canonical + `og:url`; `robots.txt` asıl adresin sitemap'ini gösterir; `sitemap.xml` asıl adres + uygulama adresi; UI köprüsü asıl adrese işaret eder |
| P1 | Uygulama içi içerik derinliği (187 → 600+) | `STATIK_*` içerik: 5 hesaplama açıklaması, 9 SSS, 6 kaynak, tıbbi uyarı, hakkımızda — statik HTML ~960 kelime, 6 H2, 14 H3 |
| P1 | E-E-A-T paketi | Geliştirici/yazar (Hicabi Alptekin, GitHub), kaynakça (AHA LE8, ESC SCORE2, HSGM 2025 kılavuzu, Aboyans 2012, Lincoff 2023), son güncelleme tarihi (25 Aralık 2026), iletişim/geri bildirim (GitHub Issues), tıbbi uyarı; tıbbi danışman atanmadığı şeffafça yazılıdır |
| P1 | Search Console + dizinleme | Bu depoda doğrulama route'u (`/google<TOKEN>.html`) ve `GOOGLE_SITE_VERIFICATION` desteği hazır; **hesap işlemleri manuel** (aşağıya bakın) |
| P1 | Ücretsiz otorite/backlink | Depo içi: GitHub README'de ön sayfa bağlantısı; **dış paylaşımlar manuel** |
| P1 | Platformun ölçümünü düzelt | Kapsam dışı: `D:\SEO` klasöründeki ölçüm aracına aittir; bu depoda değişiklik yapılmadı |

## 3. Canlıya alma — durum ve manuel adımlar

**25 Aralık 2026 akşamı yapılanlar (otomatik/oturum içinde):**

1. ✅ **Commit + push:** `360b489 SEO: statik on sayfa, derin icerik, canonical tutarliligi, uyku kontrolu`
   (12 dosya, +1059/−43) → `origin/main`.
2. ✅ **GitHub Pages açıldı:** `main` / `/docs` → `https://hicabialptekin.github.io/KDS/` yayında (build: built).
3. ✅ **Kullanıcı sitesi deposu:** `HicabiAlptekin/hicabialptekin.github.io` (public, kök `/`, Pages açık):
   `robots.txt`, `sitemap.xml`, `index.html` (→ `/KDS/`, noindex), `.nojekyll` → host kökü doğrulandı.
4. ✅ **Actions:** "KDS uyandir ve saglik kontrolu" etkin; elle tetiklendi, #1 çalışması **completed / success**.
5. ✅ **Streamlit Cloud yeniden başlatıldı** (share.streamlit.io → ⋮ → Yeniden Başlat → onay): `/~/+/` yeni içerikle
   yayında (971 kelime, 9 SSS, kaynaklar, canonical → Pages).
6. ⏳ **Google Search Console** — aşağıdaki manuel adımlar (Google hesabı gerekir).
7. ⏳ Dış paylaşım/backlink ve tıbbi danışman incelemesi — manuel.

**Google Search Console (ücretsiz, Google hesabı gerekir):**
   - `https://hicabialptekin.github.io/KDS/` adresini *URL öneki* olarak ekle.
   - Doğrulama: GitHub Pages için *HTML dosyası* yöntemini seç → verilen `google<TOKEN>.html` dosyasını
     `docs/` klasörüne koy → commit/push. (Streamlit adresi için `GOOGLE_SITE_VERIFICATION` gizli değişkeni
     zaten destekleniyor; `/google<TOKEN>.html` route'u da hazır.)
   - Sitemap: `sitemap.xml` gönder (`https://hicabialptekin.github.io/KDS/sitemap.xml`).
   - URL Denetimi → "Dizine eklenmesini iste" (asıl adres).
6. **Ölçüm:** Deploydan sonra `D:\claude-ajan-kurulum\seo-degerlendirme` içinde:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\demo_kos.ps1
   ```
   veya yalnız ön sayfa:
   ```powershell
   python D:\SEO\arac\seo_denetim.py --url https://hicabialptekin.github.io/KDS/ --cikti D:\claude-ajan-kurulum\seo-degerlendirme\veri --ad kds-landing
   ```

## 4. Yerel doğrulama

```powershell
cd D:\kdsabııad
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONDONTWRITEBYTECODE="1"
python -m unittest discover -s tests -v

# Ön sayfayı yerelde yayınlayıp ölçmek için:
python -m http.server 8767 --bind 127.0.0.1 --directory docs
python D:\SEO\arac\seo_denetim.py --url http://127.0.0.1:8767/ --cikti D:\claude-ajan-kurulum\seo-degerlendirme\veri --ad kds-landing-yerel
```

## 5. Bakım notları

- İçerik güncellemeleri: ön sayfa metni `docs/index.html`; uygulama statik içeriği `kds_platform_v3.py`
  içindeki `STATIK_*` sabitleri. Tarih değişince `SON_GUNCELLEME` / `SON_GUNCELLEME_METIN` ve
  `docs/sitemap.xml` `lastmod` güncellenmelidir.
- Tıbbi içerik danışmanı atandığında adı, unvanı ve iletişimi hem `docs/index.html` hem
  `kds_platform_v3.py` içindeki "Hakkımızda" bölümüne eklenmeli; uydurma unvan yazılmamalıdır.
- Ücretsiz sınırlar: GitHub Pages (herkese açık depo), GitHub Actions (herkese açık depo, 6 saatte bir),
  Streamlit Community Cloud (ücretsiz). Özel alan adı, VPS veya ücretli SEO aracı gerekmez.
- Uyku kontrolü: Streamlit uygulamaları hareketsizlikte uyur; zamanlanmış iş 6 saatte bir uyandırır.
  GitHub zamanlanmış işleri birkaç dakika gecikebilir; 60 gün depo etkinliği olmazsa kapanabilir.
- `key.json` (Firebase) `.gitignore` içindedir; depoya eklenmemelidir.
