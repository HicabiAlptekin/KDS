# KDS Platformu — ABI/IAD Entegrasyonu

## Dosya Yapısı

```
abi_analysis_test.py      ← Orijinal, hiç değiştirilmedi
kds_abi_engine.py         ← ABIAnalyzer'ı miras alan motor (yeni)
kds_python.py             ← KDS hasta motoru (önceki)
kds_streamlit_full.py     ← Tam platform Streamlit uygulaması (yeni)
requirements_full.txt     ← Tüm bağımlılıklar
```

## Kurulum

```bash
pip install -r requirements.txt   # streamlit >= 1.57 (st.App / Starlette route desteği)
```

## SEO ve yayın (özet)

- **Asıl adres:** https://hicabialptekin.github.io/KDS/ — `docs/` klasöründen ücretsiz GitHub Pages ön sayfası
  (1221 kelime, SSS, kaynaklar, JSON-LD, `robots.txt`, `sitemap.xml`).
- **Uygulama:** https://kds-platformu.streamlit.app/~/+/ — canonical asıl adrese konsolide edilir; kök adres
  için JS köprüsü asıl adresi gösterir. Uygulama statik HTML'i 971 kelime, 9 SSS, kaynakça, tıbbi uyarı içerir.
- **Uyku kontrolü:** `.github/workflows/kds-uyandir.yml` her 6 saatte bir uygulamayı uyandırır/doğrular (ücretsiz).
- **Kurulum, canlıya alma ve Google Search Console adımları:** [`docs/SEO-KURULUM.md`](docs/SEO-KURULUM.md)
- **Testler:** `python -m unittest discover -s tests -v`

## Çalıştırma

```bash
streamlit run kds_platform_v3.py
```

`kds_platform_v3.py` artık SEO başlatıcısıdır: arayüzü `kds_platform_v3_ui.py` içinden çalıştırır ve
`/robots.txt`, `/sitemap.xml`, HTML `<head>` (title, meta description, canonical, Open Graph, JSON-LD)
ile `lang="tr"` ve statik ön içeriği sağlar. Streamlit Community Cloud'da **Main file path**
`kds_platform_v3.py` olmalıdır.

## Sayfa Haritası

| Sayfa | İçerik |
|-------|--------|
| 🏠 Genel Bakış | Hasta KDS özeti, VKİ + SCORE2 göstergesi, öneriler |
| ⚖️ VKİ Analizi | VKİ/BKO hesaplama, obezite risk faktörleri |
| 💗 Life's Essential 8 | AHA LE8 radar + puanlama |
| 🧬 Cinsiyet Riski | Erkek/Kadın KDS risk profilleri |
| 👥 Tüm Hastalar | Hasta tablosu + grafikler |
| 🔬 ABI/IAD Analizi | **Çalışma A** ve **B** bağımsız olarak analiz |
| 📊 ABI Karşılaştırma | İki çalışma yan yana + istatistik + raporlar |
| ➕ Yeni Hasta | Hasta kayıt formu |

## ABI/IAD Kullanım Akışı

1. **🔬 ABI/IAD Analizi** sayfasına gidin
2. **Çalışma A** sekmesinde:
   - İsim, N ve tohum girin (veya CSV yükleyin)
   - "Analizi Çalıştır" butonuna tıklayın
3. **Çalışma B** sekmesinde aynı adımları tekrarlayın
4. **📊 ABI Karşılaştırma** sayfasına geçin
   - Yan yana metrikler, overlay histogramlar, violin plotlar
   - Mann-Whitney U, Chi-kare, Cohen's d testleri
   - 3 bağımsız raporu indir (.md)

## Mimari

```
abi_analysis_test.ABIAnalyzer
        ↑ miras (değiştirilmedi)
kds_abi_engine.KDSABIEngine      ← Streamlit veri katmanı
        ↓ iki örnek
kds_abi_engine.ABIComparator     ← İstatistiksel karşılaştırma
        ↓
kds_streamlit_full.py            ← UI katmanı
```

## İndirilebilir Raporlar

Her çalışmadan ve karşılaştırmadan `.md` formatında rapor indirilir:
- Demografik özet tablosu
- ABI/IAD sınıflandırma dağılımları
- Normal aralık kapsamı (Genel + Cleveland Clinic)
- Cinsiyet, yaş grubu, boy regresyonu, VKİ/IAD korelasyonları
- İstatistiksel test sonuçları (karşılaştırma raporunda)

---
> ⚕️ Bilgilendirme amaçlıdır. Klinik kararlar için hekim değerlendirmesi gereklidir.
