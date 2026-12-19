# AI Model Fiyatları Analizi (2023–2026)

Yapay zekâ modellerinin API fiyatlarının nasıl değiştiğini inceleyen, sıfırdan öğrenerek ilerleyen bir veri bilimi projesi.

## Sorular

- Büyük laboratuvarların API'lerinde en ucuz fiyat ne kadar hızlı düştü?
- Yeni modellerin bağlam penceresi (context window) nasıl büyüdü?
- Ülkelere ve geliştiricilere göre fiyatlar nasıl farklılaşıyor?
- Aynı açık model, farklı sağlayıcılarda neden çok farklı fiyatlanıyor?

## Veri

Kaggle'daki **AI Models Pricing & Price History (2023–2026)** veri seti:

| Dosya | Açıklama |
|---|---|
| `ai_models_2026.csv` | Güncel durum: model × sağlayıcı başına bir satır (4.403 × 31) |
| `ai_model_price_history.csv` | Haftalık fiyat geçmişi, Eylül 2023 – Eylül 2026 (167.787 × 9) |
| `LICENSE_LiteLLM_source_data.txt` | Kaynak verinin (LiteLLM) MIT lisansı |

CSV dosyaları repoda tutulmuyor. Veri setini Kaggle'dan indirip `data/raw/` klasörüne koyman yeterli.

## Klasör yapısı

```
ai-pricing-analysis/
├── data/
│   ├── raw/            # orijinal veri, asla değiştirilmez
│   └── processed/      # temizlenmiş veri
├── notebooks/          # adım adım analiz notebook'ları
├── reports/figures/    # kaydedilen grafikler
├── environment.yml     # conda ortamı
└── README.md
```

## Kurulum

```bash
conda env create -f environment.yml
conda activate ai-pricing
```

## Yol haritası

- [ ] 01 – İlk bakış ve veri sözlüğü
- [ ] 02 – Veri temizleme
- [ ] 03 – Keşifsel veri analizi (EDA)
- [ ] 04 – Fiyat geçmişi ve zaman serisi
- [ ] 05 – Veri madenciliği: kümeleme, regresyon, birliktelik kuralları
- [ ] 06 – Bulgular ve sonuç
