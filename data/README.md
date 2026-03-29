# Data Directory

## Dataset: WELFake

| Property | Details |
|----------|---------|
| Name | WELFake |
| Source | https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification |
| License | CC0 (Public Domain) |
| Size | ~72,134 rows, ~87 MB |
| Format | CSV — columns: `title`, `text`, `label` (0=fake, 1=real) |

**No raw data is stored in this repository.**
Download the dataset using one of the methods below.

---

## How to Download

### Method A — Kaggle API (recommended for Google Colab)

```python
# In your Colab notebook:
!pip install -q kaggle
# Upload kaggle.json to Colab first, then:
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d saurabhshahane/fake-news-classification -p data/ --unzip
```

### Method B — Manual download

1. Visit: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
2. Click **Download** (requires free Kaggle account)
3. Place `WELFake_Dataset.csv` in this `data/` directory

### Method C — From Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
import shutil
shutil.copy('/content/drive/MyDrive/WELFake_Dataset.csv', 'data/WELFake_Dataset.csv')
```

---

## Verify the Download

```bash
python data/get_data.py
```

Expected output:
```
[data] Dataset found: 72,134 rows at 'data/WELFake_Dataset.csv'
[data] Columns: ['Unnamed: 0', 'title', 'text', 'label']
[data] Dataset OK.
```
