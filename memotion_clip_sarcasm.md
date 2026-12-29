# Memotion 7K — CLIP Sarcasm Detection

Notebook code: zero-shot CLIP classification and CLIP feature extraction on the Memotion 7K dataset.

## Cell 1 — Imports check

```python
import transformers
import sklearn
import pandas
import PIL
import tqdm

print("All libraries imported successfully!")
```

## Cell 2 — PyTorch and GPU check

```python
import torch

print("PyTorch Version:", torch.__version__)
print("GPU Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))
    print("Number of GPUs:", torch.cuda.device_count())
else:
    print("Running on CPU")
```

## Cell 3 — Libraries

```python
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
```

## Cell 4 — Load CLIP model

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)
model = model.to(device)

print("CLIP Model Loaded Successfully!")
```

## Cell 5 — Dataset path

```python
import os
dataset_path = "/kaggle/input/datasets/williamscott701/memotion-dataset-7k/memotion_dataset_7k"
print(os.listdir(dataset_path))
```

## Cell 6 — Images folder

```python
import os
images_path = os.path.join(dataset_path, "images")
print("Total images:", len(os.listdir(images_path)))
print("First 10 images:")
print(os.listdir(images_path)[:10])
```

## Cell 7 — Load labels

```python
import pandas as pd
labels_path = os.path.join(dataset_path, "labels.csv")
df = pd.read_csv(labels_path)
print(df.head(10))
print(df.columns)
```

## Cell 8 — Prepare target labels

```python
TARGET_COLUMN = "sarcasm"

df = df.dropna(subset=[TARGET_COLUMN])
df["label"] = df[TARGET_COLUMN].astype(str)
labels = sorted(df["label"].unique())

label2id = {
    label: idx for idx, label in enumerate(labels)
}
id2label = {
    idx: label for label, idx in label2id.items()
}

df["label_id"] = df["label"].map(label2id)
print(label2id)
```

## Cell 9 — Train / validation / test split

```python
train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["label_id"]
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label_id"]
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))
```

## Cell 10 — Zero-shot prediction

```python
model.eval()
class_names = [id2label[i] for i in range(len(id2label))]

def zero_shot_predict(image_path):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=class_names,
        images=image,
        return_tensors="pt",
        padding=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = outputs.logits_per_image.softmax(dim=1)

    prediction = probabilities.argmax(dim=1).item()
    return prediction

# Sahi column name ("image_name") use karke poora path banana

image_name = test_df.iloc[0]["image_name"]
image_path = os.path.join(dataset_path, "images", image_name)

prediction = zero_shot_predict(image_path)

print("Image:", image_name)
print("Predicted:", class_names[prediction])
```

## Cell 11 — Extract CLIP image features

```python
def extract_features(dataframe):
    features = []
    targets = []
    model.eval()

    for _, row in tqdm(dataframe.iterrows(),
                       total=len(dataframe)):
        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        inputs = processor(
            images=image,
            return_tensors="pt"
        )

        inputs = {
            k: v.to(device)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            image_features = model.get_image_features(
                **inputs
            )
            image_features = nn.functional.normalize(
                image_features, dim=-1
            )

        features.append(
            image_features.cpu().numpy()[0]
        )
        targets.append(row["label_id"])

    return np.array(features), np.array(targets)
```
