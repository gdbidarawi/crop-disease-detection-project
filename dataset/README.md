# dataset/

Place your leaf images here, organised by disease class:

```
dataset/
  train/
    Healthy/          ← one folder per class
    TomatoBlight/
    CornRust/
    ...
  val/
    Healthy/
    TomatoBlight/
    ...
  test/
    Healthy/
    TomatoBlight/
    ...
```

## Recommended splits
- train: 70%
- val:   15%
- test:  15%

## Minimum images per class
- At least 100 images per class for a usable model.
- 500+ images per class for reliable accuracy.

## Public datasets to get started
- PlantVillage: https://www.kaggle.com/datasets/emmarex/plantdisease
- Plant Pathology 2020: https://www.kaggle.com/c/plant-pathology-2020-fgvc7
