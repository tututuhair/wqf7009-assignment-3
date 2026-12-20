# Assignment 3 | Explainable AI for chest X-ray classification

## Reproduce the assignment

1. Download the repository with **Code > Download ZIP**, or clone it.
2. Open the notebooks in Google Colab. Run Task 1 for preprocessing and Task 2 for training and evaluation. The notebooks download the public Kaggle dataset or accept a local copy.
3. Use a GPU for training and XAI. For Task 3, Task 5, Task 6 and Supplementary Validation, upload the included \`task3_inputs/VGG16_best.pt\` to \`/content\` or set the notebook's checkpoint path. This is the epoch-10 VGG16 used in the report.
4. Review Diagnostics contains the recorded prediction and geometry inputs and runs on CPU. Task 6 is standalone. The optional \`task6_seed_repeat.py\` can also be run after Task 5 in the same kernel.

The notebooks include their recorded outputs. Task 1 was verified in a hosted Colab runtime, including an exact match of all 5,371 split-manifest records after ignoring line endings. The other recorded experiments ran locally.

The chest X-ray dataset is downloaded from [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).
