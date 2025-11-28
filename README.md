# InTrans-RNA5hmC

### Architecture of InceptionModule
<img width="2603" height="1403" alt="1" src="https://github.com/user-attachments/assets/9d0c0524-f2d0-4f82-b458-0af4e563644b" />


### Model architecture of InTrans-RNA5hmC
<img width="2895" height="2864" alt="2" src="https://github.com/user-attachments/assets/218ba4bb-47aa-43d6-b8c4-aad16b31ca0a" />


### Data availability
All training and independent datasets are given in the [dataset](Dataset) folder

### Environments
OS: Pop!_OS 22.04 LTS

Python version: Python 3.9.19


Used libraries: 
```
numpy==1.26.4
pandas==2.2.1
pytorch==2.4.1
xgboost==2.0.3
pickle5==0.0.11
scikit-learn==1.2.2
matplotlib==3.8.2
PyQt5==5.15.10
imblearn==0.0
skops==0.9.0
shap==0.45.1
IPython==8.18.1
tqdm==4.66.5
biopython==1.84
transformers==4.44.2
```

### Reproduce results
1. We have given the training and testing scripts in [Training](Training) and [Testing](Testing) folders respectively.

### Prediction
#### Prerequisites
To generate the RiNALMo embedding, please see [RiNALMo GitHub](https://github.com/lbcb-sci/RiNALMo).

#### Steps
1. Firstly, you need to fill up the [dataset.txt](Predict/dataset.txt) file. Follow the pattern shown below:

```
>seq_id1
Fasta
>seq_id2
Fasta
```

2. For predicting 5-Hydroxymethylcytosine modification from the RNA sequences, you need to run the [extract_word_embedding.py](Predict/extract_word_embedding.py) to generate Word embedding and then run [predict.py](Predict/predict.py) for prediction. Before prediction, the RiNALMo embedding should be generated and stored in [RiNALMo.npy](Predict/RiNALMo.npy) file.

### Reproduce previous paper metrics for 5-Hydroxymethylcytosine modification
In the [existing_SOTA_models](existing_SOTA_models) folder, scripts are provided for reproducing the results of the previous papers.
