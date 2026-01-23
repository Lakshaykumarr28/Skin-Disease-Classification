This project utilizes deep learning techniques to classify various types of skin diseases from dermatoscopic images. The primary objective is to assist in the early detection of skin conditions with high accuracy using state-of-the-art neural network architectures.

## 🔗 Project Source

The original implementation, dataset analysis, and training logs can be found on my Kaggle: **[Skin Disease Classification by Lakshay Kumar](https://www.kaggle.com/code/lakshaykumarr28/skin-disease-classification)**

---

## 📊 Process Flow & Algorithm

The project follows a systematic approach from data ingestion to classification. Below are the flowcharts representing the system architecture and the classification algorithm.

### System Architecture Flow

This flowchart describes the end-to-end pipeline from the raw HAM10000 dataset to the final prediction.

![methodology flowchart.png](methodology flowchart.png)

### Ensemble Learning Techniques

#### Average Ensemble
![[Average Ensemble Algo.png]]


#### Gradient Boosting Ensemble
![[Gradient Boosting Ensemble Algo.png]]

#### XGBoost Ensemble
![[XGBoost ensemble Algo.png]]

## Performance Evaluation

### Average Ensemble

The AUC-ROC Curve for Average Ensemble:
![[ROC-AUC-average ensemble.png]]

The Confusion Matrix:
![[Average Ensemble CM.png]]


### Gradient Boosting Ensemble

The AUC-ROC curve:
![[ROC-AUC-GB ensemble.png]]

The Confusion Matrix:
![[Gradient Boosting Ensemble CM.png]]

### XGBoost Ensemble

The AUC-ROC Curve:
![[ROC-AUC-XGBoost ensemble.png]]

The Confusion Matrix:
![[XGBoost Ensemble CM.png]]
