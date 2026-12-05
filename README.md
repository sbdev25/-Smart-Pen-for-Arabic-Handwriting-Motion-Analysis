# Smart Pen for Arabic Handwriting Motion Analysis

A machine learning model that classifies Arabic handwriting as **bad** or **perfect** from smart pen motion data.
Developed as a practical application of the Intelligent Systems course.

## Dataset
- 1000 recordings, one CSV file per writing attempt: 472 perfect, 528 bad
- 518 words and 482 phrases
- Sampling interval: about 52 ms (about 19 Hz)
- Columns: `HandID, Timestamp_ms, Accel_X, Accel_Y, Accel_Z, Gyro_X, Gyro_Y, Gyro_Z, Writing_Type, Content, Quality`

## Method
1. For the 6 motion signals and the acceleration and rotation magnitudes: mean, standard deviation, min, max, energy and sample-to-sample change.
2. Two more features: number of samples and writing type (word or phrase).
3. Random Forest (300 trees, balanced class weights).
4. Stratified 80/20 train/test split.

## Results (test set, 200 recordings)
**Accuracy: 88.0%** · **ROC AUC: 0.94** · Training accuracy: 100%

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| bad | 0.902 | 0.868 | 0.885 | 106 |
| perfect | 0.857 | 0.894 | 0.875 | 94 |

![Confusion matrix](results/confusion_matrix.png)
![ROC curve](results/roc_curve.png)
![Precision-recall curve](results/precision_recall.png)
![Learning curve](results/learning_curve.png)
![Feature importance](results/feature_importance.png)

## Limitations
- The 88% comes from a random train/test split. In a stricter test on people not seen in training, accuracy was about 61%.
- The 100% training accuracy shows the forest fits the training data completely.

## Usage
```bash
pip install pandas numpy scikit-learn joblib matplotlib

python train_model.py train dataset              # train, test and save the model
python train_model.py predict path/to/file.csv   # classify one recording
python evaluate.py dataset                       # create the figures in results/
```

## Future work
- Collect more balanced good and bad samples, using the same words and phrases.
- Define written labeling criteria.
- Test sequence models (for example a 1D CNN) once the data is balanced.
