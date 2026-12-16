# 🌾 Crop Disease Detector

AI app that detects crop leaf diseases from a photo and gives treatment tips.

🔗 **Live app:** https://crop-disease-detector-kwwgovrnxidj4hxw3tbwbh.streamlit.app

## Results
- Model: MobileNetV2 (transfer learning)
- Dataset: PlantVillage (54,305 images, 38 classes)
- Test accuracy: **95%**
- Macro F1-score: 0.93

![Confusion Matrix](confusion_matrix.png)

## How it works
1. Upload a clear photo of one leaf
2. Model predicts the disease
3. App shows confidence + treatment tip

## Tech stack
Python, TensorFlow/Keras, Streamlit, Google Colab

## Limitations
- Works only for the 38 PlantVillage classes
- Trained on lab-style photos, so field photos may be less accurate

## Future plans
- Add local crops: wheat, rice, cotton, sugarcane, mango
- Collect real field photos from Punjab
- Urdu voice + text results
- Offline mobile app
- Disease severity detection

## Author
Mehwish Tariq (FA24-BMD-011) | BS Mathematics with Data Science, COMSATS Sahiwal
