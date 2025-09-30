# 🖼️ Image Captioning with Deep Learning

This project implements an **automatic image captioning system** that generates natural language descriptions for images by combining **Convolutional Neural Networks (CNNs)** for visual feature extraction and **Recurrent Neural Networks (RNNs)** with attention for sequence generation.

The model was built as part of an advanced machine learning assignment, using a dataset derived from [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k). Each image is paired with five human-written captions, and the task is to generate captions for unseen test images.

---

## 🚀 Project Highlights

- **Feature Extraction**  
  - Used a pretrained **ResNet152V2** CNN to extract 2048-dimensional visual embeddings from images.

- **Sequence Modeling**  
  - Implemented an **LSTM decoder with attention** to generate captions conditioned on image features.  
  - Explored decoding strategies including greedy search and **beam search**.

- **Training & Evaluation**  
  - Preprocessed captions with tokenization, padding, and special tokens (`startseq`, `endseq`).  
  - Optimized using **Adam** with early stopping and learning rate scheduling.  
  - Evaluated captions with the **BLEU-4 score**, a standard metric in machine translation.

- **Data Pipeline**  
  - Leveraged `tf.data` pipelines for efficient mini-batch training.  
  - Created custom generators for caption–image pairs.

- **Experimentation**  
  - Implemented variations of caption prediction to reduce word repetition.  
  - Visualized correlation between training and validation loss during training.

---

## 📊 Results

- The model successfully generates descriptive captions for unseen images.  
- Predictions are more fluent with **beam search** decoding compared to greedy decoding.  
- BLEU-4 evaluation guided model selection and optimization.

*(Example outputs can be added here if you’d like to showcase sample captions alongside images.)*

---

## 🛠️ Tech Stack

- **Python**, **TensorFlow / Keras**, **NumPy**, **Pandas**
- **ResNet152V2** (feature extractor)
- **LSTM with Attention** (sequence generator)
- **Matplotlib / Seaborn** (visualization)
- **NLTK** (BLEU evaluation)
- **OpenCV & PIL** (image preprocessing)

---

## 📂 Repository Structure
- Image Captioning.ipynb # Full project code
- features.pkl # Extracted image features (saved for efficiency)
- test_predictions.csv # Generated captions for test images
- README.md # Project documentation
---

## 🎯 Key Learnings

- End-to-end implementation of a **multimodal deep learning system** (vision + language).  
- Practical use of **transfer learning** and pretrained CNNs for feature extraction.  
- Building scalable training pipelines with **TensorFlow**.  
- Hands-on experience with **sequence modeling, attention mechanisms, and evaluation metrics**.

---

## 📌 Next Steps

- Experiment with transformer-based decoders (e.g., **Vision Transformers + GPT-style architectures**).  
- Improve fluency with larger beam widths and reranking strategies.  
- Explore larger datasets (e.g., MS-COCO) for better generalization.

---

## 👤 Author

Developed by **Adam Mekki**  
For academic purposes as part of an advanced machine learning course.
