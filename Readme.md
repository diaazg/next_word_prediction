# Next Word Prediction Project

I worked on this project to deepen my understanding of text processing and sequential models. I implemented two deep learning models for next-word prediction using **LSTM** networks. In the first model, I trained the entire **LSTM** from scratch, while in the second model, I leveraged **GloVe** pre-trained embeddings (glove.6B with a dimensionality of 100) to initialize the embedding layer.

## 📂 Project Structure

```
next_word/
├── src/                        # Source code
│       ├── __init__.py               
│       ├── training.py         # Training loop
|       ├── evaluate.py         # Text generation
│       └── utils.py   
│       └── models/  
│           ├── __init__.py
│           ├── lstm_glove.py            
│           └── lstm_model.py      
│      └── data/   
│           ├── __init__.py
│           ├── dataset.py     # dataset class         
│           └── preprocess.py  # preprocess raw data   
│         
│
├── notebooks/                  # Jupyter notebooks for experiments
│   ├── inspection.ipynb
│   └── expirement.ipynb
│
├── data/     
│       ├── glove.6B            # GloVe pre-trained params
│       ├── raw/                # raw data
|        
├── checkpoints/                # Saved model weights
├── setup.py                    # Package setup file
├── pyproject.toml              
├── requirements.txt
└── README.md                   # Project documentation
```

## 🚀 Getting Started

### 1️⃣ Clone the repository
```bash
git clone https://github.com/diaazg/next_word_prediction.git
cd next_word_prediction
```

### 2️⃣ Install dependencies
```bash
pip install -e .
```

Alternatively, install from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3️⃣ Run training
Place your dataset in the `data/raw` folder (create if missing).  
The dataset is medium_data u can download it from kaggle it is in `csv` format. Then go to `notebooks\expirements` and u will find the whole training process.




## 📓 Notebooks
- **inspection.ipynb** → Inspect the data and analyse it in way that make me understand it and convert it into dataset for the model.
- **expirement.ipynb** → The training process.

## 🧠 Model
The model uses:
- **PyTorch** for deep learning
- **LSTM** layers for sequence modeling
- **GloVe embeddings** for word representation


## 📝 License
This project is licensed under the MIT License.
