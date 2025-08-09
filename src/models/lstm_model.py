import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, num_layers,embedding_dim=100, hidden_dim=128,inspect=False):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.inspect = inspect
       
        
    def forward(self, x,h=None):

        if self.inspect:
            print(x.shape)

        embedded = self.embedding(x)

        if self.inspect:
            print(embedded.shape)

        out,hidden  = self.lstm(embedded,h) 

        if self.inspect:
            print(out.shape)

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])

        if self.inspect:
         print(out.shape)

        return out,hidden