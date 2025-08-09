import torch.nn as nn

class GlovLSTMModel(nn.Module):
    def __init__(self, vocab_size, num_layers,embedding_matrix, hidden_dim=128,inspect=False):

        super(GlovLSTMModel, self).__init__()
        
        self.hidden_size = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix,
            padding_idx=0,
            freeze=True 
        )
        self.lstm = nn.LSTM(embedding_matrix.shape[1], hidden_dim, num_layers,batch_first=True)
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