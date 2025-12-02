import numpy as np
import torch
import torch.nn as nn 
from torch.utils.data import Dataset


class bi_LSTM(nn.Module): 
    def __init__(self, input_size, hidden_size, output_size, num_layers=2): 
        super(bi_LSTM,self).__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, bidirectional=True, batch_first=True) 
        self.fc = nn.Linear(hidden_size * 2, output_size)
        
    def forward(self, x):
        h_0 = torch.zeros(2 * self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c_0 = torch.zeros(2 * self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h_0, c_0))
        out = self.fc(out[:, -1, :]) # Take the output from last time step
        return out 


class BodyDataset(Dataset):
    def __init__(self, data, seq_len, mask_value=-999.0):
        self.data = data
        self.seq_len = seq_len
        self.mask_value = mask_value
        self.inputs, self.targets = self.create_sequences(data, seq_len)
    
    def create_sequences(self, data, seq_len):
        inputs = []
        targets = []
        for i in range(len(data) - seq_len):
            seq = data[i:i + seq_len]
            target = data[i + seq_len]
            #print("Targets:", target)
            if self.mask_value not in target:  # Only use sequences with non-masked targets
                inputs.append(seq)
                targets.append(target)  # Only use sequences with non-masked targets
        
        return np.array(inputs, dtype=np.float32), np.array(targets, dtype=np.float32)
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

def predict_missing_values(model, data, seq_len, mask_value=-999.0):
    model.eval()
    data_filled = data.copy()
    
    with torch.no_grad():
        for i in range(len(data) - seq_len):
            seq = data_filled[i:i + seq_len]
            target = data_filled[i + seq_len]
            if any(target == mask_value):
                seq = np.array([item if all(item != mask_value) else mask_value for item in seq], dtype=np.float32)
                seq = torch.tensor(seq).unsqueeze(0)
                prediction = model(seq).squeeze(0).numpy()
                data_filled[i + seq_len] = prediction
    
    return data_filled


