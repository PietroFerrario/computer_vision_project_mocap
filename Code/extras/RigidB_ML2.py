import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import open3d as o3d
import time
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from BI_LSTM import BodyDataset, bi_LSTM, predict_missing_values
from torch.utils.data import DataLoader
from sklearn.preprocessing import MinMaxScaler 
import matplotlib.pyplot as plt


# Load the Optitrack CSV file parser module.
import optitrack.csv_reader as csv
from optitrack.geometry import *


scaler = MinMaxScaler()
# Find the path to the test data file located alongside the script.

#Rigid Body 60fps 
filename = r"..\Material\360fps\rigidbody.csv"


# Read the file.
take = csv.Take().readCSV(filename)

# Print out some statistics
print("Found rigid bodies:", take.rigid_bodies.keys())
print("~~~~~~~~~~~~~~~")
print("Found markers:", take.markers.keys())

############################################
#BODIES 

# Process the first rigid body into a set of planes.
bodies = take.rigid_bodies

# for now:
xaxis = [1,0,0]
yaxis = [0,1,0]

body_edges = [[0,1],[0,2],[0,3]]

positional_data = []
orientations = []
if len(bodies) > 0:
    for body in bodies: 
        bodies = take.rigid_bodies[body]
        orientations.append(bodies.rotations)
        positional_data.append(bodies.positions)
        #for pos,rot in zip(bones.positions, bones.rotations):
             #if pos is not None and rot is not None:
                # xaxis, yaxis = quaternion_to_xaxis_yaxis(rot)
                # plane = rs.PlaneFromFrame(pos, xaxis, yaxis)

                # # create a visible plane, assuming units are in meters
                # rs.AddPlaneSurface( plane, 0.1, 0.1 )
              

print("positional data before masking", positional_data[0][10:17])

mask_value = -999.0

for rb_index, rb_data in enumerate(positional_data):
    for frame_index, frame_data in enumerate(rb_data):
        if frame_data == None:
            x = mask_value
            y = mask_value
            z = mask_value

            positional_data[rb_index][frame_index] = [x, y, z]
            

print("positional data after masking", positional_data[0][10:17])


positional_data = np.array(positional_data[0])

# Preparing the data for the DataSet
train_data, val_data = train_test_split(positional_data, test_size=0.05, random_state=42)

# Length of the sequence used for prediction 
seq_len =  10

train_dataset = BodyDataset(train_data, seq_len, mask_value)
val_dataset = BodyDataset(val_data, seq_len, mask_value)

train_dataloader = DataLoader(train_dataset, batch_size = 4, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size = 4, shuffle=False)

# Defining parameters 

# number of features in the input data 
input_size = 3 
hidden_size = 128
output_size = 3 
num_layers = 2

model = bi_LSTM(input_size, hidden_size, output_size, num_layers)

# Defining criterion and optimizer 
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Save and load model paths
model_path = 'bilstm_model.pth'

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path))
    print("Model loaded succesfully")

else: 
    num_epochs = 100 
    
    # Lists for training and validation losses
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Initialize progress bar 
        progress_bar = tqdm(enumerate(train_dataloader,), total = len(train_dataloader), desc=f"Epoch [{epoch + 1}/{num_epochs}]")
        
        # Training loop
        for i, (inputs, targets) in progress_bar:
            inputs, targets = inputs.to(torch.float32), targets.to(torch.float32)
            
            # Forward pass 
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            progress_bar.set_postfix(loss =f"{loss.item():.4f}")
            
         # Append training loss for this epoch
        train_losses.append(loss.item())  
        
        # Validation evaluation 
        model.eval() 
        val_loss = 0.0
        
        # Disable gradient computation during validation 
        with torch.no_grad():
            for val_inputs, val_targets in val_dataloader:
                val_inputs, val_targets = val_inputs.to(torch.float32),val_targets.to(torch.float32)
                val_outputs = model(val_inputs)
                val_loss += criterion(val_outputs, val_targets).item()
        # Calculate average validation loss
        val_loss /= len(val_dataloader)
        val_losses.append(val_loss)
        
        # Print validation loss
        print(f"Validation Loss: {val_loss:.4f}")
        
    #print training and validation losses
    print("Training Losses:", train_losses)
    print("Validation losses:", val_losses)   
    
    # Visualize training and validation losses
    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, label='Training Loss')
    plt.plot(epochs, val_losses, label='Validation Loss')

    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.show()
            
            
        
    if (epoch + 1) % 10 == 0: 
        print(f'epoch [{epoch +1}/{num_epochs}], Loss: {loss.item():.4f}')
            
    # Save the trained model 
    torch.save(model.state_dict(), model_path)
    print("\nModel saved succesfully.")


# Predict and fill missing values 
data_filled = predict_missing_values(model, positional_data, seq_len, mask_value)
print(data_filled[10:17])

# Inverse transform the scaled data 
#predicted_data_inv = scaler.inverse_transform(positional_data)

#print("The predicted data is:", predicted_data)
#print("The predicted data rescaled is:", predicted_data_inv[13:30])
