import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import numpy as np
import cv2

# Load the Optitrack CSV file parser module.
import optitrack.csv_reader as csv
from optitrack.geometry import *

import json

######### Reading JSON part

# Open and read the JSON file
with open(r'To Send\Material\Task3\Animation.json', 'r') as file:
    data = json.load(file)


# Process the first rigid body into a set of planes.
bodies = data['0']['Bones'].keys()
# Removed hands
bodies = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head', 'HeadTop_End',  'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'LeftToe_End', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase', 'RightToe_End']

# for now:
xaxis = [1,0,0]
yaxis = [0,1,0]

body_edges = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],  # head
              [3,7],[7,8],[8,9],[9,10],             # Left arm
              [3,11],[11,12],[12,13], [13,14],      # Right arm
              [0,15],[15,16],[16,17],[17,18],[18,19], # Left leg
              [0,20],[20,21],[21,22],[22,23],[23,24]] # Right leg

bones_pos = []
if len(bodies) > 0:
    for body in bodies: 
        bones = []
        for frame in data:
            bones.append([data[frame]['Bones'][body]['translation']['x'],
                          data[frame]['Bones'][body]['translation']['y'],
                          data[frame]['Bones'][body]['translation']['z']])
            
        bones_pos.append(bones)
        

bones_pos = np.moveaxis(bones_pos, 1, 0)

# Unreal engine camera parameters
camLocation = (-960, 0, 130)
camRotation = (0, 0, 0)
f = 35 * 10 ** -3
sensorWidth = 23.76 * 10 ** -3
sensorHeight = 13.365 * 10 ** -3


def drawSkeleton(bones, focal_length, position, frame, sensorWidth, sensorHeight, edges): 
    h,w,d = frame.shape
    locations = []
    for bone in bones:
        bone = bone - position
        x = focal_length * bone[1]/(bone[0]-focal_length)
        y = focal_length * bone[2]/(bone[0]-focal_length)
        
        x = 1/2 + x/sensorWidth
        y = 1/2 - y/sensorHeight
        locations.append((int(w*x),int(h*y)))
        if x <= 1 and x >= 0 and y<= 1 and y>=0:
            cv2.circle(frame, (int(x*w),int(y*h)),5 , (255,0,0), 5)
            
    for edge in edges:
        cv2.line(frame, locations[edge[0]], locations[edge[1]], (0,0,255),2)
        

# ##### Video/frames part

# Set filepath of the frames + first part of the name
filename = r"To Send\Material\Task3\MovieRenders\NewLevelSequence."


# Save as video
size = (1920, 1080)  
result = cv2.VideoWriter('To Send\Material\Task3\Task3Video.mp4',  
                         cv2.VideoWriter_fourcc(*'MP4V'), 
                         30, size) 

i=0
while True and i <1000:
# Capture frame-by-frame
     if i<10:
      frame = cv2.imread(filename+'000'+str(i)+'.jpeg')
     elif i<100:
      frame = cv2.imread(filename+'00'+str(i)+'.jpeg')
     elif i<1000:
      frame = cv2.imread(filename+'0'+str(i)+'.jpeg')
     else:
      frame = cv2.imread(filename+str(i)+'.jpeg')
     
     # if frame is read correctly ret is True
     if frame is None:
        print("Could not read the image.")
        break
    
    # Draw stuff
    # Some frames are missing straight from unreal engine, as a result the skeleton is slightyly ahead towards the end.
     drawSkeleton(bones_pos[i+1], f, camLocation, frame, sensorWidth, sensorHeight, body_edges)
     
    # Increment i
     i = i+1
     
     # Save frame
     result.write(frame) 
     
     # Display the resulting frames
     cv2.imshow('frame', frame)
     if cv2.waitKey(1) == ord('q'):
         break
 
result.release() 

