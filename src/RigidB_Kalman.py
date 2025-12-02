import sys, os
#sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import open3d as o3d
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
import utils as utils

# Load the Optitrack CSV file parser module.
import optitrack.csv_reader as csv
from optitrack.geometry import *

# Find the path to the test data file located alongside the script.

#Rigid Body 60fps 
filename = r"..\Material\60fps\rigidbody.csv"

#Rigid Body 360fps 
#filename = r"..\Material\360fps\rigidbody.csv"


# Read the file.
take = csv.Take().readCSV(filename)

last_mes = current_mes = np.zeros((3,1), np.float32)
last_pre = current_pre = np.zeros((3,1), np.float32)

last_mes_rot = current_mes_rot = np.zeros((6,1), np.float32)
last_pre_rot = current_pre_rot = np.zeros((6,1), np.float32)

def kalman_fun_pos(x, y, z): 
    global current_mes, last_mes, current_pre, last_pre
    last_pre = current_pre 
    last_mes = current_mes 
    current_mes = np.array([[np.float32(x)],[np.float32(y)], [np.float32(z)]])

    kalman2.correct(current_mes)
    current_pre = kalman2.predict()

def kalman_fun_pos_rot(x, y, z, rotx, roty, rotz): 
    global current_mes_rot, last_mes_rot, current_pre_rot, last_pre_rot
    last_pre_rot = current_pre_rot 
    last_mes_rot = current_mes_rot 
    current_mes_rot = np.array([[np.float32(x)],[np.float32(y)], [np.float32(z)], [np.float32(rotx)],[np.float32(roty)], [np.float32(rotz)]])

    kalman1.correct(current_mes_rot)
    current_pre_rot = kalman1.predict()
    
def kalman_fun_rot(x, y, z, w): 
    global current_mes_rot, last_mes_rot, current_pre_rot, last_pre_rot
    last_pre_rot = current_pre_rot 
    last_mes_rot = current_mes_rot 
    current_mes_rot = np.array([[np.float32(x)],[np.float32(y)], [np.float32(z)], [np.float32(w)]])

    kalman2.correct(current_mes_rot)
    current_pre_rot = kalman2.predict()

#Dynamic parameters (9) and measurement parameters (3)
kalman1 = cv2.KalmanFilter(18,6)
# H 
kalman1.measurementMatrix = np.array([[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                     [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                     [0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                     [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                     [0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                     [0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0]], np.float32)
kalman1.transitionMatrix = \
    np.array([[1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2,0,0,0,0,0],
              [0,1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2,0,0,0,0],
              [0,0,1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2,0,0,0],
              [0,0,0,1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2,0,0],
              [0,0,0,0,1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2,0],
              [0,0,0,0,0,1,0,0,0,0,0,1/360,0,0,0,0,0,0.5*(1/360)**2],
              [0,0,0,0,0,0,1,0,0,0,0,0,1/360,0,0,0,0,0],
              [0,0,0,0,0,0,0,1,0,0,0,0,0,1/360,0,0,0,0],
              [0,0,0,0,0,0,0,0,1,0,0,0,0,0,1/360,0,0,0],
              [0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1/360,0,0],
              [0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1/360,0],
              [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,1/360],
              [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0],
              [0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0],
              [0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],
              [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],
              [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0],
              [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1]], np.float32)

kalman1.processNoiseCov =  np.array([[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0],
                                    [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1]], np.float32) * 0.00001

# v
kalman1.measurementNoiseCov =np.array([[1,0,0,0,0,0],
                                      [0,1,0,0,0,0],
                                      [0,0,1,0,0,0],
                                      [0,0,0,1,0,0],
                                      [0,0,0,0,1,0],
                                      [0,0,0,0,0,1]], np.float32) * 0.0000001


#Dynamic parameters (9) and measurement parameters (3)
kalman2 = cv2.KalmanFilter(9,3)
# H 
kalman2.measurementMatrix = np.array([[1,0,0,0,0,0,0,0,0],
                                      [0,1,0,0,0,0,0,0,0],
                                      [0,0,1,0,0,0,0,0,0]], np.float32)
kalman2.transitionMatrix = \
                            np.array([[1,0,0,1/360,0,0,0.5*(1/360)**2,0,0],
                                      [0,1,0,0,1/360,0,0,0.5*(1/360)**2,0],
                                      [0,0,1,0,0,1/360,0,0,0.5*(1/360)**2],
                                      [0,0,0,1,0,0,1/360,0,0],
                                      [0,0,0,0,1,0,0,1/360,0],
                                      [0,0,0,0,0,1,0,0,1/360],
                                      [0,0,0,0,0,0,1,0,0],
                                      [0,0,0,0,0,0,0,1,0],
                                      [0,0,0,0,0,0,0,0,1]], np.float32)



kalman2.processNoiseCov =  np.array([[1,0,0,0,0,0,0,0,0],
                                     [0,1,0,0,0,0,0,0,0],
                                     [0,0,1,0,0,0,0,0,0],
                                     [0,0,0,1,0,0,0,0,0],
                                     [0,0,0,0,1,0,0,0,0],
                                     [0,0,0,0,0,1,0,0,0],
                                     [0,0,0,0,0,0,1,0,0],
                                     [0,0,0,0,0,0,0,1,0],
                                     [0,0,0,0,0,0,0,0,1]], np.float32) * 0.0000003

# v
kalman2.measurementNoiseCov =np.array([[1,0,0],
                                       [0,1,0],
                                       [0,0,1]], np.float32) * 0.00000001

# Both values for processNC and measNC can be adjusted accordingly 
    
    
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


bones_pos = []
orientations = []
if len(bodies) > 0:
    for body in bodies: 
        bones = take.rigid_bodies[body]
        orientations.append(bones.rotations)
        bones_pos.append(bones.positions)
        
# Creating a list of filtered frames
filtered_frames = []
          
for rb_index, rb_data in enumerate(bones_pos):
    #print(f"Rigid Body Index: {rb_index}")
    
    for frame_index, frame_data in enumerate(rb_data):
        #print(f"frame_Index: {frame_index}")
        frame_data = rb_data[frame_index]
        orient_data = orientations[rb_index][frame_index]
        #print(f"{frame_data}, and {orient_data} ")
        if frame_data != None:
            x = frame_data[0]
            y = frame_data[1]
            z = frame_data[2]
            qx = orient_data[0]
            qy = orient_data[1]
            qz = orient_data[2]
            qw = orient_data[3]
            #print(type(2*(qy*qx+qw*qx)), ", ", type(qw**2-qx**2-qy**2+qz**2))
            rotx = np.arctan2(2*(qy*qx+qw*qx), qw**2-qx**2-qy**2+qz**2)
            roty = np.arcsin(-2*(qx*qz-qw*qy))
            rotz = np.arctan2(2*(qx*qy+qw*qz), qw**2+qx**2-qy**2-qz**2)
            kalman_fun_pos_rot(x,y,z, rotx, roty, rotz)
            
        if frame_data is None: 
            #print("frame index",frame_index)
            filtered_frames.append(frame_index)
            #print(current_pre[0:6,0])
            #print("previous", rb_data[frame_index-1])
            predicted_pos = [current_pre_rot[0,0], current_pre_rot[1,0], current_pre_rot[2,0], current_pre_rot[3,0], current_pre_rot[4,0], current_pre_rot[5,0]]
            x = predicted_pos[0]
            y = predicted_pos[1]
            z = predicted_pos[2]
            rotx = predicted_pos[3]
            roty = predicted_pos[4]
            rotz = predicted_pos[5]
            kalman_fun_pos_rot(x,y,z, rotx, roty, rotz)
            qx = np.sin(rotx/2) * np.cos(roty/2) * np.cos(rotz/2) - np.cos(rotx/2) * np.sin(roty/2) * np.sin(rotz/2)
            qy = np.cos(rotx/2) * np.sin(roty/2) * np.cos(rotz/2) + np.sin(rotx/2) * np.cos(roty/2) * np.sin(rotz/2)
            qz = np.cos(rotx/2) * np.cos(roty/2) * np.sin(rotz/2) - np.sin(rotx/2) * np.sin(roty/2) * np.cos(rotz/2)
            qw = np.cos(rotx/2) * np.cos(roty/2) * np.cos(rotz/2) + np.sin(rotx/2) * np.sin(roty/2) * np.sin(rotz/2)
 
           
            #print(predicted_pos[3:-1])
            bones_pos[rb_index][frame_index] = predicted_pos[0:3]
            orientations[rb_index][frame_index] = [qx, qy, qz, qw]
            #print("fourth", bones_pos[rb_index][frame_index])



bones_pos = np.moveaxis(bones_pos, 1, 0)
orientations = np.moveaxis(orientations, 1, 0)
#print(orientations[0][0])
rotationmatrix = quaternion_to_rotation_matrix(orientations[0][0])
origin = np.array([0,0,0])
vect_x = np.array(rotationmatrix) @ np.array([1,0,0])
vect_y = np.array(rotationmatrix) @ np.array([0,1,0])
vect_z = np.array(rotationmatrix) @ np.array([0,0,1])

colors = [[1, 0, 0] for i in range(len(body_edges))]

#Rigidbody
rigidbody = o3d.geometry.LineSet()
rigidbody.points = o3d.utility.Vector3dVector((bones_pos[0][0], vect_x + bones_pos[0][0], vect_y + bones_pos[0][0], vect_z + bones_pos[0][0]))
center_rigidbody = rigidbody.get_center()
rigidbody.lines = o3d.utility.Vector2iVector(body_edges)
rigidbody.colors = o3d.utility.Vector3dVector(colors)



############################################
#MARKERS
markers = take.markers

marker_pos = []

if len(markers) > 0:
    for body in markers: 
        bones_markers = take.markers[body]
        marker_pos.append(bones_markers.positions)
        
        
print("The len of marker_pos is", len(marker_pos))



for rb_index, rb_data in enumerate(marker_pos):
    #print(f"marker index : {rb_index}, marker data: {rb_data}")
    
    for frame_index, frame_data in enumerate(rb_data):
        #print(f"frame_Index: {frame_index}, frame_data: {frame_data}")
        frame_data = rb_data[frame_index]
        if frame_data != None:
            x = frame_data[0]
            y = frame_data[1]
            z = frame_data[2]
            kalman_fun_pos(x,y,z)
            
        if frame_data is None: 
            #print("frame index",frame_index)
            filtered_frames.append(frame_index)
            #print("first",frame_data)
            #print("previous", rb_data[frame_index-1])
            predicted_pos = [current_pre[0,0], current_pre[1,0], current_pre[2,0]]
            #print("second", frame_data)
            x = predicted_pos[0]
            y = predicted_pos[1]
            z = predicted_pos[2]
            kalman_fun_pos(x,y,z)
           
            #print("fourth", bones_pos[rb_index][frame_index])
            marker_pos[rb_index][frame_index] = predicted_pos
            #print("fourth", marker_pos[rb_index][frame_index])

print("indexes filtered", filtered_frames)
   
     
new_marker_pos = np.moveaxis(marker_pos, 1, 0)

black_colors = [[0, 0, 0] for i in range(len(markers))]
keypoints_m = o3d.geometry.PointCloud()
keypoints_m.points = o3d.utility.Vector3dVector(new_marker_pos[0])
keypoints_m.colors= o3d.utility.Vector3dVector(black_colors)


# Saving video 
output_video = r"..\Videos\rigidbody_KF_60fps.avi"

frame_rate = 60 
frame_width = 1000
frame_height = 1000
fourcc = cv2.VideoWriter.fourcc(*'XVID')
video_writer = cv2.VideoWriter(output_video, fourcc, frame_rate, (frame_width, frame_height))

vis = o3d.visualization.Visualizer()
control = vis.get_view_control()
vis.create_window(window_name = "Rigid Body Kalman Filter", width = 1000, height = 1000)

# Plot the grid
grid = utils.ground_grid_xz(size=10, step=1)
vis.add_geometry(grid)

# This plot the body
#vis.add_geometry(rigidbody)
#vis.add_geometry(keypoints)
vis.add_geometry(keypoints_m)

# move the camera backwards to get everything in frame
vis.get_view_control().camera_local_translate(-6,0,0)
vis.get_view_control().change_field_of_view(step=0.1)
vis.get_view_control().set_constant_z_far(10)


time.sleep(0)
for i in range(1,3451):
    #print(i)
    new_markers = new_marker_pos[i]
    rotationmatrix = quaternion_to_rotation_matrix(orientations[i][0])
    vect_x = np.array(rotationmatrix) @ np.array([1,0,0])
    vect_y = np.array(rotationmatrix) @ np.array([0,1,0])
    vect_z = np.array(rotationmatrix) @ np.array([0,0,1])
    #new_joints = (bones_pos[i][0], vect_x + bones_pos[i][0], vect_y + bones_pos[i][0], vect_z + bones_pos[i][0])
    center_skel = rigidbody.get_center()
    #rigidbody.points = o3d.utility.Vector3dVector(new_joints)
    #keypoints.points = o3d.utility.Vector3dVector(new_joints)
    keypoints_m.points = o3d.utility.Vector3dVector(new_markers)
    #print(new_joints)
    # This plot the entire skeleton
    #vis.update_geometry(rigidbody)
    #vis.update_geometry(keypoints)
    vis.update_geometry(keypoints_m)
    vis.update_renderer()
    vis.poll_events()
    
    frame = np.asanyarray(vis.capture_screen_float_buffer(do_render=True)) * 255
    frame = frame.astype(np.uint8)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    video_writer.write(frame_bgr)

    time.sleep(0)
    
    if not vis.poll_events():
        break
    
video_writer.release()
vis.destroy_window()

    
vis.run()



##############################
# Plotting for results comparison 

filtered_markers_data = np.array(marker_pos)
print(f"The shape of interpolated_markers_data is:")
print(filtered_markers_data.shape)

# 3d plot 
figure = plt.figure(figsize=(10,8))
ax = figure.add_subplot(111, projection='3d')

# (num_markers, num_frames, 3) -> Extract for handling
num_markers, num_frames, _ = filtered_markers_data.shape

for marker_idx in range(num_markers):
    x = filtered_markers_data[marker_idx, :, 0]
    y = filtered_markers_data[marker_idx, :, 1]
    z = filtered_markers_data[marker_idx, :, 2]
    
    # Plot trajectory 
    ax.plot(x,y,z, label=f"Maker {marker_idx}", alpha = 0.8)
    
ax.set_title("£d Trajectories of Markers")
ax.set_xlabel('X Coord')
ax.set_ylabel('Y Coord')
ax.set_zlabel('Z Coord')
ax.legend()
ax.view_init(elev=30, azim=120) # viewing angle

plt.show()


# Plotting for results comparison 

interpolated_markers_data = np.array(filtered_markers_data)
print(f"The shape of interpolated_markers_data is:")
print(filtered_markers_data.shape)

# 3d plot 
figure1 = plt.figure(figsize=(10,8))
ax1 = figure1.add_subplot(111, projection='3d')

# (num_markers, num_frames, 3) -> Extract for handling
num_markers, num_frames, _ = filtered_markers_data.shape


for marker_idx in range(num_markers):
    x = filtered_markers_data[marker_idx, :, 0]
    y = filtered_markers_data[marker_idx, :, 1]
    z = filtered_markers_data[marker_idx, :, 2]
    
    # Plot trajectory 
    ax1.plot(x,y,z, label=f"Maker {marker_idx}", alpha = 0.8)
    
ax1.set_title("3d Trajectories of Markers")
ax1.set_xlabel('X Coord')
ax1.set_ylabel('Y Coord')
ax1.set_zlabel('Z Coord')
ax1.legend()
ax1.view_init(elev=30, azim=120) # viewing angle



# Second plot for zoomed single marker 
slected_marker_index = 1 
start_frame = 195
end_frame = 214

selected_marker_data = interpolated_markers_data[slected_marker_index, start_frame:end_frame, :]

x = selected_marker_data[:, 0]
y = selected_marker_data[:, 1]
z = selected_marker_data[:, 2]

figure2 = plt.figure(figsize=(10,8))
ax2 = figure2.add_subplot(111, projection='3d')

ax2.plot(x,y,z, label=f"Maker {slected_marker_index} for Frames: {start_frame} - {end_frame}", alpha = 0.8, color = 'r')

ax2.set_title(f"3d Trajectory of Marker {slected_marker_index} for Frames: {start_frame} - {end_frame}")
ax2.set_xlabel('X Coord')
ax2.set_ylabel('Y Coord')
ax2.set_zlabel('Z Coord')
ax2.legend()
ax2.view_init(elev=30, azim=120) # viewing angle

plt.show()