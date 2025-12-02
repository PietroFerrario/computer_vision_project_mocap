import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import open3d as o3d
import time
from tqdm import tqdm
import numpy as np
from scipy.spatial.transform import Rotation as R 
from scipy.spatial.transform import Slerp
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import utils as utils
import cv2


# Load the Optitrack CSV file parser module.
import optitrack.csv_reader as csv
from optitrack.geometry import *


# Find the path to the test data file located alongside the script.

#Rigid Body 60fps 
filename = r"..\Material\60fps\rigidbody_modified.csv"


# Read the file.
take = csv.Take().readCSV(filename)

# Print out some statistics
print("Found rigid bodies:", take.rigid_bodies.keys())
print("~~~~~~~~~~~~~~~")
print("Found markers:", take.markers.keys())

############################################
#FUNCTIONS 

def interpolate_masked_values(data, mask_value): 
    data = np.array(data)
    for rb_index, rb_data in enumerate(data): 
        rb_data = np.array(rb_data)
        #print(rb_data)
        masked_indices = np.where(rb_data[:,0] == mask_value)[0] 
        #print("masked indices for element", rb_index, masked_indices)
        if len(masked_indices) > 0: 
            i = 0 
            while i < len(masked_indices): 
                start_index = masked_indices[i]
                end_index = start_index 
                while end_index + 1 in masked_indices: 
                    end_index += 1
                    
                if start_index == 0 or end_index == len(rb_data) -1: 
                    i = end_index +1 
                    continue 
                
                #print("start index",start_index)
                #print("end index",end_index)
                prev_valid_index = start_index -1 
                next_valid_index = end_index + 1
                
                prev_valid_value = rb_data[prev_valid_index]
                next_valid_value = rb_data[next_valid_index]
                
                num_missing = end_index - start_index + 1
                
                for j in range(num_missing):
                    interpolated_value = prev_valid_value + (next_valid_value - prev_valid_value) * (j+1)/(num_missing+1)
                    rb_data[start_index + j] = interpolated_value 
                    
                i = masked_indices.tolist().index(end_index) +1
            
        data[rb_index] = rb_data.tolist()
             
    return data.tolist()

# Cubic Spline Interpolation
def cs_interpolate_masked_values(data, mask_value = -999.0):
    data = np.array(data)
    for rb_index, rb_data in enumerate(data): 
        rb_data = np.array(rb_data)
        
        # Interpolate over the 3 dimension separately
        for dim in range(rb_data.shape[1]): 
            valid_indices = np.where(rb_data[:, dim] != mask_value)[0]
            masked_indices = np.where(rb_data[:, dim] == mask_value)[0]
        
            if len(valid_indices) == 0:
            # No valid data to interpolate
                print(f"Rigid body {rb_index}, dimension {dim}: No valid data available.")
                continue
        
            if len(valid_indices) == len(rb_data): 
                print(f"{rb_index} element has no missing data")
                continue
                
            if 0 in masked_indices:
                print(f"{rb_index} element has no missing initial value ")
                
            if (len(rb_data) - 1) in masked_indices: 
                print(f"{rb_index} element has no missing final value ")
                
            # Spline interpolation 
            valid_values = rb_data[valid_indices, dim]
            #print(f"Valid indices: {valid_indices}")
            #print(f"Masked indices: {masked_indices}")
            spline = CubicSpline(valid_indices, valid_values, extrapolate = True)
            rb_data[masked_indices, dim] = spline(masked_indices)
        # Update
        data[rb_index] = rb_data
            
    return data.tolist()

# Interpolate orientations using SLERP 
def interpolate_quaternions(quaternions, mask_value):
    quaternions = np.array(quaternions)
    
    for rb_index, rb_data in enumerate(quaternions):
        rb_data = np.array(rb_data)
        masked_indices = np.where(rb_data[:,0] == mask_value)[0]
        
        if len(masked_indices) > 0:
            i = 0 
            while i < len(masked_indices):
                start_index = masked_indices[i]
                end_index = start_index 
                while end_index + 1 in masked_indices:
                    end_index += 1
                    
                if start_index == 0 or end_index == len(quaternions) -1:
                    i = end_index + 1 
                    continue 
                
                prev_valid_index = start_index - 1
                next_valid_index = end_index + 1 
                
                prev_valid_quat = rb_data[prev_valid_index]
                next_valid_quat = rb_data[next_valid_index]
                
                num_missing = end_index - start_index + 1
                
                key_times = [0, num_missing + 1]
                key_rots = R.from_quat([prev_valid_quat, next_valid_quat])
                slerp = Slerp(key_times, key_rots)
                
                missing_times = np.arange(1, num_missing +1)
                interpolated_rots = slerp(missing_times).as_quat()
                
                for j in range(num_missing):
                    quaternions[rb_index, start_index + j] = interpolated_rots[j]
                    
                i = masked_indices.tolist().index(end_index) + 1
                
        
    return quaternions.tolist()


def compute_first_frame(data, mask_value):
    data = np.array(data)
    print("First frame data for all markers:")
    print(data[:, 0, :])
    num_markers, num_frames, _ = data.shape
    
    if num_frames < 1:
        print("Data does not have enough frame")
    
    missing_first_frame = {}
    
    # Find reference frame -> all markers have positions
    for frame_idx in range(1, num_frames): 
        if np.all(data[:, frame_idx, :] != mask_value):
            reference_frame = frame_idx
            print(f" Reference frame found at {frame_idx}")
            break
        else:
            print(f"Frame {frame_idx} doesn't have all markers with valid positions")
    
    # Check markers missing data in first frame
    for marker_idx in range(num_markers):
        print(f"Marker {marker_idx}, First frame: {data[marker_idx, 0, :]}")
        print(f"Condition check: {data[marker_idx, 0, :] == mask_value}")
        if np.any(data[marker_idx, 0, :] == mask_value):
            print(f"Marker {marker_idx} has missing data in the first frame!")
        
        if np.any(data[marker_idx, 0, :] == mask_value):
            
            # Calculate relative vectors in the reference frame
            reference_position = data[marker_idx, reference_frame, :]
            relative_offsets = data[:, reference_frame, :] - reference_position
            
            # Compute missing position      
            other_markers = np.delete(data[:,0,:], marker_idx, axis = 0)       # (num_markers, 3)
            valid_other_markers = other_markers[np.all(other_markers!= mask_value, axis=1)]
            print(f"Valid other markers for marker {marker_idx}: {valid_other_markers}")

            
            if len(valid_other_markers) > 0:
                # Position estimation using offsets
                estimated_position = reference_position + np.mean(relative_offsets, axis = 0)
                missing_first_frame[marker_idx] = estimated_position
                print(f"The estimated position is: {estimated_position}")
                
                # Update data
                data[marker_idx, 0, :] = estimated_position
            else:
                print(f"Unable to compute first frame position for marker {marker_idx}")
    
    print("Updated first frame data for all markers:")
    print(data[:, 0, :])
    
                
    return  missing_first_frame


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
              
#~~~~~~~~~~~~~~~~ 
# Bodies Positions 
#~~~~~~~~~~~~~~~~

print("positional data before masking", positional_data[0][10:17])

mask_value = -999.0

for rb_index, rb_data in enumerate(positional_data):
    for frame_index, frame_data in enumerate(rb_data):
        if frame_data == None:
            x = mask_value
            y = mask_value
            z = mask_value

            positional_data[rb_index][frame_index] = [x, y, z]
            

print("positional body data after masking", positional_data[0][10:17])

#interpolated_body_data = interpolate_masked_values(positional_data, mask_value)
interpolated_body_data = cs_interpolate_masked_values(positional_data, mask_value)
print("Interpolated data:", interpolated_body_data[0][10:17])

new_body_data = np.moveaxis(interpolated_body_data, 1, 0)

#~~~~~~~~~~~~~~~~ 
# Bodies Orientations
#~~~~~~~~~~~~~~~~
print("\nquaternions before masking", orientations[0][10:17])

mask_value = -999.0

for rb_index, rb_data in enumerate(orientations):
    for frame_index, frame_data in enumerate(rb_data):
        if frame_data == None:
            x = mask_value
            y = mask_value
            z = mask_value
            w = mask_value

            orientations[rb_index][frame_index] = [x, y, z, w]
            

print("\nquaternions after masking", orientations[0][10:17])

interpolated_quaternions = interpolate_quaternions(orientations, mask_value)

print("\nquaternions after interpolation", interpolated_quaternions[0][10:17])


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Rigid Body Preparation to plot
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

new_positional_data = np.moveaxis(interpolated_body_data, 1, 0)
new_orientations = np.moveaxis(interpolated_quaternions, 1, 0)
#print(orientations[0][0])
rotationmatrix = quaternion_to_rotation_matrix(orientations[0][0])
origin = np.array([0,0,0])
vect_x = np.array(rotationmatrix) @ np.array([1,0,0])
vect_y = np.array(rotationmatrix) @ np.array([0,1,0])
vect_z = np.array(rotationmatrix) @ np.array([0,0,1])


red_colors = [[1, 0, 0] for i in range(len(body_edges))]

#Rigidbody
rigidbody = o3d.geometry.LineSet()
rigidbody.points = o3d.utility.Vector3dVector((new_positional_data[0][0], vect_x + new_positional_data[0][0], vect_y + new_positional_data[0][0], vect_z + new_positional_data[0][0]))
center_rigidbody = rigidbody.get_center()
rigidbody.lines = o3d.utility.Vector2iVector(body_edges)
rigidbody.colors = o3d.utility.Vector3dVector(red_colors)

blue_colors = [[0, 0, 1] for i in range(len(body_edges))]
keypoints = o3d.geometry.PointCloud()
keypoints.points = o3d.utility.Vector3dVector(new_body_data[0])
keypoints_center = keypoints.get_center()

##########################################
# MARKERS
markers = take.markers
marker_pos = []

if len(markers) > 0:
    for body in markers: 
        body_markers = take.markers[body]
        marker_pos.append(body_markers.positions)
        
for rb_index, rb_data in enumerate(marker_pos):
    for frame_index, frame_data in enumerate(rb_data):
        if frame_data == None:
            x = mask_value
            y = mask_value
            z = mask_value

            marker_pos[rb_index][frame_index] = [x, y, z]
        
#print("The len of marker_pos is", len(marker_pos)) 
print("\npositional data for markers after masking", marker_pos[0][203:213])

# Compute first missing frame
missing_first_frame = compute_first_frame(marker_pos, mask_value)
# Update the markers
for marker_idx, pos in missing_first_frame.items():
    marker_pos[marker_idx][0] = pos

print("\npositional data for markers computing first frame coordinates", marker_pos[5][0:18])

#interpolated_markers_data = interpolate_masked_values(marker_pos, mask_value)
interpolated_markers_data = cs_interpolate_masked_values(marker_pos, mask_value)

print("\npositional data for markers after interpolation", interpolated_markers_data[5][0:18])

new_markers_data = np.moveaxis(interpolated_markers_data, 1, 0)

black_colors = [[0, 0, 0] for i in range(len(markers))]
keypoints_m = o3d.geometry.PointCloud()
keypoints_m.points = o3d.utility.Vector3dVector(new_markers_data[0])
keypoints_m.colors= o3d.utility.Vector3dVector(black_colors)


#############################
#Visualization 

'''
# Saving video 
output_video = r"..\Videos\rigidbody_interpolation_60fps.avi"

frame_rate = 60 
frame_width = 1000
frame_height = 1000
fourcc = cv2.VideoWriter.fourcc(*'XVID')
video_writer = cv2.VideoWriter(output_video, fourcc, frame_rate, (frame_width, frame_height))
'''

vis = o3d.visualization.Visualizer()
control = vis.get_view_control()
vis.create_window(window_name = "Rigid Body Interpolation", width = 1000, height = 1000)

# Plot the grid
grid = utils.ground_grid_xz(size=10, step=1)
vis.add_geometry(grid)

# This plot the body
vis.add_geometry(rigidbody)
vis.add_geometry(keypoints)
vis.add_geometry(keypoints_m)

# move the camera backwards to get everything in frame
vis.get_view_control().camera_local_translate(-6,0,0)
vis.get_view_control().change_field_of_view(step=0.1)
vis.get_view_control().set_constant_z_far(10)


time.sleep(0)
for i in range(1,3451):
    #print(i)
    new_markers = new_markers_data[i]
    new_body = new_body_data[i]
    rotationmatrix = quaternion_to_rotation_matrix(new_orientations[i][0])
    vect_x = np.array(rotationmatrix) @ np.array([1,0,0])
    vect_y = np.array(rotationmatrix) @ np.array([0,1,0])
    vect_z = np.array(rotationmatrix) @ np.array([0,0,1])
    new_joints = (new_positional_data[i][0], vect_x + new_positional_data[i][0], vect_y + new_positional_data[i][0], vect_z + new_positional_data[i][0])
    #center_skel = rigidbody.get_center()
    rigidbody.points = o3d.utility.Vector3dVector(new_joints)
    keypoints.points = o3d.utility.Vector3dVector(new_joints)
    keypoints_m.points = o3d.utility.Vector3dVector(new_markers)
    #print(new_joints)
    # This plot the entire skeleton
    vis.update_geometry(rigidbody)
    vis.update_geometry(keypoints)
    vis.update_geometry(keypoints_m)
    vis.update_renderer()
    vis.poll_events()
    ''''
    frame = np.asanyarray(vis.capture_screen_float_buffer(do_render=True)) * 255
    frame = frame.astype(np.uint8)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    video_writer.write(frame_bgr)
    '''
    time.sleep(0)
    
    if not vis.poll_events():
        break
    
#video_writer.release()
vis.destroy_window()
    
vis.run()


##############################
# Plotting for results comparison 

interpolated_markers_data = np.array(interpolated_markers_data)
print(f"The shape of interpolated_markers_data is:")
print(interpolated_markers_data.shape)

# 3d plot 
figure1 = plt.figure(figsize=(10,8))
ax1 = figure1.add_subplot(111, projection='3d')

# (num_markers, num_frames, 3) -> Extract for handling
num_markers, num_frames, _ = interpolated_markers_data.shape


for marker_idx in range(num_markers):
    x = interpolated_markers_data[marker_idx, :, 0]
    y = interpolated_markers_data[marker_idx, :, 1]
    z = interpolated_markers_data[marker_idx, :, 2]
    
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