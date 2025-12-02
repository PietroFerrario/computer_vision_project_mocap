import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import open3d as o3d
import time
import numpy as np
import utils as utils
import cv2

# Load the Optitrack CSV file parser module.
import optitrack.csv_reader as csv
from optitrack.geometry import *

# Find the path to the test data file located alongside the script.

# Skeleton 360fps 
#filename = r"..\Material\360fps\skeleton.csv"

# Skeleton 60fps 
filename = r"..\Material\360fps\skeleton.csv"

# Skeleton demo
#filename = "C:\\Users\piefe\Desktop\Computer Vision Project\MotionCaptureLaboratory-main\python\demo\Take 2022-03-28 03.51.46 PM.csv"

#Rigid Body 60fps 
#filename = r"..\Material\360fps\rigidbody.csv"

# Read the file.
take = csv.Take().readCSV(filename)

# Print out some statistics
print("Found rigid bodies:", take.rigid_bodies.keys(), "\nThe n of rigid bodies to print is", len(take.rigid_bodies.keys()))
print("~~~~~~~~~~~~~~~")
print("\nFound markers:", take.markers.keys(),  "\nThe n of markers to print is", len(take.markers.keys()))
print("~~~~~~~~~~~~~~~")

############################################
#BODIES 

# Process the first rigid body into a set of planes.
bodies = take.rigid_bodies

# for now:
xaxis = [1,0,0]
yaxis = [0,1,0]

body_edges = [[0,1],[1,2],[2,3],[3,4],[3,5],[5,6],[6,7],[7,8],[3,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],
                [0,16],[16,17],[17,18],[18,20],[15,19]]

bones_pos = []
if len(bodies) > 0:
    for body in bodies: 
        bones = take.rigid_bodies[body]
        bones_pos.append(bones.positions)
        # for pos,rot in zip(body.positions, body.rotations):
        #     if pos is not None and rot is not None:
        #         xaxis, yaxis = quaternion_to_xaxis_yaxis(rot)
                # plane = rs.PlaneFromFrame(pos, xaxis, yaxis)

                # # create a visible plane, assuming units are in meters
                # rs.AddPlaneSurface( plane, 0.1, 0.1 )
              
for i, arr in enumerate(bones_pos):
    #print(i)
    #print(arr)
    for j, lis in enumerate(arr):
        #print(j)
        if lis is None and j > 0:
           arr[j] = arr[j-1]

#print(bones_pos)
    
bones_pos = np.moveaxis(bones_pos, 1, 0)


colors = [[1, 0, 0] for i in range(len(body_edges))]
keypoints = o3d.geometry.PointCloud()
keypoints.points = o3d.utility.Vector3dVector(bones_pos[0])
keypoints_center = keypoints.get_center()
#keypoints.points = o3d.utility.Vector3dVector(bones_pos[0])
skeleton_joints = o3d.geometry.LineSet()
skeleton_joints.points = o3d.utility.Vector3dVector(bones_pos[0])
center_skel = skeleton_joints.get_center()
#skeleton_joints.points = o3d.utility.Vector3dVector(bones_pos[0])
skeleton_joints.lines = o3d.utility.Vector2iVector(body_edges)
skeleton_joints.colors = o3d.utility.Vector3dVector(colors)


############################################
#MARKERS
markers = take.markers

marker_pos = []

if len(markers) > 0:
    for body in markers: 
        bones_markers = take.markers[body]
        marker_pos.append(bones_markers.positions)
        

for marker_index, marker_data in enumerate(marker_pos):
    #print(f"marker_Index: {marker_index}")
    to_discard_frame = []
    
    for frame_index, frame_data in enumerate(marker_data):
        #print(f"frame_Index: {frame_index}, frame_data: {frame_data}")
        discard_frame = False
        
        if frame_data is None: 
            discard_frame = True
        
        if discard_frame:
            to_discard_frame.append(frame_index)
        
for i, arr in enumerate(marker_pos):
    for j, lis in enumerate(arr):
       if lis is None and j > 0:
           arr[j] = arr[j-1]


filtered_marker_pos = []


        
print(f"the frames to discard are {to_discard_frame}")
           
marker_pos = np.moveaxis(marker_pos, 1, 0)
print("The lenght of marker_pos", len(marker_pos))

black_colors = [[0, 0, 0] for i in range(len(markers))]
keypoints_m = o3d.geometry.PointCloud()
keypoints_m.points = o3d.utility.Vector3dVector(marker_pos[0])
keypoints_m.colors= o3d.utility.Vector3dVector(black_colors)
'''
# Saving video 
output_video = r"..\Videos\skeleton_csv_video_360fps.avi"

frame_rate = 360 
frame_width = 500
frame_height = 500
fourcc = cv2.VideoWriter.fourcc(*'XVID')
video_writer = cv2.VideoWriter(output_video, fourcc, frame_rate, (frame_width, frame_height))
'''        

vis = o3d.visualization.Visualizer()

vis.create_window(window_name = "Skeleton from CSV file", width = 500, height = 500)

# Plot the grid
grid = utils.ground_grid_xz(size=10, step=1)
vis.add_geometry(grid)

# Plot the entire skeleton
vis.add_geometry(skeleton_joints)
vis.add_geometry(keypoints)

vis.add_geometry(keypoints_m)

view_control = vis.get_view_control()
view_control.scale(1000)

time.sleep(0)
for i in range(1, len(bones_pos)):
    #print(i)
    new_joints = bones_pos[i]
    new_markers = marker_pos[i]
    # center_skel = skeleton_joints.get_center()
    skeleton_joints.points = o3d.utility.Vector3dVector(new_joints)
    keypoints.points = o3d.utility.Vector3dVector(new_joints)
    keypoints_m.points = o3d.utility.Vector3dVector(new_markers)
    #print(new_joints)
    #print(new_markers)
    # This plot the entire skeleton
    vis.update_geometry(skeleton_joints)
    vis.update_geometry(keypoints)
    vis.update_geometry(keypoints_m)
    
    vis.update_renderer()
    vis.poll_events()
    '''    # Capture frame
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


        
    