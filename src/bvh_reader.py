import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
os.environ["NUMPY_EXPERIMENTAL_DTYPE_API"]="1"
import numpy as np 
import bvh_reader.bvh_file as bvh
import utils as utils


# Opening the 60p file 
#filename = r"..\Material\60fps\animation.bvh"

# Opening the 360p file 
filename = r"To Send\Material\360fps\animation.bvh"


animation, joint_names, frame_time = bvh.read_bvh(filename)

animation_pos = animation.positions
animation_rot = animation.rotations
offsets = animation.offsets
parents = animation.parents

# Print extracted information
print("Number of Joints:", len(joint_names))
print("The names of the Joints are:", joint_names)
print("Number of Frames:", len(animation_pos))
print("The joints Offsets are:", offsets)
print("The Parents are:", parents)

# Extracting the edges 
edges = []

for child_index, parent_index in enumerate(parents):
    if parent_index == 0:
        continue  # Skip the root joint
    edges.append([child_index, parent_index])  # Add edge connecting child to parent

print("The Edges (joints connected to eachother) are:", edges)
print("Number of Edges:", len(edges))

# Extracting the position informations
joint_pos = [[] for _ in range(len(joint_names))]

for frame_index, frame_data in enumerate(animation_pos):
    for joint_index, joint_data in enumerate(frame_data):
        x, y, z = joint_data
        joint_pos[joint_index].append([x, y, z])
        
# Extracting the rotation informations 
joint_rot = [[] for _ in range(len(joint_names))]
for frame_index, frame_data in enumerate(animation_pos):
    for joint_index, joint_data in enumerate(frame_data):
      x, y, z = joint_data
      joint_rot[joint_index].append([x, y, z])
     

joint_pos = np.moveaxis(joint_pos, 1, 0)
joint_rot = np.moveaxis(joint_rot, 1, 0)

#joint_pos are almost the same as offset, except for the location of the hips
print("Joint rotations of first frame: ", joint_rot[0])

