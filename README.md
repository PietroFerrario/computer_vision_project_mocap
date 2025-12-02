# MoCap Project for Computer Vision course, University of Trento

This project loads, visualizes, and repairs mocap data, then retargets the animation in Unreal Engine and extracts the skeleton frame by frame.

## First Task
Implemented loaders for CSV, C3D, and BVH mocap files.
Extracted skeleton joints, rigid-body markers, labels, positions, orientations, and hierarchy information.
Visualized all data in a 3D environment (markers, edges, skeleton structure) and generated videos for each format.

- `skeleton_reader_csv.py`: Read and print the skeleton from the csv file 
- `rigidbody_reader_csv.py`: Read and print the rigidbody from the csv file 
- `c3d_reader.py`: Read and print the c3d file 
- `bvh_reader.py`: Read and print the bvh file 


## Second Task 
Handled missing marker positions in the rigid-body CSV caused by occlusions.
Applied two reconstruction methods: a Kalman Filter and Cubic Spline interpolation. Compared both techniques through trajectory plots;

- `RigidB_Kalma.py`: Rigid Body with Kalman Filter
- `RigidBody_interp.py`: Rigid Body with CubicSpline Interpolation 


## Third Task
Retargeted the mocap animation in Unreal Engine, extracted per-frame bone data via an animation blueprint, and overlaid the reconstructed 3D skeleton onto the rendered video.

- `Task3ReadAnimation.py`: Reads JSON animation skeleton and rendered frames, overlays them and saves the video in the Material folder

## Utilities 
- `utils.py`: contains the function to plot the grid 
- `bhv_reader/` folder contains the class to read the .bvh file extension as suggested
- `optitrack/` folder contains the class to read the .bvh file extension as suggested

## Extras: RNN based approach
- `extras/` folder contains the script to run the BI-LSTM Neural Network. Performance was bad so it wasn's selected as an alternative to the Kalman Filter, but the code is still included.

<div align="center">
  <img src="https://github.com/PietroFerrario/computer_vision_project_mocap/blob/main/Material/hello.jpg", width="200">
</div>
