# Bachelor Project - Simon Krülle

## Project Overview
This Bachelor Project by Simon Krülle compares two object reconstruction and grasp generation methods: "GraspNeRF" and "VGN".
GraspNeRF is a Neural Radiance Fields (NeRF) based Scene Reconstruction and 6DoF Grasp Generation method, using RGB images.
VGN is preliminary grasp detection method using depth based TSDF reconstruction for its scene reconstruction.

### Main Document
The main document detailing the project is available in the Bachelor Thesis PDF:
- [Thesis.pdf](Thesis.pdf)

## Repository Structure
The source code for both projects, GraspNeRF and VGN, is organized within respective folders. Both folders share a similar structure.

### Directories
- `GraspNeRF/` - Contains all files related to the GraspNeRF project.
- `VGN/` - Contains all files related to the VGN project.
- `Additional Files/` - Contains additional scripts and images supplied for the project.
- `Videos/` - Contains Videos of successful grasp attempts and error cases.
- `Images/` - Contains Images of the robot setup and the transformation frames.
- `Transform Files for Vision Data Publisher/` - Contains the Transform Files for the Vision Data Generator from Boya 

## Environment Setup
To run both projects, first set up a Python environment that is compatible with both.

### Creating a Python Virtual Environment
```bash
cd /path/to/graspnerf_or_vgn
python3 -m venv --system-site-packages /path/to/venv
source /path/to/venv/bin/activate
```

### Installing Dependencies
Install the required Python packages in the activated virtual environment:
```bash pip3 install -r requirements.txt```

For specific versions of the required packages, check out the **venv_requirements.txt** file, which contains my working venv package versions.
- [**venv_requirements**](venv_requirements.txt)

### Cloning the Vision Data Generator
1. Clone the Vision Data Generator from Boya Zhang @zhang into your ROS workspace from the following repo: 

    [**handeye_calibration**](https://gitlab.cs.uni-tuebingen.de/robots/panda/handeye_calibration/-/tree/devel)


2. Calibate the Robot Workspace using the **handeye_calibration** module. For use with the Panda 1 robot in its current configuration, the transformation files are provided in the `Transform Files for Vision Data Publisher/` folder. These files also contain information on the respective reference links for both projects.

### Robot Setup: Panda 1 Configuration
![Panda 1 configuration](Images/Setup.png)

Note: it is essential that the camera is mounted in this orientation for GraspNeRF, as the network is pretrained to this setup.


### Building and Sourcing the Catkin Workspaces
**GraspNeRF**:
```bash
catkin build graspnerf
source /path/to/catkin_ws/devel/setup.zsh
```
**VGN**:
```bash
catkin build vgn
source /path/to/catkin_ws/devel/setup.zsh
```

## Project Execution

### GraspNeRF
1. Launch the ROS nodes:
    ```roslaunch graspnerf panda_grasp.launch```
2. Execute the grasping script from inside the project folder:
    ```python3 scripts/graspnerf_grasp.py```

### VGN
1. Launch the ROS nodes:
    ```roslaunch vgn panda_grasp.launch```
2. Execute the grasping script from inside the project folder:
    ```python3 scripts/panda_grasp.py```


## Additional Resources
For more information, refer to the GitHub pages of the source projects:
1. **GraspNeRF**: [https://github.com/PKU-EPIC/GraspNeRF](https://github.com/PKU-EPIC/GraspNeRF)
2. **VGN**: [https://github.com/ethz-asl/vgn/tree/devel](https://github.com/ethz-asl/vgn/tree/devel) (devel branch as outlined in thesis)





