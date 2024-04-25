import numpy as np
from scipy.spatial.transform import Rotation

"""
##### Transformation wrist_camera_color_optical_frame to panda_EE #####
## GET VALUES THROUGH: rosrun tf2_tools echo.py panda_EE wrist_camera_color_optical_frame

# Translation vector
# [0.065, -0.034, -0.169]
color_T_EE_translation = np.array([0.065, -0.034, -0.169])

# Rotation in quaternion form
# [0.022, 0.002, 0.699, 0.715]
color_T_EE_quaternion = np.array([0.022, 0.002, 0.699, 0.715])

# Convert quaternion to rotation matrix
color_T_EE_rotation_matrix = Rotation.from_quat(color_T_EE_quaternion).as_matrix()

# Create homogeneous transformation matrix
color_T_EE = np.eye(4)
color_T_EE[:3, :3] = color_T_EE_rotation_matrix
color_T_EE[:3, 3] = color_T_EE_translation

print("Homogeneous Transformation Matrix panda_EE to wrist_camera_color_optical_frame:")
print(color_T_EE)
"""

##### Transformation Matrix wrist_camera_color_optical_frame to panda_EE with 11cm Gripper #####
matrix_values = np.array([
    -0.000635843489946053, 0.999576779304541,    0.02908363763729327, 0.0,
    -0.9983996226575818,  -0.002279208718435122, 0.05650662514091893, 0.0,
     0.05654899804819548, -0.02900116347284877,  0.99797852849496,    0.0,
     0.0540943281680339,  -0.03271005826866803, -0.09096183776607396, 1.0
])
color_T_EE11 = matrix_values.reshape((4, 4)).T
print("Homogeneous Transformation Matrix panda_EE11 to wrist_camera_color_optical_frame:")
print(color_T_EE11)


##### Transformation Matrix wrist_camera_color_optical_frame to panda_EE with 19cm Gripper #####
matrix_values2 = np.array([
     0.008706014812676299, 0.9995067359535909,   0.03017432831862827, 0.0,
    -0.9986968068989573,   0.007173514442645246, 0.05052948228873826, 0.0,
     0.05028810193185075, -0.03057491576341746,  0.9982666383938472,  0.0,
     0.05860357740923956, -0.03218196290084549, -0.1680513842612315,  1.0
])
color_T_EE19 = matrix_values2.reshape((4, 4)).T
print("Homogeneous Transformation Matrix panda_EE19 to wrist_camera_color_optical_frame:")
print(color_T_EE19)


##### Transformation wrist_camera_link to wrist_camera_color_optical_frame #####
## GET VALUES THROUGH: rosrun tf2_tools echo.py wrist_camera_link wrist_camera_color_optical_frame

# Translation vector
wrist_camera_T_color_translation = np.array([0, 0.015, 0])

# Rotation in quaternion form
wrist_camera_T_color_quaternion = np.array([-0.501, 0.499, -0.498, 0.502])

# Convert quaternion to rotation matrix
wrist_camera_T_color_rotation_matrix = Rotation.from_quat(wrist_camera_T_color_quaternion).as_matrix()

# Create homogeneous transformation matrix
wrist_camera_T_color = np.eye(4)
wrist_camera_T_color[:3, :3] = wrist_camera_T_color_rotation_matrix
wrist_camera_T_color[:3, 3] = wrist_camera_T_color_translation

print("Homogeneous Transformation Matrix wrist_camera_link TO wrist_camera_color_optical_frame:")
print(wrist_camera_T_color)

# Calculate the inverse of the wrist_camera_T_color matrix
inv_wrist_camera_T_color = np.linalg.inv(wrist_camera_T_color)


##### Calculate Transformation wrist_camera_link to panda_EE11 #####

# Multiply the two transformation matrices
wrist_camera_link_T_EE11 = np.dot(color_T_EE11, inv_wrist_camera_T_color)

print("Homogeneous Transformation Matrix panda_EE11 to wrist_camera_link:")
print(wrist_camera_link_T_EE11)


##### Calculate Transformation wrist_camera_link to panda_EE19 #####

# Multiply the two transformation matrices
wrist_camera_link_T_EE19 = np.dot(color_T_EE19, inv_wrist_camera_T_color)

print("Homogeneous Transformation Matrix panda_EE19 to wrist_camera_link:")
print(wrist_camera_link_T_EE19)