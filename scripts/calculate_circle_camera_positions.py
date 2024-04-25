import tf
import open3d as o3d
import numpy as np
from numpy import sin, cos, pi
import panda_ikfast


# Get the transform from wrist_camera_color_optical_frame to panda_EE
def get_transform_camera_to_panda_EE():
    # values obtained by command: rosrun tf2_tools echo.py wrist_camera_color_optical_frame panda_EE
    translation = np.array([0.043, 0.064, 0.151])
    rotation = np.array([-0.026, -0.015, -0.712, 0.701])  # Quaternion [x, y, z, w]

    c_T_ee = np.eye(4)
    c_T_ee[:3, 3] = translation
    c_T_ee[:3, :3] = tf.transformations.quaternion_matrix(rotation)[:3, :3]

    return c_T_ee

# Get the transform from wrist_camera_color_optical_frame to panda_link8
def get_transform_camera_to_panda_link8():
    translation = np.array([0.020166, -0.063915, 0.021385])
    rotation = np.array([0.029619, -0.00536229, 0.38655,0.921777])  # Quaternion [x, y, z, w]
    
    tf_8_T_c = np.eye(4)
    tf_8_T_c[:3, 3] = translation
    tf_8_T_c[:3, :3] = tf.transformations.quaternion_matrix(rotation)[:3, :3]

    return np.linalg.inv(tf_8_T_c)


# Get positions on a circle with radius=0.5, polar angle theta=pi/6 (30 degrees) and alpha in [0, 2pi]
def get_circle_pos(alpha, radius, theta_degrees):
    theta = np.radians(theta_degrees)
    z = -np.array([radius * sin(theta) * cos(alpha),
          radius * sin(theta) * sin(alpha),
          radius * cos(theta)])
    norm_z = np.linalg.norm(z)
    z_normalized = z / norm_z

    x = np.array([cos(pi/2 -alpha), -sin(pi/2 -alpha), 0])
    norm_x = np.linalg.norm(x)
    x_normalized = x / norm_x

    y = np.cross(z, x)
    norm_y = np.linalg.norm(y)
    y_normalized = y / norm_y

    # task frame to camera matrix
    t_T_c = np.eye(4)
    t_T_c[:3,0] = x_normalized
    t_T_c[:3,1] = y_normalized
    t_T_c[:3,2] = z_normalized
    t_T_c[:3,3] = -z 

    return t_T_c


def get_stationary_pos(alpha, height=0.5):
    # Camera position
    position = np.array([0, 0, height])

    # Rotation matrix about z-axis
    rotation_matrix = np.array([
        [cos(alpha),   sin(alpha), 0],
        [sin(alpha),  -cos(alpha), 0],
        [0, 0, -1]
    ])

    # Camera frame transformation matrix
    t_T_c = np.eye(4)
    t_T_c[:3,  3] = position
    t_T_c[:3, :3] = rotation_matrix

    return t_T_c


def main(nbr_transformations=6, radius=0.5, theta_degrees=30, visualize=False):
    # Transformation Matrix origin to task frame o_T_t
    matrix_values = np.array([
        1.0,  0.0,  0.0,  0.40,     # Task frame is ~40cm in front of the origin
        0.0,  1.0,  0.0,  0.0,
        0.0,  0.0,  1.0,  0.0,
        0.0,  0.0,  0.0,  1.0
    ])
    o_T_t = matrix_values.reshape((4, 4))
    # print(f"Homogeneous Transformation Matrix origin to task frame o_T_t: \n {o_T_t} \n")

    c_T_8 = get_transform_camera_to_panda_link8()

    # shift_in_radians = np.radians(25)
    for shift_in_radians in [np.radians(angle) for angle in  range(0,360,1)]:
        tf_o3d = []
        end_effector_positions = []
        for alpha in np.linspace(shift_in_radians, 2 * pi + shift_in_radians, nbr_transformations, endpoint=False):

            t_T_c = get_circle_pos(alpha, radius, theta_degrees)
            # t_T_c = get_stationary_pos(alpha, height=0.5)
            print(f"Camera Positions in Task frame with Alpha = {alpha} \n {o_T_t @ t_T_c} \n")
            # print(f"Camera Positions with Alpha = {alpha} \n {t_T_c} \n")
            
            # Desired end effector position in origin coordinates for the camera placed on the circle translated by the task frame
            desired_o_T_ee = o_T_t @ t_T_c @ c_T_8  
            print(f"Desired End Effector Position with Alpha = {alpha}: \n {desired_o_T_ee} \n")
            
            ### Visualization ###
            # Origin
            origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
            tf_o3d.append(origin_frame)
            
            # Task frame
            task_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
            task_frame.transform(o_T_t)
            tf_o3d.append(task_frame)

            # Camera Positions
            camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
            camera_frame.transform(o_T_t @ t_T_c)
            tf_o3d.append(camera_frame)

            # Desired end effector positions
            end_effector_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0, 0, 0])
            end_effector_frame.transform(desired_o_T_ee)
            tf_o3d.append(end_effector_frame)
            end_effector_positions.append(desired_o_T_ee)

            # Calculate IK with reference 
            reference_joint_positions = [0, -0.7853981633974483, 0, -2.356194490192345, 0, 1.5707963267948966, 0.7853981633974483]
            suc, ik = panda_ikfast.get_ik(desired_o_T_ee, reference_joint_positions)
            if suc:
                print(f"Desired End Effector IK Solution with Alpha = {alpha}: \n {ik} \n")
            else: 
                print(f"No IK Solution with Alpha = {alpha} \n\n {'#' * 80} \n\n")
                break
        else:
            print("#"*80+"\n success")
            break
            

    if visualize:
        o3d.visualization.draw_geometries(tf_o3d)

    return end_effector_positions

if __name__ == "__main__":
    main(nbr_transformations=6, radius=0.5, theta_degrees=27, visualize=True)