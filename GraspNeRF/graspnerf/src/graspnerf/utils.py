from math import cos, sin
import numpy as np
import cv_bridge
import open3d as o3d
import tf
import cv2
    

try:
    from robot_helpers.ros.conversions import from_pose_msg, to_pose_msg
    import ros_numpy
    import rospy
    from sensor_msgs.msg import PointCloud2, PointField
    from geometry_msgs.msg import Pose
    from graspnerf.grasp import ParallelJawGrasp
    from graspnerf.msg import GraspConfig
except:
    pass

from robot_helpers.spatial import Transform


def find_urdfs(root):
    return list(root.glob("**/*.urdf"))


def cartesian_to_spherical(p):
    x, y, z = p
    r = np.linalg.norm(p)
    theta = np.arccos(z / r)
    phi = np.arctan2(y, x)
    return r, theta, phi


def spherical_to_cartesian(r, theta, phi):
    return np.r_[r * sin(theta) * cos(phi), r * sin(theta) * sin(phi), r * cos(theta)]


def look_at(eye, center, up):
    eye = np.asarray(eye)
    center = np.asarray(center)
    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    up = np.asarray(up) / np.linalg.norm(up)
    up = np.cross(right, forward)
    m = np.eye(4, 4)
    m[:3, 0] = right
    m[:3, 1] = -up
    m[:3, 2] = forward
    m[:3, 3] = eye
    return Transform.from_matrix(m)


def view_on_sphere(origin, r, theta, phi):
    eye = spherical_to_cartesian(r, theta, phi)
    target = np.array([0.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])  # this breaks when looking straight down
    return origin * look_at(eye, target, up)


def map_cloud_to_grid(voxel_size, points, distances):
    grid = np.zeros((40, 40, 40), dtype=np.float32)
    indices = (points // voxel_size).astype(int)
    grid[tuple(indices.T)] = distances.squeeze()

    grid = grid[np.newaxis, ...] # Add singleton dimension
    return grid


def grid_to_map_cloud(voxel_size, grid, threshold=1e-2):
    grid_squeezed = np.squeeze(grid, axis=0)  # remove singleton dimension
    points = np.argwhere(grid_squeezed > threshold) * voxel_size
    distances = np.expand_dims(grid_squeezed[grid_squeezed > threshold], 1)
    return points, distances


def box_lines(lower, upper):
    x_l, y_l, z_l = lower
    x_u, y_u, z_u = upper
    return [
        ([x_l, y_l, z_l], [x_u, y_l, z_l]),
        ([x_u, y_l, z_l], [x_u, y_u, z_l]),
        ([x_u, y_u, z_l], [x_l, y_u, z_l]),
        ([x_l, y_u, z_l], [x_l, y_l, z_l]),
        ([x_l, y_l, z_u], [x_u, y_l, z_u]),
        ([x_u, y_l, z_u], [x_u, y_u, z_u]),
        ([x_u, y_u, z_u], [x_l, y_u, z_u]),
        ([x_l, y_u, z_u], [x_l, y_l, z_u]),
        ([x_l, y_l, z_l], [x_l, y_l, z_u]),
        ([x_u, y_l, z_l], [x_u, y_l, z_u]),
        ([x_u, y_u, z_l], [x_u, y_u, z_u]),
        ([x_l, y_u, z_l], [x_l, y_u, z_u]),
    ]


def from_cloud_msg(msg):
    data = ros_numpy.numpify(msg)
    points = np.column_stack((data["x"], data["y"], data["z"]))
    distances = data["distance"]
    return points, distances


def to_cloud_msg(frame, points, colors=None, intensities=None, distances=None):
    msg = PointCloud2()
    msg.header.frame_id = frame

    msg.height = 1
    msg.width = points.shape[0]
    msg.is_bigendian = False
    msg.is_dense = False

    msg.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
    ]
    msg.point_step = 12
    data = points

    if colors is not None:
        raise NotImplementedError
    elif intensities is not None:
        msg.fields.append(PointField("intensity", 12, PointField.FLOAT32, 1))
        msg.point_step += 4
        data = np.hstack([points, intensities])
    elif distances is not None:
        msg.fields.append(PointField("distance", 12, PointField.FLOAT32, 1))
        msg.point_step += 4
        data = np.hstack([points, distances])

    msg.row_step = msg.point_step * points.shape[0]
    msg.data = data.astype(np.float32).tostring()

    return msg


def from_grasp_config_msg(msg):
    pose = from_pose_msg(msg.pose)
    return ParallelJawGrasp(pose, msg.width), msg.quality

def to_grasp_config_msg(grasp, quality):
    msg = GraspConfig()
    msg.pose = to_pose_msg(grasp.pose)
    msg.width = grasp.width
    msg.quality = quality
    return msg


def from_vision_data_msg(msg):
    # Convert geometry_msgs/Pose[] to extrinsics 4x4 matrices
    extrinsics_list = []
    for pose_msg in msg.transform_camera_2_ref:
        pose = pose_msg.position
        orientation = pose_msg.orientation
        position = np.array([pose.x, pose.y, pose.z])
        orientation = np.array([orientation.x, orientation.y, orientation.z, orientation.w])
        extrinsics_matrix = np.eye(4)
        extrinsics_matrix[:3, :3] = tf.transformations.quaternion_matrix(orientation)[:3, :3]
        extrinsics_matrix[:3, 3] = position
        extrinsics_list.append(extrinsics_matrix)
    extrinsics_matrices = np.array(extrinsics_list).astype(np.float32)

    # Convert sensor_msgs/CameraInfo[] to intrinsics 3x3 matrices
    intrinsics_list = []
    for camera_info_msg in msg.camera_info:
        K = np.array(camera_info_msg.K).reshape((3, 3))
        intrinsics_list.append(K)
    intrinsics_matrices = np.array(intrinsics_list).astype(np.float32)

    # Convert crop and resize sensor_msgs/Image[] to (number_imgs, 3, h=288, w=512) np.array 
    rgb_images = []
    bridge = cv_bridge.CvBridge()
    for image_msg in msg.rgb_images:
        rgb_img = bridge.imgmsg_to_cv2(image_msg, desired_encoding='passthrough')
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        rgb_images.append(rgb_img)
    rgb_images = np.array(rgb_images).astype(np.float32)

    ### Crop and resize images ###
    if rgb_images[0].shape == (288, 512, 3):
        downsampled_images = np.transpose(rgb_images, (0, 3, 1, 2))
    
    elif rgb_images[0].shape == (360, 640, 3):
        downsampled_images = np.stack([cv2.resize(image, (512, 288)) for image in rgb_images]) # Resize to shape (288, 512, 3)
        assert downsampled_images[0].shape == (288, 512, 3), f"images are not in shape (288, 512, 3) but in shape {downsampled_images[0].shape}"
        downsampled_images = np.transpose(downsampled_images, (0, 3, 1, 2)) # transpose to shape (nbr_images, 3, 288, 512)
        assert downsampled_images[0].shape == (3, 288, 512), f"images are not in shape (3, 288, 512)"
        
        intrinsics_matrices[:, :2, :] *= 0.8             # multiply intrinsics by downsampling factor (0.8) to go from shape (640,360) to (512,288)  
        print(f"\n\nDEBUGGING: intrinsics[0]: {intrinsics_matrices[0]}\n\n")

    elif rgb_images[0].shape == (480, 640, 3):
        cropped_images = rgb_images[:, 60:420, :, :] # Crop images to shape (nbr_images, 360, 640, 3) from the middle
        assert cropped_images[0].shape == (360, 640, 3), f"images are not in shape (360, 640, 3) but in shape {cropped_images[0].shape}"
        downsampled_images = np.stack([cv2.resize(image, (512, 288), interpolation=cv2.INTER_NEAREST) for image in cropped_images]) # Resize to shape (288, 512, 3)
        assert downsampled_images[0].shape == (288, 512, 3), f"images are not in shape (288, 512, 3) but in shape {downsampled_images[0].shape}"
        downsampled_images = np.transpose(downsampled_images, (0, 3, 1, 2)) # transpose to shape (nbr_images, 3, 288, 512)
        assert downsampled_images[0].shape == (3, 288, 512), f"images are not in shape (3, 288, 512)"

        ### Intrinsics convertion to match image crop and resize ###
        intrinsics_matrices[:, 1, 2]  -= (480-360)/2     # subtract c_y by half of the removed pixels
        intrinsics_matrices[:, :2, :] *= 0.8             # multiply intrinsics by downsampling factor (0.8) to go from shape (640,360) to (512,288)  
        print(f"\n\nDEBUGGING: intrinsics[0]: {intrinsics_matrices[0]}\n\n")
    else:
        print(f"Shape of RGB Images: {rgb_images.shape}")
        downsampled_images = np.transpose(rgb_images, (0, 3, 1, 2))


    ### DEBUGGING ###
    print(f"\n\n\n\nDEBUGGING: dtypes of extrinsics_matrices and intrinsics_matrices {extrinsics_matrices.dtype}, {intrinsics_matrices.dtype}")
    print("DEBUGGING: RGB Images Matrices Shape:", rgb_images.shape)
    print("DEBUGGING: RGB Images Matrices Dtype:", rgb_images.dtype)
    print("DEBUGGING: Extrinsics Matrices Shape:", extrinsics_matrices.shape)
    print("DEBUGGING: Extrinsics Matrices Dtype:", extrinsics_matrices.dtype)
    print("DEBUGGING: Intrinsics Matrices Shape:", intrinsics_matrices.shape)
    print("DEBUGGING: Intrinsics Matrices Dtype:", intrinsics_matrices.dtype)

    return downsampled_images, extrinsics_matrices, intrinsics_matrices


def transform_pose_to_task_frame(pose, transformation):
    # Extract position and orientation from the Pose object
    position = np.array([pose.position.x, pose.position.y, pose.position.z])
    orientation = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])

    # Create a Transform object from the Pose
    pose_transform = Transform.from_list(list(orientation) + list(position))

    # Multiply the transformation matrix with the pose_transform
    transformed_pose = transformation * pose_transform

    # Extract the position and orientation from the transformed_pose
    transformed_position = transformed_pose.translation
    transformed_orientation = transformed_pose.rotation.as_quat()

    # Create a new Pose with the transformed position and orientation
    transformed_pose_msg = Pose()
    transformed_pose_msg.position.x, transformed_pose_msg.position.y, transformed_pose_msg.position.z = transformed_position
    transformed_pose_msg.orientation.x, transformed_pose_msg.orientation.y, transformed_pose_msg.orientation.z, transformed_pose_msg.orientation.w = transformed_orientation

    return transformed_pose_msg