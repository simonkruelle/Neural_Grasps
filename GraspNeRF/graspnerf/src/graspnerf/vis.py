"""Render volumes, point clouds, and grasp detections in rviz."""

import matplotlib.colors
import numpy as np
from sensor_msgs.msg import PointCloud2
import rospy
from rospy import Publisher
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from graspnerf.graspnerf_utils import ros_utils, workspace_lines
from graspnerf.transform import Transform, Rotation


cmap = matplotlib.colors.LinearSegmentedColormap.from_list("RedGreen", ["r", "g"])
DELETE_MARKER_MSG = Marker(action=Marker.DELETEALL)
DELETE_MARKER_ARRAY_MSG = MarkerArray(markers=[DELETE_MARKER_MSG])


def draw_workspace(size):
    scale = size * 0.005
    pose = Transform.identity()
    scale = [scale, 0.0, 0.0]
    color = [0.5, 0.5, 0.5]
    msg = _create_marker_msg(Marker.LINE_LIST, "task", pose, scale, color)
    msg.points = [ros_utils.to_point_msg(point) for point in workspace_lines(size)]
    pubs["workspace"].publish(msg)
    

def draw_hemisphere(size):
    scale = size * 0.005
    pose = Transform.identity()
    scale = [scale, 0.0, 0.0]
    color = [1.0, 0.0, 0.0]  # Red color

    # Create Hemisphere
    radius = 0.5
    polar_angle = np.pi / 6.0
    azimuthal_angles = np.linspace(0, 2 * np.pi, 100)
    hemisphere_points = generate_grid_hemisphere_points(radius, polar_angle, azimuthal_angles)
        
    msg = _create_marker_msg(Marker.LINE_LIST, "task", pose, scale, color)
    msg.points = hemisphere_points
    pubs["hemisphere"].publish(msg)


def generate_grid_hemisphere_points(radius, polar_angle, azimuthal_angles):
    hemisphere_points = []
    grid_size = 10
    for azimuthal_angle in azimuthal_angles:
        for i in range(grid_size):
            theta = polar_angle * (i + 1) / (grid_size + 1)
            x = radius * np.sin(theta) * np.cos(azimuthal_angle)
            y = radius * np.sin(theta) * np.sin(azimuthal_angle)
            z = radius * np.cos(theta)
            hemisphere_points.append(Point(x, y, z))
    return hemisphere_points


def draw_tsdf(vol, voxel_size, threshold=0.01):
    msg = _create_vol_msg(vol, voxel_size, threshold)
    pubs["tsdf"].publish(msg)


def draw_points(points):
    msg = ros_utils.to_cloud_msg(points, frame="task")
    pubs["points"].publish(msg)


def draw_quality(vol, voxel_size, threshold=0.01):
    msg = _create_vol_msg(vol, voxel_size, threshold)
    pubs["quality"].publish(msg)


def draw_volume(vol, voxel_size, threshold=0.01):
    msg = _create_vol_msg(vol, voxel_size, threshold)
    pubs["debug"].publish(msg)


def draw_grasp(grasp, score, finger_depth):
    radius = 0.1 * finger_depth
    w, d = grasp.width, finger_depth
    color = cmap(float(score + 0.5))

    markers = []

    # left finger
    pose = grasp.pose * Transform(Rotation.identity(), [0.0, -w / 2, d / 2])
    scale = [radius, radius, d]
    msg = _create_marker_msg(Marker.CYLINDER, "task", pose, scale, color)
    msg.id = 0
    markers.append(msg)

    # right finger
    pose = grasp.pose * Transform(Rotation.identity(), [0.0, w / 2, d / 2])
    scale = [radius, radius, d]
    msg = _create_marker_msg(Marker.CYLINDER, "task", pose, scale, color)
    msg.id = 1
    markers.append(msg)

    # wrist
    pose = grasp.pose * Transform(Rotation.identity(), [0.0, 0.0, -d / 4])
    scale = [radius, radius, d / 2]
    msg = _create_marker_msg(Marker.CYLINDER, "task", pose, scale, color)
    msg.id = 2
    markers.append(msg)

    # palm
    pose = grasp.pose * Transform(
        Rotation.from_rotvec(np.pi / 2 * np.r_[1.0, 0.0, 0.0]), [0.0, 0.0, 0.0]
    )
    scale = [radius, radius, w]
    msg = _create_marker_msg(Marker.CYLINDER, "task", pose, scale, color)
    msg.id = 3
    markers.append(msg)

    pubs["grasp"].publish(MarkerArray(markers=markers))


def draw_grasps(grasps, scores, finger_depth):
    markers = []
    for i, (grasp, score) in enumerate(zip(grasps, scores)):
        msg = _create_grasp_marker_msg(grasp, score, finger_depth)
        msg.id = i
        markers.append(msg)

        # Display the index next to the grasp
        index_marker = Marker()
        index_marker.header.frame_id = "<Fixed Frame>"
        index_marker.type = Marker.TEXT_VIEW_FACING
        index_marker.action = Marker.ADD
        index_marker.pose.position.x = grasp.pose.translation[0] + 0.1  # Adjust position as needed
        index_marker.pose.position.y = grasp.pose.translation[1] + 0.1  # Adjust position as needed
        index_marker.pose.position.z = grasp.pose.translation[2]
        index_marker.scale.z = 0.05  # Adjust font size as needed
        index_marker.color.a = 1.0
        index_marker.color.r = 1.0
        index_marker.color.g = 1.0
        index_marker.color.b = 1.0
        index_marker.text = str(i + 1)  # Display index number
        markers.append(index_marker)

    msg = MarkerArray(markers=markers)
    pubs["grasps"].publish(msg)


def clear():
    pubs["workspace"].publish(DELETE_MARKER_MSG)
    pubs["hemisphere"].publish(DELETE_MARKER_MSG)
    pubs["tsdf"].publish(ros_utils.to_cloud_msg(np.array([]), frame="task"))
    pubs["points"].publish(ros_utils.to_cloud_msg(np.array([]), frame="task"))
    clear_quality()
    pubs["grasp"].publish(DELETE_MARKER_ARRAY_MSG)
    clear_grasps()
    pubs["debug"].publish(ros_utils.to_cloud_msg(np.array([]), frame="task"))


def clear_quality():
    pubs["quality"].publish(ros_utils.to_cloud_msg(np.array([]), frame="task"))


def clear_grasps():
    pubs["grasps"].publish(DELETE_MARKER_ARRAY_MSG)


def _create_publishers():
    pubs = dict()
    pubs["workspace"]  = Publisher("/workspace", Marker, queue_size=1, latch=True)
    pubs["hemisphere"] = Publisher("/hemisphere", Marker, queue_size=1, latch=True) 
    pubs["tsdf"]       = Publisher("/tsdf", PointCloud2, queue_size=1, latch=True)
    pubs["points"]     = Publisher("/points", PointCloud2, queue_size=1, latch=True)
    pubs["quality"]    = Publisher("/quality", PointCloud2, queue_size=1, latch=True)
    pubs["grasp"]      = Publisher("/grasp", MarkerArray, queue_size=1, latch=True)
    pubs["grasps"]     = Publisher("/grasps", MarkerArray, queue_size=1, latch=True)
    pubs["debug"]      = Publisher("/debug", PointCloud2, queue_size=1, latch=True)
    return pubs


def _create_marker_msg(marker_type, frame, pose, scale, color):
    msg = Marker()
    msg.header.frame_id = frame
    msg.header.stamp = rospy.Time()
    msg.type = marker_type
    msg.action = Marker.ADD
    msg.pose = ros_utils.to_pose_msg(pose)
    msg.scale = ros_utils.to_vector3_msg(scale)
    msg.color = ros_utils.to_color_msg(color)
    return msg


def _create_vol_msg(vol, voxel_size, threshold):
    vol = vol.squeeze()
    if type(threshold) is tuple:
        idx_arr = np.logical_and(vol > threshold[0], vol < threshold[1])
    else:
        idx_arr = vol > threshold
        
    points = np.argwhere(idx_arr) * voxel_size
    values = np.expand_dims(vol[idx_arr], 1)
    return ros_utils.to_cloud_msg(points, values, frame="task")


def _create_grasp_marker_msg(grasp, score, finger_depth):
    radius = 0.1 * finger_depth
    w, d = grasp.width, finger_depth
    scale = [radius, 0.0, 0.0]
    color = list(cmap(float(score)))
    if score < 0.01:
        color = [0., 0., 1, 0.8]
    msg = _create_marker_msg(Marker.LINE_LIST, "task", grasp.pose, scale, color)
    msg.points = [ros_utils.to_point_msg(point) for point in _gripper_lines(w, d)]
    return msg


def _gripper_lines(width, depth):
    return [
        [0.0, 0.0, -depth / 2.0],
        [0.0, 0.0, 0.0],
        [0.0, -width / 2.0, 0.0],
        [0.0, -width / 2.0, depth],
        [0.0, width / 2.0, 0.0],
        [0.0, width / 2.0, depth],
        [0.0, -width / 2.0, 0.0],
        [0.0, width / 2.0, 0.0],
    ]


pubs = _create_publishers()
