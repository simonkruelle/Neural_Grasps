#!/usr/bin/env python
"""
import rospy
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2
import numpy as np

def publish_volume(qual_vol, tsdf_vol):
    rospy.init_node('volume_visualizer', anonymous=True)
    rate = rospy.Rate(1)  # Adjust the rate as needed

    pub_qual = rospy.Publisher('/qual_volume', PointCloud2, queue_size=10)
    pub_tsdf = rospy.Publisher('/tsdf_volume', PointCloud2, queue_size=10)

    header = Header()
    header.stamp = rospy.Time.now()
    header.frame_id = 'map'

    while not rospy.is_shutdown():
        # Create a list of tuples for each point in the volumes
        qual_points = [(x, y, z) for x in range(qual_vol.shape[2]) for y in range(qual_vol.shape[3]) for z in range(qual_vol.shape[4])]
        tsdf_points = [(x, y, z) for x in range(tsdf_vol.shape[2]) for y in range(tsdf_vol.shape[3]) for z in range(tsdf_vol.shape[4])]

        # Create PointCloud2 message for quality volume
        qual_msg = point_cloud2.create_cloud_xyz32(header, qual_points)

        # Create PointCloud2 message for TSDF volume
        tsdf_msg = point_cloud2.create_cloud_xyz32(header, tsdf_points)

        # Publish the messages
        pub_qual.publish(qual_msg)
        pub_tsdf.publish(tsdf_msg)

        rate.sleep()
"""
from graspnerf import vis
import numpy as np

if __name__ == '__main__':
    qual_vol_path = "/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/qual_vol_ori.npy"
    tsdf_vol_path = "/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/tsdf_vol.npy"

    # Load the volumes
    qual_vol = np.load(qual_vol_path)
    tsdf_vol = np.load(tsdf_vol_path)

    # Ensure the volumes have the same shape
    assert qual_vol.shape == tsdf_vol.shape, "Volumes must have the same shape"

    voxel_size = 0.3 / 40
    vis.draw_tsdf(   tsdf_vol, voxel_size, threshold=0.01)
    vis.draw_quality(qual_vol, voxel_size, threshold=0.01)

    # Run the visualization script
    # publish_volume(qual_vol, tsdf_vol)
