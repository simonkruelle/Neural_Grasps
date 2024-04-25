import open3d as o3d
import numpy as np

### Visualization of Extrinsic Frames ###
tf_o3d = []

# Origin
origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.03, origin=[0, 0, 0])
tf_o3d.append(origin_frame)

# Create x-y plane centered around the origin
plane_size = 1  # Half of the dimension in x and y directions
xy_plane = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
xy_plane.vertices = o3d.utility.Vector3dVector(np.array([[-plane_size, -plane_size, 0], [plane_size, -plane_size, 0], 
                                                        [plane_size, plane_size, 0], [-plane_size, plane_size, 0]]))
xy_plane.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3]]))
tf_o3d.append(xy_plane)

# 3D Workspace visualization
workspace_box = o3d.geometry.TriangleMesh.create_box(width=0.3, height=0.3, depth=0.3)
# Set the color of the box edges (lines) without filling
workspace_lines = o3d.geometry.LineSet.create_from_triangle_mesh(workspace_box)
workspace_lines.paint_uniform_color([0.5, 0.5, 0.5])  # Set the color of the box edges
# apply task frame translation to the line box
task_frame_translation = [0.250, -0.150, 0.000]
workspace_lines.translate(task_frame_translation)
tf_o3d.append(workspace_lines)




# Simulated Extrinsics
# SimExt.shape: (6, 3, 4)
SimExt = np.load("/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/sim_extrinsics.npy").astype(np.float32)
SimExt = np.concatenate([SimExt, np.tile(np.array([[0.0, 0.0, 0.0, 1.0]]), (SimExt.shape[0], 1, 1))], axis=1)



# plot only one sim extrinsic
"""
ext = SimExt[0]
SimExtFrame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
SimExtFrame.transform(ext)
tf_o3d.append(SimExtFrame)
"""

for ext in SimExt:
    SimExtFrame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05, origin=[0, 0, 0])
    SimExtFrame.transform(ext)
    tf_o3d.append(SimExtFrame)

# only a guess: Point where z vector of SimExt intersects with x/y plane
# intersection = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.03, origin=[0, -0.35, 0])
# tf_o3d.append(intersection) 
    

"""
# Real Extrinsics
# SimExt.shape: (3, 4, 4)
Ext = np.load("/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/real_extrinsics.npy").astype(np.float64)
print(Ext[2])
for ext in Ext:
    ExtFrame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.10, origin=[0, 0, 0])
    ExtFrame.transform(ext)
    tf_o3d.append(ExtFrame)
"""


# Real Extrinsics rotated by 180 about z
# SimExt.shape: (3, 4, 4)
RotExt = np.load("/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/real_rot_extrinsics.npy").astype(np.float32)
print(RotExt[5])
for ext in RotExt:
    RotExtFrame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.15, origin=[0, 0, 0])
    RotExtFrame.transform(ext)
    tf_o3d.append(RotExtFrame)



##### Visualize Real TSDF with Open3D #####
# GraspNerf Pipeline
from o3d_vis import Visualizer
tsdf = np.load("/home/skruelle/ws/code_ws/src/graspnerf/nodes/sim_test/real_rot_tsdf_vol.npy")            
tsdf = tsdf.squeeze()
voxel_size = 0.3 / 40
threshold  = 0.8 

# Assuming idx_arr, points, and values are your existing data
idx_arr = tsdf > threshold
points = np.argwhere(idx_arr) * voxel_size
# values = np.expand_dims(tsdf[idx_arr], 1)

point_cloud = o3d.geometry.PointCloud()
point_cloud.points = o3d.utility.Vector3dVector(points)
point_cloud_np = np.asarray(point_cloud.points)

# Visualizer().add_pts(pts=point_cloud_np, color=[0.5,0.0,0.0]).add_coords(coords=np.eye(4),scale=0.1).show()


# Visualisation
o3d.visualization.draw_geometries(tf_o3d)