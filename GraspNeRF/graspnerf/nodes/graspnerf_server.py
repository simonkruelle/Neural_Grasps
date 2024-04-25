#!/usr/bin/env python3

from pathlib import Path
import rospy

from graspnerf.detection import GraspNeRFPlanner
from graspnerf import vis
import graspnerf.srv
from graspnerf.utils import from_vision_data_msg, to_grasp_config_msg
import numpy as np

class VGNServer:
    def __init__(self):
        self.frame = rospy.get_param("~frame_id", "task")
        # model_path = Path(rospy.get_param("~model"))
        cfg_fn     = "/home/skruelle/ws/code_ws/src/graspnerf/src/graspnerf/config/nrvgn_sdf.yaml"
        debug_dir  = "/home/skruelle/ws/code_ws/src/graspnerf/src/graspnerf/debug"

        self.GraspNeRFPlanner = GraspNeRFPlanner(args=None, cfg_fn=cfg_fn, debug_dir=debug_dir, rviz=True)
        rospy.Service("predict_grasps", graspnerf.srv.PredictGrasps, self.predict_grasps)
        rospy.loginfo("VGN server ready")

    def predict_grasps(self, req):
        # Convert PredictGraspsRequest "req" object back to the desired data format
        rgb_images, extrinsics_matrices, intrinsics_matrices = from_vision_data_msg(req)

        # invert extrinsics_matrices to get the transformation matrix from world to camera
        extrinsics_matrices = np.linalg.inv(extrinsics_matrices)

        # Use GraspNeRFPlanner call to get detected grasps with scores 
        grasps, scores, tsdf_vol, pc, _ = self.GraspNeRFPlanner(rgb_images, extrinsics_matrices, intrinsics_matrices, n_grasp=10)

        # Visualize detections
        vis.draw_grasps(grasps, scores, finger_depth=0.1)

        # Construct the response message
        res = graspnerf.srv.PredictGraspsResponse()
        res.grasps = [to_grasp_config_msg(g, q) for g, q in zip(grasps, scores)]
        return res


if __name__ == "__main__":
    rospy.init_node("vgn_server")
    VGNServer()
    rospy.spin()
