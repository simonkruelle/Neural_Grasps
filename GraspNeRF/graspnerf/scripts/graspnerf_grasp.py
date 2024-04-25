#!/usr/bin/env python

import geometry_msgs.msg
import numpy as np
import cv2
import tf as tf1
import rospy
import cv_bridge
from std_srvs.srv import SetBool, Empty
from vision_data_generator_msgs.srv import GetVisionData, GetVisionDataRequest

from robot_helpers.ros.conversions import *
from robot_helpers.ros.panda import PandaGripperClient
from robot_helpers.ros.moveit import MoveItClient
from robot_helpers.ros import tf
from robot_helpers.spatial import Rotation, Transform

from graspnerf.utils import from_grasp_config_msg
from graspnerf import vis
from graspnerf.srv import PredictGrasps, PredictGraspsRequest


class GraspNeRFController(object):
    def __init__(self):
        self.load_parameters()
        self.lookup_transforms()
        self.init_robot_connection()
        self.VisionDataList = []

        self.init_services()
        rospy.sleep(1.0)  # Wait for all connections to be established
        rospy.loginfo("Ready to take action")
    
    def load_parameters(self):
        self.base_frame = rospy.get_param("~base_frame_id")
        self.ee_frame = rospy.get_param("~ee_frame_id")
        self.task_frame = rospy.get_param("~task_frame_id")
        self.ee_grasp_offset = Transform.from_list(rospy.get_param("~ee_grasp_offset"))
        self.grasp_ee_offset = self.ee_grasp_offset.inv()
        self.scan_joints = rospy.get_param("~scan_joints")

    def lookup_transforms(self):
        tf.init()
        self.T_base_task = tf.lookup(self.base_frame, self.task_frame)

    def init_robot_connection(self):
        self.gripper = PandaGripperClient()
        self.moveit  = MoveItClient("panda_arm")
        self.moveit.move_group.set_end_effector_link(self.ee_frame)

        # Add a box to the planning scene to avoid collisions with the table.
        msg = geometry_msgs.msg.PoseStamped()
        msg.header.frame_id = self.base_frame
        msg.pose.position.x = 0.4
        msg.pose.position.z = 0.08
        self.moveit.scene.add_box("table", msg, size=(0.6, 0.6, 0.02))

    def init_services(self):
        self.get_vision_data = rospy.ServiceProxy("/external_camera_manager_node/get_vision_data", GetVisionData)
        self.predict_grasps  = rospy.ServiceProxy("predict_grasps", PredictGrasps)

    def run(self):
        vis.clear()
        vis.draw_workspace(0.3)
        self.gripper.move(0.08)
        rospy.loginfo("Reconstructing scene")
     
        # Capture vision data of the scene and store them in self.VisionDataList 
        self.scan_scene()

        # Extract data using list comprehensions
        image_msgs     = [data.rgb_img for data in self.VisionDataList]
        extrinsic_msgs = [data.transform_camera_2_ref for data in self.VisionDataList]
        intrinsic_msgs = [data.camera_info for data in self.VisionDataList]

        req = PredictGraspsRequest()
        req.rgb_images = image_msgs
        req.transform_camera_2_ref = extrinsic_msgs
        req.camera_info = intrinsic_msgs
    
        # Predict Grasps
        rospy.loginfo("Planning grasps")
        res = self.predict_grasps(req)

        if len(res.grasps) == 0:
            rospy.loginfo("No grasps detected")
            return

        # Deserialize result
        grasps = []
        for msg in res.grasps:
            grasp, _ = from_grasp_config_msg(msg)
            grasps.append(grasp)

        # Select the highest grasp
        scores = [grasp.pose.translation[2] for grasp in grasps]
        grasp = grasps[np.argmax(scores)]
        
        # Print the Grasp Scores
        scores = [grasp.pose.translation[2] for grasp in grasps]
        print(f"\n\nDEBUGGING: Grasp scores {scores}\n\n\n")
        # grasp = grasps[np.argmax(scores)] select highest score grasp

        # Sort grasps based on score
        grasps.sort(key=lambda grasp: grasp.pose.translation[2], reverse=True)

        # Iterate through all grasps
        for grasp in grasps:
            # Calculate score for the current grasp
            score = grasp.pose.translation[2]
            
            # Display all grasps
            vis.draw_grasps(grasps, [score] * len(grasps), finger_depth=0.05)
            
            # Display the current grasp
            vis.draw_grasp(grasp, score, finger_depth=0.05)
            
            self.moveit.goto("ready")
            
            # Wait for user input
            choice = input(f"Press Enter to execute grasp with score: {score}, or type 'end' to stop: ")
            
            # Check if user wants to end grasping
            if choice.lower() == 'end':
                rospy.loginfo("Ending grasping")
                break
            
            # Execute grasp
            rospy.loginfo("Executing grasp")
            self.moveit.goto("ready")
            success = self.execute_grasp(grasp)

            # Drop object if successful
            if success:
                rospy.loginfo("Dropping object")
                self.moveit.goto([0.678, 0.097, 0.237, -1.63, -0.031, 1.756, 0.931])
                self.gripper.move(0.08)
                self.moveit.goto("ready")
                break

            # Go back to ready position
            self.moveit.goto("ready")
        
        # Reset the stored vision data for the next iteration
        self.VisionDataList = []

    def scan_scene(self):
        self.moveit.goto("ready")

        # Go to each joint target and take an image (with Boyas get_vision_data Service)
        for joint_target in self.scan_joints:
            self.moveit.goto(joint_target)

            # Call the external_camera_manager_node service
            try:
                req = GetVisionDataRequest(require_transformation=True)
                response = self.get_vision_data(req)
                if response.success:
                    vision_data = response.vision_data 
                    self.VisionDataList.append(vision_data)
                else:
                    rospy.logwarn("Failed to get vision data")
                    
            except rospy.ServiceException as e:
                rospy.logerr(f"Service call failed: {e}")

    

    def execute_grasp(self, grasp):
        # Transform to base frame
        grasp.pose = self.T_base_task * grasp.pose

        # Ensure that the camera is pointing forward.
        rot = grasp.pose.rotation
        axis = rot.as_matrix()[:, 0]
        if axis[0] < 0:
            grasp.pose.rotation = rot * Rotation.from_euler("z", np.pi)

        T_base_grasp = grasp.pose

        T_grasp_pregrasp = Transform(Rotation.identity(), [0.0, 0.0, -0.05])
        T_grasp_retreat = Transform(Rotation.identity(), [0.0, 0.0, -0.05])
        T_base_pregrasp = T_base_grasp * T_grasp_pregrasp
        T_base_retreat = T_base_grasp * T_grasp_retreat

        self.moveit.goto(T_base_pregrasp * self.grasp_ee_offset, velocity_scaling=0.2)
        self.moveit.gotoL(T_base_grasp * self.grasp_ee_offset)
        self.gripper.grasp(width=0.0, force=20.0)
        self.moveit.gotoL(T_base_retreat * self.grasp_ee_offset)

        T_retreat_lift_base = Transform(Rotation.identity(), [0.0, 0.0, 0.1])
        T_base_lift = T_retreat_lift_base * T_base_retreat
        self.moveit.goto(T_base_lift * self.grasp_ee_offset)

        return self.gripper.read() > 0.004


if __name__ == "__main__":
    rospy.init_node("graspnerf_grasp")
    controller = GraspNeRFController()
    controller.run()
