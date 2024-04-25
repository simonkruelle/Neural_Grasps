#!/usr/bin/env python

import geometry_msgs.msg
import numpy as np
import cv2
import rospy
import cv_bridge
from std_srvs.srv import SetBool, Empty
from vision_data_generator_msgs.srv import GetVisionData, GetVisionDataRequest

from sensor_msgs.msg import JointState

from robot_helpers.ros.conversions import *
from robot_helpers.ros.panda import PandaGripperClient
from robot_helpers.ros.moveit import MoveItClient
from robot_helpers.ros import tf
from robot_helpers.spatial import Rotation, Transform

from graspnerf.utils import from_grasp_config_msg, transform_pose_to_task_frame
from graspnerf.rviz import Visualizer
from graspnerf.srv import PredictGrasps, PredictGraspsRequest


class GraspNeRFController(object):
    def __init__(self):
        self.load_parameters()
        self.lookup_transforms()
        self.init_robot_connection()
        self.vis = Visualizer()
        self.VisionDataList = []

        self.joint_states = None
        rospy.Subscriber("joint_states", JointState, self.joint_states_callback)

        self.init_services()
        rospy.sleep(1.0)  # Wait for all connections to be established
        rospy.loginfo("Ready to take action")
    
    def joint_states_callback(self, msg):
        self.joint_states = msg.position
    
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
        self.vis.clear()
        self.gripper.move(0.08)
        self.vis.roi(self.task_frame, 0.3)
        rospy.loginfo("Reconstructing scene")

        # behind right  = [0.683, 0.654, 0.102, -0.854, -0.562, 0.702, 1.438, 0.036, 0.036]
        # behind right2 = [-1.861, -0.959, 1.391, -0.78, 0.4056, 0.802, 0.846]
        # behind righ3  = [-1.33, -1.137, 1.3285, -1.554, 0.143, 1.288, 0.852]
        # behind left   = [-0.918, 0.697, 0.12, -0.695, 0.422, 0.79, 0.102, 0.0364, 0.0364] 

        """
        self.moveit.goto("ready")
        self.moveit.goto([-0.520, -0.796, 0.912, -1.672, 0.091, 1.281, 0.871])
        self.moveit.goto([-1.33, -1.137, 1.3285, -1.554, 0.143, 1.288, 0.852])
        
        # Wait for joint_states to be updated after the move
        while self.joint_states is None and not rospy.is_shutdown():
            rospy.sleep(0.1)

        # Get and print the current joint angles
        current_joint_angles = self.joint_states
        # rospy.loginfo("Current joint angles:", current_joint_angles)

        print("Current Joint Angles: ", current_joint_angles)

        # Call the external_camera_manager_node service
        try:
            req = GetVisionDataRequest(require_transformation=True)
            response = self.get_vision_data(req)
            if response.success:
                vision_data = response.vision_data
                self.VisionDataList.append(vision_data)
                
                ## DEBUGGING ##
                # Save the RGB image to the specified folder
                rgb_img = vision_data.rgb_img
                bridge = cv_bridge.CvBridge()
                cv_image = bridge.imgmsg_to_cv2(rgb_img, desired_encoding="passthrough")
                image_filename = f"/home/skruelle/ws/code_ws/src/graspnerf/test/rgb_image_{rospy.Time.now().to_sec()}.png"
                cv2.imwrite(image_filename, cv_image)
            else:
                rospy.logwarn("Failed to get vision data")
                
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
        """

        
        # TEST Image Capturing Sites
        self.moveit.goto("ready")

        scan_joints = [[0.696879, 0.17628, -0.794985, -1.88052, 0.0280407, 1.43327, 0.632857], 
                       [1.93571, 0.52884, -1.73873, -2.13849, 0.0376337, 1.70755, -0.212361], 
                       [ 2.76186, 1.05768, -2.19303, -2.75936, 0.277586, 2.13599, -1.16098], 
                       [ 1.73726, 1.05768, -2.56968, -2.80515, 0.923264, 1.39281, 1.62884], 
                       [ 1.03725, 1.05768, -1.89566, -2.1309, 0.859249, 1.02824, 0.609718]]

        for joint_target in scan_joints:
            self.moveit.goto(joint_target)

            # Call the external_camera_manager_node service
            try:
                req = GetVisionDataRequest(require_transformation=True)
                response = self.get_vision_data(req)
                if response.success:
                    vision_data = response.vision_data
                    self.VisionDataList.append(vision_data)
                    
                    ## DEBUGGING ##
                    # Save the RGB image to the specified folder
                    rgb_img = vision_data.rgb_img
                    bridge = cv_bridge.CvBridge()
                    cv_image = bridge.imgmsg_to_cv2(rgb_img, desired_encoding="passthrough")
                    image_filename = f"/home/skruelle/ws/code_ws/src/graspnerf/test/rgb_image_{rospy.Time.now().to_sec()}.png"
                    cv2.imwrite(image_filename, cv_image)
                else:
                    rospy.logwarn("Failed to get vision data")
                    
            except rospy.ServiceException as e:
                rospy.logerr(f"Service call failed: {e}")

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
                    
                    ## DEBUGGING ##
                    # Save the RGB image to the specified folder
                    rgb_img = vision_data.rgb_img
                    bridge = cv_bridge.CvBridge()
                    cv_image = bridge.imgmsg_to_cv2(rgb_img, desired_encoding="passthrough")
                    image_filename = f"/home/skruelle/ws/code_ws/src/graspnerf/test/rgb_image_{rospy.Time.now().to_sec()}.png"
                    cv2.imwrite(image_filename, cv_image)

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
