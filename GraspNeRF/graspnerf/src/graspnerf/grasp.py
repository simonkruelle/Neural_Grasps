import enum


class ParallelJawGrasp(object):
    def __init__(self, pose, width):
        self.pose = pose
        self.width = width
        
class Label(enum.IntEnum):
    FAILURE = 0  # grasp execution failed due to collision or slippage
    SUCCESS = 1  # object was successfully removed

def to_voxel_coordinates(grasp, voxel_size):
    pose = grasp.pose
    pose.translation /= voxel_size
    width = grasp.width / voxel_size
    return ParallelJawGrasp(pose, width)

def from_voxel_coordinates(grasp, voxel_size):
    pose = grasp.pose
    pose.translation *= voxel_size
    width = grasp.width * voxel_size
    return ParallelJawGrasp(pose, width)
