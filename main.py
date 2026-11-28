from DifferentialDriveSimulatedRobot import *
from EKF_3DOFDifferentialDriveInputDisplacement import *
from Feature import *

if __name__ == "__main__":

    # feature map. Position of 2 point features in the world frame.
    M = [CartesianFeature(np.array([[-40, 5]]).T),
               CartesianFeature(np.array([[-5, 40]]).T),
               CartesianFeature(np.array([[-5, 25]]).T),
               CartesianFeature(np.array([[-3, 50]]).T),
               CartesianFeature(np.array([[-20, 3]]).T),
               CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.
    
    xs0 = np.zeros((6,1))  # initial simulated robot pose
    
    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 5000
    
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]
    
    x0 = np.zeros((3, 1))
    P0 = np.zeros((3, 3))
    
    dd_robot = EKF_3DOFDifferentialDriveInputDisplacement(kSteps,robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)
    exit(0)

