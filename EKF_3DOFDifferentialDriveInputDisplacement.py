from GFLocalization import *
from EKF import *
from DR_3DOFDifferentialDrive import *
from DifferentialDriveSimulatedRobot import *
from Pose3D import *
from Feature import *

class EKF_3DOFDifferentialDriveInputDisplacement(GFLocalization, DR_3DOFDifferentialDrive, EKF):
    """
    This class implements an EKF localization filter for a 3 DOF Diffenteial Drive using an input displacement motion model incorporating
    yaw measurements from the compass sensor.
    It inherits from :class:`GFLocalization.GFLocalization` to implement a localization filter, from the :class:`DR_3DOFDifferentialDrive.DR_3DOFDifferentialDrive` class and, finally, it inherits from
    :class:`EKF.EKF` to use the EKF Gaussian filter implementation for the localization.
    """
    def __init__(self, kSteps, robot, *args):
        """
        Constructor. Creates the list of  :class:`IndexStruct.IndexStruct` instances which is required for the automated plotting of the results.
        Then it defines the inital stawe vecto mean and covariance matrix and initializes the ancestor classes.

        :param kSteps: number of iterations of the localization loop
        :param robot: simulated robot object
        :param args: arguments to be passed to the base class constructor
        """
        self.sigma_slip=0.015
        self.dt = 0.1  # dt is the sampling time at which we iterate the KF
        x0 = np.zeros((3, 1))  # initial state x0=[x y z psi u v w r]^T
        P0 = np.zeros((3, 3))  # initial covariance

        # this is required for plotting
        index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("z", 2, 0), IndexStruct("yaw", 3, 1)]

        self.t_1 = 0
        self.t = 0
        self.Dt = self.t - self.t_1
        super().__init__(index, kSteps, robot, x0, P0, *args)

    def f(self, xk_1, uk):
        # TODO: To be completed by the student
        xk_bar= Pose3D.oplus(xk_1,uk)
        #for Mean the noise is 0 so no wk

        return xk_bar

    def Jfx(self, xk_1):
        # TODO: To be completed by the student
        J=Pose3D.J_1oplus(xk_1,self.uk)

        return J

    def Jfw(self, xk_1):
        # TODO: Tfo be completed by the student
        J=Pose3D.J_2oplus(xk_1)
        return J

    def h(self, xk):  #:hm(self, xk):
        # TODO: To be completed by the student
        h=self.Hk@xk
        return h  # return the expected observations

    def GetInput(self):
        """

        :return: uk,Qk
        """
        delta_pulses, cov_pulses = self.robot.ReadEncoders()
        Pulse2Dist=(2 * np.pi * self.robot.wheelRadius / self.robot.pulse_x_wheelTurns)
        delta_d_l = Pulse2Dist * delta_pulses[0, 0]
        delta_d_r = Pulse2Dist * delta_pulses[1, 0]
        delta_s = (delta_d_l + delta_d_r) / 2
        delta_psi = (delta_d_r - delta_d_l) / self.robot.wheelBase
        
        uk = np.array([
            [delta_s],
            [0],
            [delta_psi]
        ])
        #For cov we need to find a matrix A that when multiplied with delta_pulses gives us uk

        A=[[Pulse2Dist/2,Pulse2Dist/2],
           [0,0],
           [-Pulse2Dist/self.robot.wheelBase,Pulse2Dist/self.robot.wheelBase]]
        A=np.array(A)
        Qk=A@cov_pulses@A.T
        Qk[1,1]+=self.sigma_slip**2 #Lateral slip per step, in Robot Frame
    
        return uk, Qk

    def GetMeasurements(self):  # override the observation model
        """

        :return: zk, Rk, Hk, Vk
        """
        zk, Rk=self.robot.ReadCompass()
        if zk is None:
            return None, None, None, None
        self.Hk=np.array([[0, 0, 1]])
        Vk=np.eye(1)
        return zk, Rk, self.Hk, Vk


if __name__ == '__main__':

    M = [CartesianFeature(np.array([[-40, 5]]).T),
           CartesianFeature(np.array([[-5, 40]]).T),
           CartesianFeature(np.array([[-5, 25]]).T),
           CartesianFeature(np.array([[-3, 50]]).T),
           CartesianFeature(np.array([[-20, 3]]).T),
           CartesianFeature(np.array([[40,-40]]).T)]  # feature map. Position of 2 point features in the world frame.

    xs0 = np.zeros((6,1))  # initial simulated robot pose

    robot = DifferentialDriveSimulatedRobot(xs0, M)  # instantiate the simulated robot object
    kSteps = 5000

    xs0 = np.zeros((6, 1))  # initial simulated robot pose
    index = [IndexStruct("x", 0, None), IndexStruct("y", 1, None), IndexStruct("yaw", 2, 1)]

    x0 = np.zeros((3, 1))
    P0 = np.zeros((3, 3))

    dd_robot = EKF_3DOFDifferentialDriveInputDisplacement(kSteps,robot)  # initialize robot and KF
    dd_robot.LocalizationLoop(x0, P0, np.array([[0.5, 0.03]]).T)

    exit(0)