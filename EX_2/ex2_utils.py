import cv2
import numpy as np
import math
from collections import defaultdict

# ------------------------------------------------------------------- Constant variables --------------------------------------------------------------------
KERNEL_SIZE_ERROR = "The size of the Gaussian’ kernelSize, should always be an odd number."
ERGE_IMAGE_ERROR = "The edgeImage is binary image in [0,1]."
MAX_MIN_RADIUS_ERROR = "The min radius, max radius should positive numbers."
MAX_MIN_GREATER_ERROR = "The max radius must be greater than the min radius."

SobelX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
SobelY = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
LaplacianOperator = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]]) # Laplacian Operator for 2D 

minEdgeThreshold = 50
maxEdgeThreshold = 100
dTheta = 3                                                       # R and theta ranges
numThetas = 100
binThreshold = 0.45
pixelThreshold = 5
# --------------------------------------------------------------------- Help function -----------------------------------------------------------------------
def myID() -> np.int:
    """
    Return my ID (not the friend's ID I copied from)
    :return: int
    """
    return 999999999

def createGaussian(size:np.ndarray, sigma:float)->np.ndarray:
    mid = size // 2

    # initialization of array
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            x, y = i - mid, j - mid
            kernel[i, j] = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    return kernel

def roundAngle(angle: np.ndarray)->np.ndarray:
    angle[(angle < 22.5) | (157.5 <= angle)] = 0
    angle[(22.5 <= angle) & (angle < 67.5)] = 45
    angle[(67.5 <= angle) & (angle < 112.5)] = 90
    angle[(112.5 <= angle) & (angle < 157.5)] = 135
    return angle

def nonMaximumSuppression(magnitude: np.ndarray, Theta: np.ndarray)->np.ndarray:
    ans = np.zeros(magnitude.shape)
    for i in range(1, magnitude.shape[0] - 1):
        for j in range(1, magnitude.shape[1] - 1):
            if Theta[i, j] == 0:
                if (magnitude[i, j] > magnitude[i, j - 1]) and (magnitude[i, j] > magnitude[i, j + 1]):
                    ans[i, j] = magnitude[i, j]
            elif Theta[i, j] == 45:
                if (magnitude[i, j] > magnitude[i - 1, j + 1]) and (magnitude[i, j] > magnitude[i + 1, j - 1]):
                    ans[i, j] = magnitude[i, j]
            elif Theta[i, j] == 90:
                if (magnitude[i, j] > magnitude[i - 1, j]) and (magnitude[i, j] > magnitude[i + 1, j]):
                    ans[i, j] = magnitude[i, j]
            elif Theta[i, j] == 135:
                if (magnitude[i, j] > magnitude[i - 1, j - 1]) and (magnitude[i, j] > magnitude[i + 1, j + 1]):
                    ans[i, j] = magnitude[i, j]
    return ans

def allHisNeighbors(img:np.ndarray, x, y):
    return [img[x - 1, y - 1], img[x - 1, y],
            img[x - 1, y + 1], img[x, y - 1],
            img[x, y + 1], img[x + 1, y - 1],
            img[x + 1, y], img[x + 1, y + 1]]

def doubleThresholdHysteresis(img:np.ndarray, low:float, high:float):
    # tuple of array dimensions
    imgHeight, imgWidth = img.shape

    result = np.zeros((imgHeight, imgWidth))
    result[img >= high] = 255
    # indices of elements that are non-zero
    xyEdges = np.argwhere((img <= high) & (img >= low))
    for x, y in xyEdges:
        result[x, y] = 255 if 255 in allHisNeighbors(result, x, y) else 0
    result[img < low] = 0
    return result

# --------------------------------------------------------------------------- 1 ----------------------------------------------------------------------------
# The result of conv1D should match np.convolve(signal, kernel, ’full’)
def conv1D(inSignal:np.ndarray,kernel1:np.ndarray)->np.ndarray:
    """
    Convolve a 1-D array with a given kernel
    :param inSignal: 1-D array
    :param kernel1: 1-D array as a kernel
    :return: The convolved array
    """
    kerneLen = len(kernel1)
    
    # padding
    inSignal = np.pad(inSignal, (kerneLen - 1, kerneLen - 1), 'constant')
    sigLen = len(inSignal)
    sigKerneLen = sigLen - kerneLen + 1
    
    # initialization of array
    convArr = np.zeros(sigKerneLen)
    for i in range(sigKerneLen):
        convArr[i] = (inSignal[i:i + kerneLen] * kernel1).sum()
    return convArr

# The result of conv2D should match cv2.filter2D (link) with option ’borderType’=cv2.BORDER REPLICATE.
def conv2D(inImage:np.ndarray,kernel2:np.ndarray)->np.ndarray:
    """
    Convolve a 2-D array with a given kernel
    :param inImage: 2D image
    :param kernel2: A kernel
    :return: The convolved image
    """
    # reversing
    kernel2 = np.flip(kernel2)

    # tuple of array dimensions
    imgHeight, imgWidth = inImage.shape
    kerHeight, kerWidth = kernel2.shape
    
    # padding
    imgPad = np.pad(inImage, (kerHeight // 2, kerWidth // 2), 'edge')
    
    # initialization of array
    convImg = np.zeros((imgHeight, imgWidth))
    for y in range(imgHeight):
        for x in range(imgWidth):
            convImg[y, x] = (imgPad[y:y + kerHeight, x:x + kerWidth] * kernel2).sum()
    return convImg

# -------------------------------------------------------------------------- 2.1 ---------------------------------------------------------------------------
def convDerivative(inImage:np.ndarray) -> (np.ndarray,np.ndarray,np.ndarray,np.ndarray):
    """
    Calculate gradient of an image
    :param inImage: Grayscale image
    :return: (directions, magnitude,x_der,y_der)
    """
    # [-1, 0, 1] from wikipedia
    gradientX = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]])
    gradientY = gradientX.transpose()
    
    # convolution with [-1, 0, 1]
    x_der = conv2D(inImage, gradientX)
    
    # convolution with [-1, 0, 1]T
    y_der = conv2D(inImage, gradientY)

    # MagG = ||G|| = sqrt(square(Ix) + square(Iy))
    magnitude = np.sqrt(np.square(x_der) + np.square(y_der))

    # DirectionG = arctan(Iy/Ix)
    directions = np.rad2deg(np.arctan2(y_der, x_der))

    return directions, magnitude, x_der, y_der

# -------------------------------------------------------------------------- 2.2 ---------------------------------------------------------------------------
def blurImage1(in_image:np.ndarray,kernel_size:np.ndarray)->np.ndarray:
    """
    Blur an image using a Gaussian kernel
    :param inImage: Input image
    :param kernelSize: Kernel size
    :return: The Blurred image
    """
    assert kernel_size % 2 == 1, KERNEL_SIZE_ERROR
    # Gaussian standard deviation. If it is non-positive, it is computed from ksize as sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8 
    sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    return conv2D(in_image, createGaussian(kernel_size, sigma))

def blurImage2(in_image:np.ndarray,kernel_size:np.ndarray)->np.ndarray:
    """
    Blur an image using a Gaussian kernel using OpenCV built-in functions
    :param inImage: Input image
    :param kernelSize: Kernel size
    :return: The Blurred image
    """
    assert kernel_size % 2 == 1, KERNEL_SIZE_ERROR
    # Gaussian standard deviation. If it is non-positive, it is computed from ksize as sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8 
    sigma = int(round(0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8))
    kernel = cv2.getGaussianKernel(kernel_size, sigma)
    return cv2.filter2D(in_image, -1, kernel, borderType=cv2.BORDER_REPLICATE)

# --------------------------------------------------------------------------- 3 ----------------------------------------------------------------------------
def edgeDetectionSobel(img: np.ndarray, thresh: float = 0.7)-> (np.ndarray, np.ndarray):
    """
    Detects edges using the Sobel method
    :param img: Input image
    :param thresh: The minimum threshold for the edge response
    :return: opencv solution, my implementation
    """
    assert 1 >= thresh >= 0, ERGE_IMAGE_ERROR
    # my implementation
    # calculate the derivatives from an image
    x_der = conv2D(img, SobelX)
    y_der = conv2D(img, SobelY)
    # compute magnitude
    magnitude = np.sqrt(np.square(x_der) + np.square(y_der))
    magnitude[magnitude < thresh * 255] = 0
    magnitude[magnitude >= thresh * 255] = 1

    # opencv solution
    # calculate the derivatives from an image
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    # compute magnitude
    opencvSol = cv2.magnitude(sobelx, sobely)
    opencvSol[opencvSol < thresh * 255] = 0
    opencvSol[opencvSol >= thresh * 255] = 1
    return opencvSol, magnitude

def edgeDetectionZeroCrossingSimple(img:np.ndarray)->(np.ndarray):
    """
    Detecting edges using the "ZeroCrossing" method
    :param img: Input image
    :return: Edge matrix
    """
    img = conv2D(img, LaplacianOperator)
    zeroCrossing = np.zeros(img.shape)
    for i in range(img.shape[0] - (LaplacianOperator.shape[0] - 1)):
        for j in range(img.shape[1] - (LaplacianOperator.shape[1] - 1)):
            if img[i][j] == 0:
                # all his neighbors
                if (img[i][j - 1] < 0 and img[i][j + 1] > 0) or (img[i][j - 1] < 0 and img[i][j + 1] < 0) or \
                    (img[i - 1][j] < 0 and img[i + 1][j] > 0) or (img[i - 1][j] > 0 and img[i + 1][j] < 0):
                    zeroCrossing[i][j] = 255
            if img[i][j] < 0:
                if (img[i][j - 1] > 0) or (img[i][j + 1] > 0) or (img[i - 1][j] > 0) or (img[i + 1][j] > 0):
                    zeroCrossing[i][j] = 255
    return zeroCrossing

def edgeDetectionZeroCrossingLOG(img:np.ndarray)->(np.ndarray):
    """
    Detecting edges using the "ZeroCrossingLOG" method
    :param img: Input image
    :return: :return: Edge matrix
    """
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return edgeDetectionZeroCrossingSimple(img)


def edgeDetectionCanny(img: np.ndarray, thrs_1: float, thrs_2: float)-> (np.ndarray, np.ndarray):
    """
    Detecting edges usint "Canny Edge" method
    :param img: Input image
    :param thrs_1: T1
    :param thrs_2: T2
    :return: opencv solution, my implementation
    """
    assert 1 >= thrs_1 >= 0, ERGE_IMAGE_ERROR
    assert 1 >= thrs_2 >= 0, ERGE_IMAGE_ERROR

    # my implementation
    img = cv2.GaussianBlur(img, (5, 5), 0)
    # calculate the derivatives from an image
    x_der = conv2D(img, SobelX)
    y_der = conv2D(img, SobelY)
    magnitude = np.sqrt(np.square(x_der) + np.square(y_der))
    directions = roundAngle(np.rad2deg(np.arctan2(y_der, x_der)) % 180)
    result = nonMaximumSuppression(magnitude, directions)
    result = doubleThresholdHysteresis(result, thrs_1 * 255, thrs_2 * 255)

    # opencv solution
    opencvSol = cv2.Canny(cv2.GaussianBlur(img, (5, 5), 0), thrs_1 * 255, thrs_2 * 255)

    return opencvSol, result

# --------------------------------------------------------------------------- 4 ----------------------------------------------------------------------------
def houghCircle(img:np.ndarray,min_radius:float,max_radius:float)->list:
    """
    Find Circles in an image using a Hough Transform algorithm extension
    :param I: Input image
    :param minRadius: Minimum circle radius
    :param maxRadius: Maximum circle radius
    :return: A list containing the detected circles,
    [(x,y,radius),(x,y,radius),...]
    """
    assert max_radius > 0 and min_radius > 0, MAX_MIN_RADIUS_ERROR
    assert max_radius > min_radius, MAX_MIN_GREATER_ERROR

    # tuple of array dimensions
    imgHeight, imgWidth = img.shape
    # edge detection on the input image
    edgeImage = cv2.GaussianBlur(img, (5, 5), 0)
    edgeImage = cv2.Canny(edgeImage, minEdgeThreshold, maxEdgeThreshold)

    # img = cv2.GaussianBlur(img, (5, 5), 0)
    # img = cv2.Canny(img, 50, 100)
    
    # thetas is bins created from 0 to 360 degree with increment of the dTheta
    thetas = np.arange(0, 360, step=dTheta)

    # radius ranges from min_radius to max_radius 
    radiusRange = np.arange(min_radius, max_radius, step=1)
  
    # calculate cos(theta) and sin(theta)
    cosThetas = np.cos(np.deg2rad(thetas))
    sinThetas = np.sin(np.deg2rad(thetas))

    circleCandidates = []
    for radius in radiusRange:
        for theta in range(numThetas):
            circleCandidates.append((radius, int(radius * cosThetas[theta]), int(radius * sinThetas[theta])))
            
    accumulator = defaultdict(int)

    for y in range(imgHeight):
        for x in range(imgWidth):
            if edgeImage[y][x] != 0: # white pixel
                for radius, radiusCosTheta, radiusSinTheta in circleCandidates:
                    xCenter = x - radiusCosTheta
                    yCenter = y - radiusSinTheta
                    accumulator[(xCenter, yCenter, radius)] += 1 # vote for current candidate

    # Output list of detected circles. A single circle would be a tuple of (x, y, radius) 
    circleCoordinates = []
  
    # Sort the accumulator based on the votes for the candidate circles 
    for candidateCircle, votes in sorted(accumulator.items(), key=lambda i: -i[1]):
        x, y, radius = candidateCircle
        currentVotePercent = votes / numThetas
        if currentVotePercent >= binThreshold: 
            circleCoordinates.append((x, y, radius))
      
    postCircles = []
    for x, y, radius in circleCoordinates:
        # remove nearby duplicate circles based on pixelThreshold
        if all(abs(x - xc) > pixelThreshold or abs(y - yc) > pixelThreshold or abs(radius - rc) > pixelThreshold for xc, yc, rc in postCircles):
            postCircles.append((x, y, radius))
    circleCoordinates = postCircles
    
    return circleCoordinates
