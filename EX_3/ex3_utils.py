import sys
from typing import List

import numpy as np
import cv2
from numpy.linalg import LinAlgError
import matplotlib.pyplot as plt
# ------------------------------------------------------------------ Constant variables ------------------------------------------------------------------
WIN_SIZE_ERROR = "The optical flow window size sould be odd number."
IMAGES_EQUAL_ERROR = "Image 1 and Image 2 should be equal."
KERNEL_SIZE_ERROR = "The size of the Gaussian’ kernelSize, should always be an odd number."
GAUUSIAN_KERNEL_SIZE_ERROR = "For all pyramids, use Gauusian kernel with a size of 5 × 5."

# --------------------------------------------------------------------- Help function ---------------------------------------------------------------------
def myID() -> np.int:
    """
    Return my ID (not the friend's ID I copied from)
    :return: int
    """
    return 999999999

def blurImage2(in_image:np.ndarray,kernel_size:np.ndarray)->np.ndarray:
    """
    Blur an image using a Gaussian kernel using OpenCV built-in functions
    :param inImage: Input image
    :param kernelSize: Kernel size
    :return: The Blurred image
    """
    assert kernel_size == 5, GAUUSIAN_KERNEL_SIZE_ERROR
    # Gaussian standard deviation. If it is non-positive, it is computed from ksize as sigma = 0.3*((ksize-1)*0.5 - 1) + 0.8 
    sigma = int(round(0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8))
    kernel = cv2.getGaussianKernel(kernel_size, sigma)
    in_image = cv2.filter2D(in_image, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return cv2.filter2D(in_image, -1, np.transpose(kernel), borderType=cv2.BORDER_REPLICATE)

def gaussianKernel(kernelSize: int)-> np.ndarray:
    """
    Calculate a Gaussian kernel using OpenCV built-in functions
    :param kernelSize: Kernel size
    :return: Gaussian kernel
    """
    assert kernelSize == 5, GAUUSIAN_KERNEL_SIZE_ERROR
    sigma = int(round(0.3 * ((kernelSize - 1) * 0.5 - 1) + 0.8))
    gausKernel  = cv2.getGaussianKernel(kernelSize, sigma)
    gausKernel = gausKernel * gausKernel.transpose()
    return gausKernel

def imageBlendingUsingPyramids(img_1: np.ndarray, img_2: np.ndarray, mask: np.ndarray, levels: int) -> np.ndarray:
    """
    Blends two images using PyramidBlend method
    :param img_1: Image 1
    :param img_2: Image 2
    :param mask: Blend mask
    :param levels: Pyramid depth
    :return: Blended Image
    """
    # generate Laplacian Pyramid for img_1
    L1 = laplaceianReduce(img_1, levels)
    # generate Laplacian Pyramid for img_2
    L2 = laplaceianReduce(img_2, levels)
    # generate Gaussian Pyramid for mask
    Gm = gaussianPyr(mask, levels)
    Lout = []
    for k in range(levels):
        curr_lup = Gm[k] * L1[k] + (1 - Gm[k]) * L2[k]
        Lout.append(curr_lup)

    blendImg = laplaceianExpand(Lout)
    blendImg = np.clip(blendImg, a_min = 0, a_max = 1) # values smaller than 0 become 0, and values larger than 1 become 1.
    return blendImg
# --------------------------------------------------------------------------- 1 ---------------------------------------------------------------------------
def opticalFlow(im1: np.ndarray, im2: np.ndarray, step_size=10, win_size=5) -> (np.ndarray, np.ndarray):
    """
    Given two images, returns the Translation from im1 to im2
    :param im1: Image 1
    :param im2: Image 2
    :param step_size: The image sample size:
    :param win_size: The optical flow window size (odd number)
    :return: Original points [[x,y]...], [[dU,dV]...] for each points
    """
    assert win_size % 2 == 1, WIN_SIZE_ERROR
    assert im1.shape == im2.shape, IMAGES_EQUAL_ERROR

    # [-1, 0, 1] from wikipedia
    gradientX = np.array([[0, 0, 0], [-1, 0, 1], [0, 0, 0]])
    gradientY = gradientX.transpose()

    w = win_size // 2
    Ix = cv2.filter2D(im2, -1, gradientX, borderType=cv2.BORDER_REPLICATE)
    Iy = cv2.filter2D(im2, -1, gradientY, borderType=cv2.BORDER_REPLICATE)
    It = im2 - im1

    dUdV = []
    originalPoints = []
    k = 0
    for i in range(step_size, im1.shape[0], step_size):
        for j in range(step_size, im1.shape[1], step_size):

            Nx = Ix[i - w:i + w + 1, j - w:j + w + 1].flatten()
            Ny = Iy[i - w:i + w + 1, j - w:j + w + 1].flatten()
            Nt = It[i - w:i + w + 1, j - w:j + w + 1].flatten()

            A = np.array([[sum(Nx[k] ** 2 for k in range(len(Nx))), sum(Nx[k] * Ny[k] for k in range(len(Nx)))],
                          [sum(Nx[k] * Ny[k] for k in range(len(Nx))), sum(Ny[k] ** 2 for k in range(len(Ny)))]])

            B = np.array([[-1 * sum(Nx[k] * Nt[k] for k in range(len(Nx))),
                           -1 * sum(Ny[k] * Nt[k] for k in range(len(Ny)))]]).reshape(2, 1)

            ev1, ev2 = np.linalg.eigvals(A)
            
            # remember(1)
            if ev2 > ev1:  # sort them
                ev2, ev1 = ev1, ev2

            if ev1 >= ev2 > 1 and ev1 / ev2 < 100:  # check the conditions
                velo = np.dot(np.linalg.pinv(A), B)
                u = velo[0][0]
                v = velo[1][0]
                dUdV.append(np.array([u, v]))
            else:
                k += 1
                dUdV.append(np.array([0.0, 0.0]))

            originalPoints.append(np.array([j, i]))
    return np.array(originalPoints), np.array(dUdV)

# -------------------------------------------------------------------------- 2.1 --------------------------------------------------------------------------
def gaussianPyr(img: np.ndarray, levels: int = 4) -> List[np.ndarray]:
    """
    Creates a Gaussian Pyramid
    :param img: Original image
    :param levels: Pyramid depth
    :return: Gaussian pyramid (list of images)
    """
    img = img[0: np.power(2, levels) * int(img.shape[0] / np.power(2, levels)),
            0: np.power(2, levels) * int(img.shape[1] / np.power(2, levels))]

    procImg = img.copy()
    pyramid = [procImg]
    for i in range(levels - 1):
        # For all pyramids, use Gauusian kernel with a size of 5 × 5
        procImg = blurImage2(procImg, 5)
        procImg = procImg[::2, ::2]
        pyramid.append(procImg)
    return pyramid


def gaussExpand(img: np.ndarray, gs_k: np.ndarray) -> np.ndarray:
    """
    Expands a Gaussian pyramid level one step up
    :param img: Pyramid image at a certain level
    :param gs_k: The kernel to use in expanding
    :return: The expanded level
    """
    expand = np.zeros((img.shape[0] * 2, img.shape[1] * 2))
    expand[::2, ::2] = img
    expand = cv2.filter2D(expand, -1, gs_k, borderType=cv2.BORDER_REPLICATE)
    return expand

# -------------------------------------------------------------------------- 2.2 --------------------------------------------------------------------------
def laplaceianReduce(img: np.ndarray, levels: int = 4) -> List[np.ndarray]:
    """
    Creates a Laplacian pyramid
    :param img: Original image
    :param levels: Pyramid depth
    :return: Laplacian Pyramid (list of images)
    """
    lapPyramid = []
    gausKernel = gaussianKernel(5) * 4
    gausPyramid = gaussianPyr(img, levels)
    for i in range(levels - 1):
        extendLevel = gaussExpand(gausPyramid[i + 1], gausKernel)
        lapLevel = gausPyramid[i] - extendLevel
        lapPyramid.append(lapLevel.copy())
    lapPyramid.append(gausPyramid[-1])
    return lapPyramid


def laplaceianExpand(lap_pyr: List[np.ndarray]) -> np.ndarray:
    """
    Resotrs the original image from a laplacian pyramid
    :param lap_pyr: Laplacian Pyramid
    :return: Original image
    """
    procPyramid = lap_pyr.copy()
    gausKernel = gaussianKernel(5) * 4
    originalImg = lap_pyr[-1]
    for i in range(len(procPyramid) - 2, -1, -1):
        originalImg = gaussExpand(originalImg, gausKernel) + procPyramid[i]
    return originalImg

# -------------------------------------------------------------------------- 2.3 --------------------------------------------------------------------------
def pyrBlend(img_1: np.ndarray, img_2: np.ndarray, mask: np.ndarray, levels: int) -> (np.ndarray, np.ndarray):
    """
    Blends two images using PyramidBlend method
    :param img_1: Image 1
    :param img_2: Image 2
    :param mask: Blend mask
    :param levels: Pyramid depth
    :return: Blended Image
    """
    assert img_1.shape == img_2.shape, IMAGES_EQUAL_ERROR

    img_1 = img_1[0: np.power(2, levels) * int(img_1.shape[0] / np.power(2, levels)),
            0: np.power(2, levels) * int(img_1.shape[1] / np.power(2, levels))]
    img_2 = img_2[0: np.power(2, levels) * int(img_2.shape[0] / np.power(2, levels)),
            0: np.power(2, levels) * int(img_2.shape[1] / np.power(2, levels))]
    mask = mask[0: np.power(2, levels) * int(mask.shape[0] / np.power(2, levels)),
            0: np.power(2, levels) * int(mask.shape[1] / np.power(2, levels))]

    blendImg = np.zeros(img_1.shape)
    if len(img_1.shape) == 3 or len(img_2.shape) == 3:  # the image is RGB
        for color in range(3):
            print(color)
            partImg1 = img_1[:, :, color]
            partImg2 = img_2[:, :, color]
            partMask = mask[:, :, color]
            blendImg[:, :, color] = imageBlendingUsingPyramids(partImg1, partImg2, partMask, levels)

    else:  # the image is grayscale
        blendImg = imageBlendingUsingPyramids(img_1, img_2, mask, levels)

    # Naive blend
    naiveBlend = mask * img_1 + (1 - mask) * img_2

    return naiveBlend, blendImg
