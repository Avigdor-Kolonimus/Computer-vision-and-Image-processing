"""
        '########:'##::::'##::::'##:::
         ##.....::. ##::'##:::'####:::
         ##::::::::. ##'##::::.. ##:::
         ######:::::. ###::::::: ##:::
         ##...:::::: ## ##:::::: ##:::
         ##:::::::: ##:. ##::::: ##:::
         ########: ##:::. ##::'######:
        ........::..:::::..:::......::
"""
from typing import List
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------- Constant variables --------------------------------------------------------------------
LOAD_GRAY_SCALE = 1
LOAD_RGB = 2
MIN_INTENSITY = 0
MAX_INTENSITY = 255

# https://en.wikipedia.org/wiki/YIQ
YIQ_FROM_RGB = np.array([[0.299,  0.587,  0.114],
                         [0.596, -0.275, -0.321],
                         [0.212, -0.523,  0.311]])
RGB_FROM_YIQ = np.array([[1.0,    0.956,  0.619],
                         [1.0,   -0.272, -0.647],
                         [1.0,   -1.106,  1.703]])

# error outputs
REPRESENTATION_ERROR = 'The input is incorrect, the representation parameter must be 1-GRAY_SCALE or 2-LOAD_RGB, your input is {}'
FILE_ERROR = '{} file not exist'
ITERATIONS_ERROR = 'The number of iterations is less than one, your input is {}' 

# --------------------------------------------------------------------- Help function ----------------------------------------------------------------------
def normalizeImageToZeroOne(imgOrig: np.ndarray) -> np.ndarray:
    """
    Normalize image
    :param imgOrig: image in range 0-255
    :return: image in range [0,1]
    """
    if imgOrig.dtype != np.float64:
        imgOrig = imgOrig.astype(np.float64)
        imgOrig /= MAX_INTENSITY
    return imgOrig


def normalizeImageTo255(imgOrig: np.ndarray) -> np.ndarray:
    """
    Expand image
    :param imgOrig: image in range [0,1]
    :return: image in range 0-255
    """
    if imgOrig.dtype != np.uint8:
        return (imgOrig * MAX_INTENSITY).round().astype(np.uint8)
    return imgOrig

def isGray(normImage: np.ndarray) -> (bool):
    """
    The function check whether an image is color or gray 
    :param normImage: image
    :return: True - gray, False - color
    """
    if len(normImage.shape)< 3:
        return True
    if normImage.shape[2]  == 1: 
        return True
    r,g,b = normImage[:,:,0], normImage[:,:,1], normImage[:,:,2]
    if (b==g).all() and (b==r).all(): 
        return True
    return False

def findingQ(z: np.array, imgHist: np.ndarray) -> np.ndarray:
    """
    Calculate the new q using wighted average on the histogram.
    :param imgHist: The histogram of the original image.
    :param z: The new list of centers.
    :return: The new list of wighted average.
    """
    q = [np.average(np.arange(z[k], z[k + 1] + 1), weights=imgHist[z[k]: z[k + 1] + 1]) for k in range(len(z) - 1)]
    return np.round(q).astype(int)

def findingZ(q: np.array) -> np.array:
    """
    Calculate the new z using the formula from the lecture.
    :param q: the new list of q.
    :return: the new z.
    """
    z = np.array([round((q[i - 1] + q[i]) / 2) for i in range(1, len(q))]).astype(int)
    z = np.concatenate(([0], z, [MAX_INTENSITY]))
    return z

def findBestCenters(histOrig: np.ndarray, nQuant: int, nIter: int) -> (np.ndarray, np.ndarray):
    """
    Finding the best nQuant centers for quantize the image in nIter steps or when the error is minimum.
    :param histOrig: hist of the image (RGB or Gray scale).
    :param nQuant: Number of colors to quantize the image to.
    :param nIter: Number of optimization loops.
    :return: return all centers and they color selected to build from it all the images.
    """
    Z = []
    Q = []

    # head start, all the intervals are in the same length
    z = np.arange(0, MAX_INTENSITY + 1, round((MAX_INTENSITY + 1) / nQuant))
    z = np.append(z, [MAX_INTENSITY])
    Z.append(z.copy())
    q = findingQ(z, histOrig)
    Q.append(q.copy())
    for _ in range(nIter):
        z = findingZ(q)

        # break if nothing changed
        if (Z[-1] == z).all():
            break
        
        Z.append(z.copy())
        q = findingQ(z, histOrig)
        Q.append(q.copy())
    return Z, Q


def convertToImg(imOrig: np.ndarray, histOrig: np.ndarray, imgYIQ: np.ndarray, arrayQuantize: np.ndarray) -> (np.ndarray, float):
    """
    Executing the quantization to the original image
    :param imOrig: The original image (RGB or Gray scale)
    :param histOrig: The histogram of the image (RGB or Gray scale).
    :param imgYIQ: The original image in YIQ format
    :param arrayQuantize:
    :return: returning the resulting image and the MSE.
    """
    imageQ = np.interp(imOrig, np.linspace(0, 1, MAX_INTENSITY), arrayQuantize)
    curr_hist = np.histogram(imageQ, bins=256)[0]
    err = np.sqrt(np.sum((histOrig.astype('float') - curr_hist.astype('float')) ** 2)) / float(imOrig.shape[0] * imOrig.shape[1])

    # if the original image is RGB
    if len(imgYIQ):
        imgYIQ[:,:,0] = imageQ / MAX_INTENSITY
        return transformYIQ2RGB(imgYIQ), err

    return imageQ, err

# --------------------------------------------------------------------------- 2 ----------------------------------------------------------------------------
def myID() -> np.int:
    """
    Return my ID (not the friend's ID I copied from)
    :return: int
    """
    return 999999999

# -------------------------------------------------------------------------- 3.1 --------------------------------------------------------------------------
def imReadAndConvert(filename: str, representation: int) -> np.ndarray:
    """
    Reads an image, and returns the image converted as requested
    :param filename: The path to the image
    :param representation: GRAY_SCALE or RGB
    :return: The image object
    """
    src = None
    if representation == LOAD_GRAY_SCALE:
        try:
            # Reading an image in default mode
            src = cv2.imread(filename, 0)
        except:
            print(FILE_ERROR.format(filename))
            exit()

    elif representation == LOAD_RGB:
        try:
            # Reading an image in default mode
            src = cv2.imread(filename)
        except:
            print(FILE_ERROR.format(filename))
            exit()
    else:
        print(REPRESENTATION_ERROR.format(representation))
        exit()
    src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    normImage = normalizeImageToZeroOne(src)
    return normImage

# -------------------------------------------------------------------------- 3.2 --------------------------------------------------------------------------
def imDisplay(filename: str, representation: int):
    """
    Reads an image as RGB or GRAY_SCALE and displays it
    :param filename: The path to the image
    :param representation: GRAY_SCALE or RGB
    :return: None
    """
    normImage = imReadAndConvert(filename, representation)
    plt.imshow(X=normImage, vmin=0, vmax=1)
    plt.show()

# -------------------------------------------------------------------------- 3.3 --------------------------------------------------------------------------
def transformRGB2YIQ(imgRGB: np.ndarray) -> np.ndarray:
    """
    Converts an RGB image to YIQ color space
    :param imgRGB: An Image in RGB
    :return: A YIQ in image color space
    """
    return np.dot(imgRGB, YIQ_FROM_RGB.T.copy()).astype(np.float64)


def transformYIQ2RGB(imgYIQ: np.ndarray) -> np.ndarray:
    """
    Converts an YIQ image to RGB color space
    :param imgYIQ: An Image in YIQ
    :return: A RGB in image color space
    """
    return np.dot(imgYIQ, RGB_FROM_YIQ.T.copy()).astype(np.float64)

# -------------------------------------------------------------------------- 3.4 --------------------------------------------------------------------------
def hsitogramEqualize(imgOrig: np.ndarray) -> (np.ndarray, np.ndarray, np.ndarray):
    """
    Equalizes the histogram of an image
    :param imgOrig: Original image
    :return: (imgEq,histOrg,histEQ)
    """
    yiqImg = imgOrig
    isColor = not isGray(imgOrig)
    if isColor: 
        yiqImg = transformRGB2YIQ(imgOrig)
        imgOrig = yiqImg[:,:,0]

    imgNorm = normalizeImageTo255(imgOrig)

    # histOrg
    histOrg, _ = np.histogram(imgNorm, MAX_INTENSITY + 1)
    
    # CumSum
    out_cumsum = np.cumsum(histOrg)
    max_cumsum = max(out_cumsum)
    norm_cumsum = out_cumsum / max_cumsum
    
    # equalizes
    lookUpTable = lambda i: norm_cumsum[i]
    imgEq = normalizeImageToZeroOne(lookUpTable(imgNorm))
    
    # histEQ
    histEQ, _ = np.histogram(imgEq, MAX_INTENSITY + 1)

    if isColor:
        yiqImg[:,:,0] = imgEq
        imgEq = transformYIQ2RGB(yiqImg)
    
    return imgEq, histOrg, histEQ

# -------------------------------------------------------------------------- 3.5 --------------------------------------------------------------------------
def quantizeImage(imOrig: np.ndarray, nQuant: int, nIter: int) -> (List[np.ndarray], List[float]):
    """
    Quantized an image in to **nQuant** colors
    :param imOrig: The original image (RGB or Gray scale)
    :param nQuant: Number of colors to quantize the image to
    :param nIter: Number of optimization loops
    :return: (List[qImage_i],List[error_i])
    """
    if nIter < 1:
        print(ITERATIONS_ERROR.format(nIter))
        exit()
    
    # save the original image
    qImage_i = [imOrig.copy()]
    error_i = []
    isColor = not isGray(imOrig)
    
    if isColor:
        imYIQ = transformRGB2YIQ(imOrig)
        imY = imYIQ[:,:,0].copy()
    else:
        imY = imOrig

    histOrig, _ = np.histogram(imY.flatten(), bins=MAX_INTENSITY + 1)
    Z, Q = findBestCenters(histOrig, nQuant, nIter)

    for i in range(len(Z)):
        arrayQuantize = np.array([Q[i][k] for k in range(len(Q[i])) for x in range(Z[i][k], Z[i][k + 1])])
        q_img, e = convertToImg(imY, histOrig, imYIQ if isColor else [], arrayQuantize)
        qImage_i.append(q_img)
        error_i.append(e)

    return qImage_i, error_i
