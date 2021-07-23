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
from ex1_utils import *

TITLE_WINDOW = 'Gamma Correction'
TRACKBAR_NAME = 'Gamma'

# --------------------------------------------------------------------- Help function ----------------------------------------------------------------------
def nothing(x):
    """
    Trackbar callback function does nothing but required for trackbar
    """
    pass

def adjustGamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """
    Gamma correction
    :param image: the original image
    :param gamma: the gamma number
    :return: the new image after the gamma operation
    """
    # build a lookup table mapping the pixel values [0, 255] to their adjusted gamma values
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
    for i in np.arange(0, 256)]).astype(np.uint8)

    # apply gamma correction using the lookup table
    return cv2.LUT(image, table)

def imRead(filename: str, representation: int) -> np.ndarray:
    """
    Reads an image
    :param filename: The path to the image
    :param representation: GRAY_SCALE or RGB
    :return: The image object
    """
    src = None
    if representation == LOAD_GRAY_SCALE:
        try:
            # Reading an image in default mode
            src = cv2.imread(filename, 0)
            src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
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
    return src

# --------------------------------------------------------------------------- 5 ----------------------------------------------------------------------------
def gammaDisplay(img_path: str, rep: int):
    """
    GUI for gamma correction
    :param img_path: Path to the image
    :param rep: grayscale(1) or RGB(2)
    :return: None
    """
    img = imRead(img_path, rep)

    # create a seperate window named TITLE_WINDOW for trackbar
    cv2.namedWindow(TITLE_WINDOW)
    # create trackbar in TITLE_WINDOW window with name TITLE_WINDOW
    cv2.createTrackbar(TRACKBAR_NAME, TITLE_WINDOW, 0, 100, nothing)
    
    # create a while loop act as refresh for the view 
    while True:
        # returns current position/value of trackbar 
        trackbarPos = cv2.getTrackbarPos(TRACKBAR_NAME, TITLE_WINDOW)
        
        # calculate gamma for image
        gamma = trackbarPos/100 * (2 - 0.01)
        # apply gamma correction
        if gamma == 0:
           gamma = 0.01
        newImg = adjustGamma(img, gamma)
        
        # show the image window
        cv2.imshow(TITLE_WINDOW, newImg)
        
        # waitfor the user to press escape and break the while loop 
        k = cv2.waitKey(1) & 0xFF
        # esc button
        if k == 27:
            break
        if cv2.getWindowProperty(TITLE_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    
    # destroys all window
    cv2.destroyAllWindows()


def main():
    # gammaDisplay('bac_con.png', LOAD_GRAY_SCALE)
    gammaDisplay('beach.jpg', LOAD_GRAY_SCALE)


if __name__ == '__main__':
    main()
