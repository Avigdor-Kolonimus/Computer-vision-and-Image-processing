import cv2
import math
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ Constant variables -------------------------------------------------------------------
IMAGES_EQUAL_ERROR = "Image 1 and Image 2 should be equal."
POINT_EQUAL_ERROR = "The number of src_pnt and dst_pnt points mismatches."

# --------------------------------------------------------------------- Help function ---------------------------------------------------------------------
def myID() -> np.int:
    """
    Return my ID (not the friend's ID I copied from)
    :return: int
    """
    return 999999999

def computeDLT(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """ Random DLT expecting shape (3,?) """
    homography_kron = lambda x,y: np.kron(np.array([
        [0, -y[2], y[1]],
        [-y[2], 0, y[0]],
        [-y[1], y[0], 0]
    ]), x.T)
    choices = np.random.permutation(X.shape[1])[:4]
    A = np.vstack([homography_kron(x, y) for x,y in zip(X[:, choices].T, Y[:, choices].T)])
    V = np.linalg.svd(A)[2].T
    H = V[:, -1].reshape(-1, X.shape[0]) / V[-1,-1]
    return H

def Homogeneous(srcArray: np.ndarray) -> np.ndarray:
    newCol = np.zeros((srcArray.shape[0],1))
    for index in range(newCol.shape[0]):
        newCol[index] = 1 
    all_data = np.append(srcArray, newCol, 1)
    return all_data

def unHomogeneous(srcArray: np.ndarray) -> np.ndarray:
    for index in range(srcArray.shape[0]):
        srcArray[index][0] = srcArray[index][0] / srcArray[index][2] 
        srcArray[index][1] = srcArray[index][1] / srcArray[index][2]
    columnNum = srcArray.shape[1] - 1
    return np.delete(srcArray, columnNum, 1)

def perspectiveTransform(perspectiveMatrix, sourcePoints):
    '''
    perspectiveMatrix as above
    sourcePoints has shape (n,2)
    '''
    projective_points = perspectiveMatrix.dot(sourcePoints)

    # obtain the target_points by dividing the projective_points 
    # by its last row (where it is non-zero)
    # target_points has shape (3,n).
    target_points = np.true_divide(projective_points, projective_points[-1])

    # so we want return points in row form
    return target_points[:2].T
    
def matchSSD(y_pos, x_pos, patch, R, disparity_range):
    p_size = len(patch)
    disp_diff = disparity_range[1] - disparity_range[0]
    if x_pos + disp_diff + p_size >= R.shape[1]:
        disp_diff = -x_pos - p_size + R.shape[1]
    start_x = x_pos + disparity_range[0]
    start_y = y_pos - p_size // 2
    end_y = y_pos + p_size // 2 + 1

    ssd_strip = np.zeros(disp_diff)
    for idx in range(disp_diff):
        c_patch = R[start_y:end_y, start_x + idx - p_size // 2:start_x + idx + p_size // 2 + 1]
        ssd_strip[idx] = np.square(patch - c_patch).sum()

    return np.argmin(ssd_strip) + disparity_range[0]
    
def matchNC(y_pos, x_pos, patch, R, disparity_range):
    p_size = len(patch)
    disp_diff = disparity_range[1] - disparity_range[0]
    if x_pos + disp_diff + p_size >= R.shape[1]:
        disp_diff = -x_pos - p_size + R.shape[1]
    start_x = x_pos + disparity_range[0]
    start_y = y_pos - p_size // 2
    end_y = y_pos + p_size // 2 + 1

    p_std = np.std(patch)
    nc_strip = np.zeros(disp_diff)
    for idx in range(disp_diff):
        c_patch = R[start_y:end_y, start_x + idx - p_size // 2:start_x + idx + p_size // 2 + 1]
        c_std = np.std(c_patch)
        nc_strip[idx] = (patch * c_patch / (c_std * p_std + np.finfo('float').eps)).mean()

    # return np.argmax(conv_strip[y_offset, :])
    return np.argmax(nc_strip) + disparity_range[0]
# -------------------------------------------------------------------------- 1.1 --------------------------------------------------------------------------
def disparitySSD(img_l: np.ndarray, img_r: np.ndarray, disp_range: (int, int), k_size: int) -> np.ndarray:
    """
    img_l: Left image
    img_r: Right image
    range: Minimun and Maximum disparity range. Ex. (10,80)
    k_size: Kernel size for computing the SSD, kernel.shape = (k_size*2+1,k_size*2+1)

    return: Disparity map, disp_map.shape = Left.shape
    """
    assert img_l.shape == img_r.shape, IMAGES_EQUAL_ERROR

    h, w = np.shape(img_l)  # assume that both images are same size   
    
    # Depth (or disparity) map
    disp_map = np.zeros(img_l.shape)
    for y_pos in range(k_size // 2 + 1, h - k_size):
        for x_pos in range(k_size // 2 + 1, w - max(k_size, disp_range[1] + 1)):
            start_x = x_pos - k_size // 2
            end_x = x_pos + k_size // 2 + 1
            start_y = y_pos - k_size // 2
            end_y = y_pos + k_size // 2 + 1
            patch = img_r[start_y:end_y, start_x:end_x]

            disp_map[y_pos, x_pos] = matchSSD(y_pos, x_pos, patch, img_l, disp_range)

    return disp_map

# -------------------------------------------------------------------------- 1.2 --------------------------------------------------------------------------
def disparityNC(img_l: np.ndarray, img_r: np.ndarray, disp_range: (int, int), k_size: int) -> np.ndarray:
    """
    img_l: Left image
    img_r: Right image
    range: Minimun and Maximum disparity range. Ex. (10,80)
    k_size: Kernel size for computing the SSD, kernel.shape = (k_size*2+1,k_size*2+1)

    return: Disparity map, disp_map.shape = Left.shape
    """
    assert img_l.shape == img_r.shape, IMAGES_EQUAL_ERROR

    h, w = np.shape(img_l)  # assume that both images are same size   

    lMean = np.mean(img_l)  # the average of the array elements
    rMean = np.mean(img_r)  # the average of the array elements

    lVar = np.var(img_l)  # the variance of the array elements
    rVar = np.var(img_r)  # the variance of the array elements
    deviderVar = lVar * rVar

    # Depth (or disparity) map
    disp_map = np.zeros(img_l.shape)
    for y_pos in range(k_size // 2 + 2, h - k_size):
        for x_pos in range(k_size // 2 + 2, w - max(k_size, disp_range[1] + 1)):
            start_x = x_pos - k_size // 2
            end_x = x_pos + k_size // 2 + 1
            start_y = y_pos - k_size // 2
            end_y = y_pos + k_size // 2 + 1
            patch = img_r[start_y:end_y, start_x:end_x]

            disp_map[y_pos, x_pos] = matchNC(y_pos, x_pos, patch, img_l, disp_range)

    return disp_map

# -------------------------------------------------------------------------- 2.1 --------------------------------------------------------------------------
def computeHomography(src_pnt: np.ndarray, dst_pnt: np.ndarray) -> (np.ndarray, float):
    """
        Finds the homography matrix, M, that transforms points from src_pnt to dst_pnt.
        returns the homography and the error between the transformed points to their
        destination (matched) points. Error = np.sqrt(sum((M.dot(src_pnt)-dst_pnt)**2))

        src_pnt: 4+ keypoints locations (x,y) on the original image. Shape:[4+,2]
        dst_pnt: 4+ keypoints locations (x,y) on the destenation image. Shape:[4+,2]

        return: (Homography matrix shape:[3,3],
                Homography error)
    """
    assert src_pnt.shape == dst_pnt.shape, POINT_EQUAL_ERROR
    
    """
    # Why is not good?
    # create matrix for linear method, 2 rows for each correspondence pair
    nbr_correspondences = src_pnt.shape[0]
    A = np.zeros((2*nbr_correspondences,9))
    for i in range(nbr_correspondences):        
        A[2*i] = [src_pnt[i][0], src_pnt[i][1], 1, 0, 0, 0, -1*dst_pnt[i][0]*src_pnt[i][0], -1*dst_pnt[i][0]*src_pnt[i][1], -1*dst_pnt[i][0]]
        A[2*i+1] = [0, 0, 0, src_pnt[i][0], src_pnt[i][1], 1, -1*dst_pnt[i][1]*src_pnt[i][0], -1*dst_pnt[i][1]*src_pnt[i][1], -1*dst_pnt[i][0]]
    
    [U, S, Vh] = np.linalg.svd(A)
    del U,S
    homography = Vh[-1].reshape(3, 3)
    homography = homography/homography[2,2]
    """
    X, Y = np.vstack([src_pnt.T, np.ones(len(src_pnt))]), np.vstack([dst_pnt.T, np.ones(len(src_pnt))])   
    inliers = lambda H: np.sum((Y-np.dot(H,X))**2, axis=0) + np.sum((X-np.dot(np.linalg.inv(H),Y))**2, axis=0)<5**2*2
    homography = max((computeDLT(X, Y) for i in range(2000)), key=lambda H:np.sum(inliers(H))) # RANSAC

    h_src = Homogeneous(src_pnt)
    pred = homography.dot(h_src.T).T
    pred = unHomogeneous(pred)
    MAE = np.sqrt(np.square(pred-dst_pnt).mean())
    return homography, MAE
    

# -------------------------------------------------------------------------- 2.2 --------------------------------------------------------------------------
def warpImag(src_img: np.ndarray, dst_img: np.ndarray) -> None:
    """
       Displays both images, and lets the user mark 4 or more points on each image. 
       Then calculates the homography and transforms the source image on to the destination image. 
       Then transforms the source image onto the destination image and displays the result.

       src_img: The image that will be 'pasted' onto the destination image.
       dst_img: The image that the source image will be 'pasted' on.

       oudst_pntut:
        None.
    """
    dst_p = []
    fig1 = plt.figure()

    def onclick_1(event):
        x = event.xdata
        y = event.ydata
        print("Loc: {:.0f},{:.0f}".format(x, y))

        plt.plot(x, y, '*r')
        dst_p.append([x, y])

        if len(dst_p) == 4:
            plt.close()
        plt.show()

    # display image 1
    cid = fig1.canvas.mpl_connect('button_press_event', onclick_1)
    plt.imshow(dst_img)
    plt.show()
    dst_p = np.array(dst_p)
    

    ##### Your Code Here ######
    dst_p = dst_p.astype(int)
    
    # Swap position
    fillConvexPolyPosition = dst_p
    homographyPosition = [dst_p[0],dst_p[1],dst_p[3],dst_p[2]]
    homographyPosition = np.array(homographyPosition)


    height, width = dst_img.shape[:2]
    h1,w1 = src_img.shape[:2]

    src_p=np.int32([[0,0],[w1,0],[0,h1],[w1,h1]])
    h,_ = computeHomography(src_p, homographyPosition)

    # Warp perspective
    im1Reg = np.zeros((height, width))
    for y in range(h1):
        for x in range(w1):
            points = np.array([x, y, 1], dtype=float)
            perspectivePoints = perspectiveTransform(h, points)
            im1Reg[math.ceil(perspectivePoints[1]),math.ceil(perspectivePoints[0])] = src_img[y,x]

    mask2 = np.zeros(dst_img.shape, dtype=np.uint8)

    channel_count2 = 1
    if (len(dst_img.shape)==3):
        channel_count2 = dst_img.shape[2]
    ignore_mask_color2 = (255,)*channel_count2
    
    cv2.fillConvexPoly(mask2, fillConvexPolyPosition, ignore_mask_color2)
    mask2 = cv2.bitwise_not(mask2)

    masked_image2 = dst_img
    for y in range(0, height):
        for x in range(0, width):
            if (mask2[y,x]==0):
                masked_image2[y,x] = 0

    # Using Bitwise or to merge the two images
    final = cv2.bitwise_or(im1Reg, masked_image2)

    # Display image
    if (channel_count2==1):
        plt.imshow(final, cmap='gray')
    else:
        plt.imshow(final)
    plt.show()