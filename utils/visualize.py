import numpy as np
import cv2
import scipy.io as sio
from PIL import Image
import os

def set_img_color(colors, background, img, pred, gt, show255=False):
    for i in range(0, len(colors)):
        if i != background:
            img[np.where(pred == i)] = colors[i]
    if show255:
        img[np.where(gt==background)] = 255
    return img

def show_prediction(colors, background, img, pred, gt):
    im = np.array(img, np.uint8)
    set_img_color(colors, background, im, pred, gt)
    final = np.array(im)
    return final

def show_img(colors, background, img, clean, gt, *pds):
    im1 = np.array(img, np.uint8)
    #set_img_color(colors, background, im1, clean, gt)
    final = np.array(im1)
    # the pivot black bar
    pivot = np.zeros((im1.shape[0], 15, 3), dtype=np.uint8)
    for pd in pds:
        im = np.array(img, np.uint8)
        # pd[np.where(gt == 255)] = 255
        set_img_color(colors, background, im, pd, gt)
        final = np.column_stack((final, pivot))
        final = np.column_stack((final, im))

    im = np.array(img, np.uint8)
    set_img_color(colors, background, im, gt, True)
    final = np.column_stack((final, pivot))
    final = np.column_stack((final, im))
    return final

def get_colors(class_num):
    colors = []
    for i in range(class_num):
        colors.append((np.random.random((1,3)) * 255).tolist()[0])

    return colors

def get_ade_colors():
    colors = sio.loadmat('./color150.mat')['colors']
    colors = colors[:,::-1,]
    colors = np.array(colors).astype(int).tolist()
    colors.insert(0,[0,0,0])

    return colors


def print_iou(iou, freq_IoU, mean_pixel_acc, pixel_acc, class_names=None, show_no_back=False, no_print=False):
    n = iou.size
    lines = []
    for i in range(n):
        if class_names is None:
            cls = 'Class %d:' % (i+1)
        else:
            cls = '%d %s' % (i+1, class_names[i])
        lines.append('%-8s\t%.3f%%' % (cls, iou[i] * 100))
    mean_IoU = np.nanmean(iou)
    mean_IoU_no_back = np.nanmean(iou[1:])
    if show_no_back:
        lines.append('----------     %-8s\t%.3f%%\t%-8s\t%.3f%%\t%-8s\t%.3f%%\t%-8s\t%.3f%%\t%-8s\t%.3f%%' % ('mean_IoU', mean_IoU * 100, 'mean_IU_no_back', mean_IoU_no_back*100,
                                                                                                                'freq_IoU', freq_IoU*100, 'mean_pixel_acc', mean_pixel_acc*100, 'pixel_acc',pixel_acc*100))
    else:
        lines.append('----------     %-8s\t%.3f%%\t%-8s\t%.3f%%\t%-8s\t%.3f%%\t%-8s\t%.3f%%' % ('mean_IoU', mean_IoU * 100, 'freq_IoU', freq_IoU*100, 
                                                                                                    'mean_pixel_acc', mean_pixel_acc*100, 'pixel_acc',pixel_acc*100))
    line = "\n".join(lines)
    if not no_print:
        print(line)
    return line


def get_palette():
    unlabelled = [0,0,0]
    car        = [64,0,128]
    person     = [64,64,0]
    bike       = [0,128,192]
    curve      = [0,0,192]
    car_stop   = [128,128,0]
    guardrail  = [64,64,128]
    color_cone = [192,128,128]
    bump       = [192,64,0]
    palette    = np.array([unlabelled,car, person, bike, curve, car_stop, guardrail, color_cone, bump], dtype=np.uint8)
    # palette = np.array([
    #     [  0,   0,   0],  # unlabelled
    #     [128,  64, 128],  # road
    #     [232,  35, 244],  # sidewalk
    #     [ 70,  70,  70],  # building
    #     [ 35, 142, 107],  # vegetation
    #     [ 60,  20, 220],  # person
    #     [142,   0,   0],  # car
    #     [ 70,   0,   0],  # truck
    #     [100,  60,   0],  # bus
    #     [100,  80,   0],  # train
    #     [230,   0,   0],  # motorcycle
    #     [ 32,  11, 119],  # bicycle
    #     [ 30, 170, 250],  # T-lamp (traffic light)
    #     [  0, 220, 220],  # T-sign (traffic sign)
    #     [153, 153, 153],  # pole
    # ], dtype=np.uint8)

    return palette

def render_prediction(image_name, predictions, epoch_num):
    palette = get_palette()
    for (i, pred) in enumerate(predictions):
        pred = predictions[i]
        img = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
        for r in range(pred.shape[0]):
            for c in range(pred.shape[1]):
                img[r, c, :] = palette[pred[r, c]]
        # img = palette[pred]
        img = Image.fromarray(img)
        img.save(os.path.join('/home/siu/Lab/25Spring/TriMamba/log_final/log_mfnet/log_MFDepth_sigma_tiny_cromb_conmb_cvssdecoder/', 'predictions/' + str(epoch_num) + '_' + str(image_name[i][0]) + '.png'))

    print("Save predictions_393v0.1 successfully")



if __name__ == "__main__":
    palette = get_palette()
    labels = os.listdir('/home/siu/Lab/25Spring/TriMamba/datasets/MFDepth/Label')
    for l in labels:
        img = Image.open('/home/siu/Lab/25Spring/TriMamba/datasets/MFDepth/Label/' + l)
        img = np.array(img)
        img = palette[img]
        img = Image.fromarray(img)
        img.save('/home/siu/Lab/25Spring/TriMamba/datasets/MFDepth/Label_color/' + l)



