import os, torch
from torch.utils.data.dataset import Dataset
import numpy as np
import PIL
import cv2
from torch.utils import data


def guided_filter(I, p, r, eps):
    """ Guided Filter implementation
    Args:
    I   : Guidance image (can be the original image itself)
    p   : Input image to be filtered
    r   : Radius of the local window
    eps : Regularization parameter (controls the degree of smoothing)
    """
    mean_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p  # Covariance of I and p

    mean_II = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))
    var_I = mean_II - mean_I * mean_I  # Variance of I

    # Linear coefficients a and b
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    # Filtered output q
    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))
    q = mean_a * I + mean_b
    return q


# CLAHE enhancement for the base layer
def enhance_multi_scale_base_layers(base_layers, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_base_layers = [clahe.apply(np.uint8(base)) for base in base_layers]

    # Combine enhanced base layers with weighted sum
    weights = [0.5, 0.3, 0.2]  # Example weights for small, medium, large scale
    enhanced_base = sum(w * base for w, base in zip(weights, enhanced_base_layers))

    return enhanced_base


# Compute saliency map for an image
def compute_saliency_map(image):
    """ Compute a simple saliency map using frequency-tuned filtering """
    mean_val = np.mean(image)
    blurred_img = cv2.GaussianBlur(image, (5, 5), 0)
    saliency_map = np.sqrt((image - mean_val) ** 2 + (blurred_img - mean_val) ** 2)
    return saliency_map


# Compute binary weight maps
def compute_binary_weight_maps(saliency_base, saliency_detail):
    """ Compute binary weight maps from saliency maps at different scales """
    return np.where(saliency_base > saliency_detail, 1, 0)


# Apply guided filtering to binary weight maps
def apply_guided_filter_to_weights(binary_weight_map, guidance_image, r, eps=0.01):
    """ Refine the binary weight map using guided filtering to obtain smooth weights """
    return guided_filter(guidance_image, binary_weight_map, r, eps)


# Modify the multi-scale guided filtering to include saliency maps and weighting
def multi_scale_guided_filter_with_weights(I, scales=[3, 5, 7], eps=0.01):
    base_layers = []
    detail_layers = []
    saliency_maps = []

    # Apply guided filter and calculate saliency maps
    for r in scales:
        base_layer = guided_filter(I, I, r, eps)
        detail_layer = I - base_layer
        base_layers.append(base_layer)
        detail_layers.append(detail_layer)

        # Compute saliency map for the detail layer
        saliency_map = compute_saliency_map(detail_layer)
        saliency_maps.append(saliency_map)

    # Create binary weight maps and smooth them using guided filtering
    smoothed_weight_maps = []
    for i in range(len(scales) - 1):
        binary_weights = compute_binary_weight_maps(saliency_maps[i], saliency_maps[i + 1])
        smoothed_weights = apply_guided_filter_to_weights(binary_weights, I, scales[i], eps)
        smoothed_weight_maps.append(smoothed_weights)

    return base_layers, detail_layers, smoothed_weight_maps


# Now integrate into multi-scale sharpening with RGB
def multi_scale_sharpen_rgb_with_weights(rgb_img, scales=[2, 4, 8], clip_limit=2.0, tile_grid_size=(8, 8), eps=0.01):
    # Split the RGB image into its 3 channels (R, G, B)
    r_channel, g_channel, b_channel = cv2.split(rgb_img)

    # Apply multi-scale guided filter with weights to each channel
    base_r, detail_r, weights_r = multi_scale_guided_filter_with_weights(r_channel, scales=scales, eps=eps)
    base_g, detail_g, weights_g = multi_scale_guided_filter_with_weights(g_channel, scales=scales, eps=eps)
    base_b, detail_b, weights_b = multi_scale_guided_filter_with_weights(b_channel, scales=scales, eps=eps)

    # Enhance base layers for each channel using CLAHE
    enhanced_base_r = enhance_multi_scale_base_layers(base_r, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    enhanced_base_g = enhance_multi_scale_base_layers(base_g, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    enhanced_base_b = enhance_multi_scale_base_layers(base_b, clip_limit=clip_limit, tile_grid_size=tile_grid_size)

    # Combine detail layers with weights and enhanced base for each channel
    enhanced_r = enhanced_base_r
    for detail, weight in zip(detail_r, weights_r):
        enhanced_r = (enhanced_r.astype(np.float64) + weight * detail).clip(0, 255).astype(np.uint8)

    enhanced_g = enhanced_base_g
    for detail, weight in zip(detail_g, weights_g):
        enhanced_g = (enhanced_g.astype(np.float64) + weight * detail).clip(0, 255).astype(np.uint8)

    enhanced_b = enhanced_base_b
    for detail, weight in zip(detail_b, weights_b):
        enhanced_b = (enhanced_b.astype(np.float64) + weight * detail).clip(0, 255).astype(np.uint8)

    # Merge the enhanced RGB channels back into one image
    sharpened_rgb = cv2.merge([enhanced_r, enhanced_g, enhanced_b])

    return sharpened_rgb


class MFDepthMultiScaleFilter(data.Dataset):
    def __init__(self, setting, split_name, preprocess=None, file_length=None):
        super(MFDepthMultiScaleFilter, self).__init__()
        self._split_name = split_name
        self._rgb_path = setting['rgb_root']
        self._rgb_format = setting['rgb_format']
        self._gt_path = setting['gt_root']
        self._gt_format = setting['gt_format']
        self._transform_gt = setting['transform_gt']
        self._x_path = setting['x_root']
        self._x_format = setting['x_format']
        self._x_single_channel = setting['x_single_channel']
        self._depth_path = setting['depth_root']
        self._depth_format = setting['depth_format']
        self._depth_single_channel = setting['depth_single_channel']
        self._train_source = setting['train_source']
        self._eval_source = setting['eval_source']
        self._test_source = setting['test_source']
        self.class_names = setting['class_names']
        self._file_names = self._get_file_names(split_name)
        self._file_length = file_length
        self.preprocess = preprocess

    def __len__(self):
        if self._file_length is not None:
            return self._file_length
        return len(self._file_names)

    def __getitem__(self, index):
        if self._file_length is not None:
            item_name = self._construct_new_file_names(self._file_length)[index]
        else:
            item_name = self._file_names[index]
        rgb_path = os.path.join(self._rgb_path, item_name + self._rgb_format)
        x_path = os.path.join(self._x_path, item_name + self._x_format)
        gt_path = os.path.join(self._gt_path, item_name + self._gt_format)
        depth_path = os.path.join(self._depth_path, item_name + "_th" + self._depth_format)

        # Check the following settings if necessary
        rgb = self._open_image(rgb_path, cv2.COLOR_BGR2RGB)

        gt = self._open_image(gt_path, cv2.IMREAD_GRAYSCALE, dtype=np.uint8)

        if self._transform_gt:
            gt = self._gt_transform(gt)

        if self._x_single_channel:
            x = self._open_image(x_path, cv2.IMREAD_GRAYSCALE)
            single_x = x
            # x = cv2.merge([x, x, x])
        else:
            x = self._open_image(x_path, cv2.COLOR_BGR2RGB)

        if self._depth_single_channel:
            depth = self._open_image(depth_path, cv2.IMREAD_GRAYSCALE, dtype=cv2.IMREAD_GRAYSCALE)
            depth = cv2.merge([depth, depth, depth])
        else:
            depth = self._open_image(depth_path, cv2.COLOR_BGR2RGB)

        rgb, single_x = self.get_enhanced_rgb(rgb, single_x)
        x = cv2.merge([single_x, single_x, single_x])

        if self.preprocess is not None:
            rgb, gt, x, depth = self.preprocess(rgb, gt, x, depth)

        # rgb, single_x = self.get_enhanced_rgb(rgb, single_x)
        # x = cv2.merge([single_x, single_x, single_x])

        if self._split_name == 'train' or 'val' or 'test':
            rgb = torch.from_numpy(np.ascontiguousarray(rgb)).float()
            gt = torch.from_numpy(np.ascontiguousarray(gt)).long()
            x = torch.from_numpy(np.ascontiguousarray(x)).float()
            depth = torch.from_numpy(np.ascontiguousarray(depth)).float()

        output_dict = dict(data=rgb, label=gt, modal_x=x, depth=depth, fn=str(item_name), n=len(self._file_names))

        return output_dict

    def _get_file_names(self, split_name):
        # assert split_name in ['train', 'val']
        source = self._train_source
        if split_name == "val":
            source = self._eval_source
        if split_name == "test":
            source = self._test_source

        file_names = []
        with open(source) as f:
            files = f.readlines()

        for item in files:
            file_name = item.strip()
            file_names.append(file_name)

        return file_names

    def _construct_new_file_names(self, length):
        assert isinstance(length, int)
        files_len = len(self._file_names)
        new_file_names = self._file_names * (length // files_len)

        rand_indices = torch.randperm(files_len).tolist()
        new_indices = rand_indices[:length % files_len]

        new_file_names += [self._file_names[i] for i in new_indices]

        return new_file_names

    def get_length(self):
        return self.__len__()

    @staticmethod
    def _open_image(filepath, mode=cv2.IMREAD_COLOR, dtype=None):
        img = np.array(cv2.imread(filepath, mode), dtype=dtype)
        return img

    @staticmethod
    def _gt_transform(gt):
        return gt - 1

    @classmethod
    def get_class_colors(*args):
        def uint82bin(n, count=8):
            """returns the binary of integer n, count refers to amount of bits"""
            return ''.join([str((n >> y) & 1) for y in range(count - 1, -1, -1)])

        N = 41
        cmap = np.zeros((N, 3), dtype=np.uint8)
        for i in range(N):
            r, g, b = 0, 0, 0
            id = i
            for j in range(7):
                str_id = uint82bin(id)
                r = r ^ (np.uint8(str_id[-1]) << (7 - j))
                g = g ^ (np.uint8(str_id[-2]) << (7 - j))
                b = b ^ (np.uint8(str_id[-3]) << (7 - j))
                id = id >> 3
            cmap[i, 0] = r
            cmap[i, 1] = g
            cmap[i, 2] = b
        class_colors = cmap.tolist()
        return class_colors

    def get_enhanced_rgb(self, rgb, ir):
        scales = [3, 5, 7]  # Small, Medium, Large scale decomposition
        base_layers, detail_layers, weigths = multi_scale_guided_filter_with_weights(ir, scales=scales, eps=0.01)
        # Enhance the base layer using CLAHE
        enhanced_base_ir = enhance_multi_scale_base_layers(base_layers)  # Enhance the large-scale base layer
        # Combine detail layers and enhanced base layer for edge enhancement
        enhanced_ir = enhanced_base_ir
        for detail, weight in zip(detail_layers, weigths):
            enhanced_ir = (enhanced_ir.astype(np.float64) + weight * detail).clip(0, 255).astype(np.uint8)

        # base_depth, detail_depth, weights_d = multi_scale_guided_filter_with_weights(depth, scales=scales, eps=0.01)
        # enhanced_base_depth = enhance_multi_scale_base_layers(base_depth)
        # enhanced_depth = enhanced_base_depth
        # for detail, weight in zip(detail_depth, weights_d):
        #     enhanced_depth = (enhanced_depth.astype(np.float64) + weight * detail).clip(0, 255).astype(np.uint8)

        sharpened_rgb = multi_scale_sharpen_rgb_with_weights(rgb, scales=scales, clip_limit=4.0,
                                                             tile_grid_size=(4, 4), eps=0.01)

        return sharpened_rgb, enhanced_ir





