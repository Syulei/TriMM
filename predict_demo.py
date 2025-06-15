import torch.cuda
from sklearn.metrics import confusion_matrix

from dataloader.RGBXDataset import MFDepthDataset
from dataloader.dataloader import get_train_loader
from engine.engine import Engine
import torch.nn as nn
from torch.utils.data import DataLoader
from models.builder import EncoderDecoder as segmodel
from dataloader.dataloader import ValPre
import numpy as np
from utils import visualize
from utils.visualize import render_prediction


def run_demo(parser):


    with Engine(custom_parser=parser) as engine:
        args = parser.parse_args()

        dataset_name = args.dataset_name
        if dataset_name == 'MFDepth':
            from configs.config_MFDepth import config
        elif dataset_name == 'KPDepth':
            from configs.config_KPDepth import config
        elif dataset_name == 'FMBDepth':
            from configs.config_FMBDepth import config

    val_setting = {'rgb_root': config.rgb_root_folder,
                   'rgb_format': config.rgb_format,
                   'gt_root': config.gt_root_folder,
                   'gt_format': config.gt_format,
                   'transform_gt': config.gt_transform,
                   'x_root': config.x_root_folder,
                   'x_format': config.x_format,
                   'x_single_channel': config.x_is_single_channel,
                   'depth_root': config.depth_root_folder,
                   'depth_format': config.depth_format,
                   'depth_single_channel': config.depth_is_single_channel,
                   'class_names': config.class_names,
                   'train_source': config.train_source,
                   'eval_source': config.eval_source,
                   'test_source': config.test_source,
                   'class_names': config.class_names}
    val_pre = ValPre(config=config, norm_mean=config.norm_mean, norm_std=config.norm_std)

    test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.batch_size,
                                              shuffle=False, num_workers=4)

    # if dataset_name == 'MFDepth':
    #     test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
    #     test_loader = torch.utils.data.Dataloader(test_dataset, batch_size=config.batch_size,
    #                                               shuffle=False, num_workers=4)
    # elif dataset_name == 'KPDepth':
    #     test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
    #     test_loader = torch.utils.data.Dataloader(test_dataset, batch_size=config.batch_size,
    #                                               shuffle=False, num_workers=4)
    # elif dataset_name == 'FMBDepth':
    #     test_dataset = MFDepthDataset(val_setting, 'test', val_pre)
    #     test_loader = torch.utils.data.Dataloader(test_dataset, batch_size=config.batch_size,
    #                                               shuffle=False, num_workers=4)

    criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=config.background)

    model = segmodel(cfg=config, criterion=criterion, norm_layer=nn.BatchNorm2d)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    with open(args.checkpoint_predict, 'rb') as f:
        checkpoint = torch.load(f)
        model.load_state_dict(checkpoint['model'])

    model.eval()

    conf_total = np.zeros((config.num_classes, config.num_classes))

    test_iter = iter(test_loader)
    it = 0
    predictions = []
    im_names = []
    with torch.no_grad():
        for i in range(len(test_loader)):
            minibatch = next(test_iter)
            imgs = minibatch['data']
            gts = minibatch['label']
            modal_th = minibatch['modal_x']
            depth = minibatch['depth']
            name = minibatch['fn']

            imgs = imgs.cuda(non_blocking=True)
            gts = gts.cuda(non_blocking=True)
            modal_th = modal_th.cuda(non_blocking=True)
            depth = depth.cuda(non_blocking=True)

            loss, logits = model(imgs, modal_th, depth, gts)
            label = gts.cpu().numpy().squeeze().flatten()
            prediction = logits.argmax(dim=1).cpu().numpy().squeeze(0)
            # conf = confusion_matrix(y_true=label, y_pred=prediction, labels=list(range(config.num_classes)))
            # conf_total += conf
            it += 1

            predictions.append(prediction)
            im_names.append(name)

        render_prediction(im_names, predictions, 119)

    return


# if __name__ == '__main__':
#     run_demo()































